package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"strings"

	"agentcli/internal/llm"
	"agentcli/internal/rag"
)

// kbAsk is the user-facing RAG entry point: retrieve, answer, print citations
// and the doc IDs they point back to.
func kbAsk(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := newKBFlagSet("ask", stderr)
	dsn := fs.String("dsn", defaultDSN(), "PostgreSQL DSN")
	topK := fs.Int("top-k", 5, "上下文条数")
	ef := fs.Int("ef-search", 128, "HNSW ef_search")
	candidates := fs.Int("candidates", 50, "混合召回每路候选数")
	minScore := fs.Float64("min-score", 0.24, "低分拒答阈值")
	answerMode := fs.String("answer-mode", "extractive", "生成方式：extractive|llm")
	chatBaseURL := fs.String("chat-base-url", envOr("DEEPSEEK_BASE_URL"), "LLM 生成 base URL")
	chatAPIKey := fs.String("chat-api-key", envOr("DEEPSEEK_API_KEY", "OPENAI_API_KEY"), "LLM 生成 API Key")
	chatModel := fs.String("chat-model", envOr("DEEPSEEK_MODEL"), "LLM 生成模型名")
	jsonOut := fs.Bool("json", false, "输出 JSON")
	var embFlags embedFlags
	addEmbedFlags(fs, &embFlags)

	positional, err := parseSearchPositional(fs, args)
	if err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		fmt.Fprintf(stderr, "参数错误：%v\n", err)
		return 2
	}
	question := strings.TrimSpace(positional)
	if question == "" {
		fmt.Fprintln(stderr, "缺少问题：agent kb ask --dsn ... \"你的问题\"")
		return 2
	}
	store, err := openKB(ctx, *dsn)
	if err != nil {
		fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	defer store.Close()
	emb, _, err := embedderForStore(ctx, store, embFlags)
	if err != nil {
		fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	var gen rag.Generator = &rag.ExtractiveGenerator{}
	switch strings.ToLower(strings.TrimSpace(*answerMode)) {
	case "", "extractive":
	case "llm":
		client := llm.New(llm.Config{BaseURL: *chatBaseURL, APIKey: *chatAPIKey, Model: *chatModel})
		gen = &rag.LLMGenerator{Client: client}
	default:
		fmt.Fprintln(stderr, "参数错误：--answer-mode 必须是 extractive 或 llm")
		return 2
	}
	answerer := &rag.Answerer{
		Retriever: &rag.KBRetriever{
			Store:      store,
			Embedder:   emb,
			EfSearch:   *ef,
			Candidates: *candidates,
		},
		Generator:  gen,
		TopK:       *topK,
		MinScore:   *minScore,
		MaxRetries: 2,
	}
	ans, err := answerer.Answer(ctx, question)
	if err != nil {
		fmt.Fprintf(stderr, "回答失败：%v\n", err)
		return 1
	}
	if *jsonOut {
		if err := writeAskJSON(stdout, ans); err != nil {
			fmt.Fprintf(stderr, "输出失败：%v\n", err)
			return 1
		}
		return 0
	}
	writeAskHuman(stdout, ans)
	return 0
}

func writeAskJSON(w io.Writer, ans *rag.Answer) error {
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	return enc.Encode(map[string]any{
		"question":       ans.Question,
		"answer":         ans.Text,
		"refused":        ans.Refused,
		"refusal_reason": ans.RefusalReason,
		"citations":      ans.Citations,
		"sources":        citedSources(ans),
		"retries":        ans.Retries,
		"fallback":       ans.Fallback,
	})
}

func writeAskHuman(w io.Writer, ans *rag.Answer) {
	fmt.Fprintf(w, "question: %s\n\n", ans.Question)
	fmt.Fprintln(w, ans.Text)
	if ans.Refused {
		fmt.Fprintf(w, "\nrefused: true\nreason: %s\n", ans.RefusalReason)
		return
	}
	fmt.Fprintf(w, "\ncitations: %v\n", ans.Citations)
	fmt.Fprintln(w, "sources:")
	for _, src := range citedSources(ans) {
		fmt.Fprintf(w, "  [%d] doc_id=%s chunk=%d score=%.4f  %s\n",
			src.Index, src.DocID, src.ChunkIndex, src.Score, src.Title)
	}
	if ans.Fallback {
		fmt.Fprintln(w, "\nnote: generator output failed citation validation; extractive fallback used")
	}
}

type sourceRef struct {
	Index      int     `json:"index"`
	DocID      string  `json:"doc_id"`
	ChunkID    string  `json:"chunk_id"`
	ChunkIndex int     `json:"chunk_index"`
	Title      string  `json:"title"`
	Score      float64 `json:"score"`
}

func citedSources(ans *rag.Answer) []sourceRef {
	out := make([]sourceRef, 0, len(ans.Citations))
	for _, idx := range ans.Citations {
		if idx < 1 || idx > len(ans.Contexts) {
			continue
		}
		c := ans.Contexts[idx-1]
		out = append(out, sourceRef{
			Index: idx, DocID: c.DocID, ChunkID: c.ChunkID, ChunkIndex: c.ChunkIndex,
			Title: c.Title, Score: c.Score,
		})
	}
	return out
}
