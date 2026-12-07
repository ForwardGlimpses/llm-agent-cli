package main

import (
	"context"
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"agentcli/internal/kb"
	"agentcli/internal/llm"
	"agentcli/internal/rag"
)

// stringList implements flag.Value for repeatable --filter key=value.
type stringList []string

func (s *stringList) String() string { return strings.Join(*s, ",") }
func (s *stringList) Set(v string) error {
	*s = append(*s, v)
	return nil
}

func parseFilters(items []string) (map[string]string, error) {
	if len(items) == 0 {
		return nil, nil
	}
	out := make(map[string]string, len(items))
	for _, item := range items {
		key, value, ok := strings.Cut(item, "=")
		key = strings.TrimSpace(key)
		if !ok || key == "" {
			return nil, fmt.Errorf("filter %q 不是 key=value 形式", item)
		}
		out[key] = strings.TrimSpace(value)
	}
	return out, nil
}

func validateIterativeScan(value string) error {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "", "off", "relaxed_order", "strict_order":
		return nil
	default:
		return fmt.Errorf("--iterative-scan 必须是 off|relaxed_order|strict_order，收到 %q", value)
	}
}

// parseSearchPositional accepts flags before or after the query text, matching
// the top-level `agent "question" --flag` behaviour. Without this, Go's flag
// package stops at the first positional argument and `--top-k 3` would be
// appended to the query string.
func parseSearchPositional(fs *flag.FlagSet, args []string) (string, error) {
	query, flagArgs := splitQuestion(fs, args)
	if err := fs.Parse(flagArgs); err != nil {
		return "", err
	}
	return strings.TrimSpace(query), nil
}

// ---------------------------------------------------------------- search

func kbSearch(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := newKBFlagSet("search", stderr)
	dsn := fs.String("dsn", defaultDSN(), "PostgreSQL DSN")
	queryFlag := fs.String("query", "", "查询文本（也可放在位置参数）")
	topK := fs.Int("top-k", 5, "返回条数")
	ef := fs.Int("ef-search", 40, "HNSW ef_search")
	probes := fs.Int("probes", 8, "IVFFlat probes")
	iterative := fs.String("iterative-scan", "", "过滤时的迭代扫描：relaxed_order|strict_order|off")
	mode := fs.String("mode", "hybrid_rerank", "检索模式：vector|hybrid|hybrid_rerank")
	candidates := fs.Int("candidates", 50, "混合召回每路候选数")
	expand := fs.Int("expand", 1, "邻居扩展半径（0 关闭）")
	jsonOut := fs.Bool("json", false, "输出 JSON")
	var filters stringList
	fs.Var(&filters, "filter", "metadata 精确过滤，可重复，如 --filter category=API接入")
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
	query := strings.TrimSpace(*queryFlag)
	if query == "" {
		query = positional
	}
	if query == "" {
		fmt.Fprintln(stderr, "缺少查询文本：agent kb search --dsn ... \"你的问题\"")
		return 2
	}
	filter, err := parseFilters(filters)
	if err != nil {
		fmt.Fprintf(stderr, "参数错误：%v\n", err)
		return 2
	}
	if err := validateIterativeScan(*iterative); err != nil {
		fmt.Fprintf(stderr, "参数错误：%v\n", err)
		return 2
	}
	retrievalMode, err := kb.ParseRetrievalMode(*mode)
	if err != nil {
		fmt.Fprintf(stderr, "参数错误：%v\n", err)
		return 2
	}
	store, err := openKB(ctx, *dsn)
	if err != nil {
		fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	defer store.Close()
	emb, meta, err := embedderForStore(ctx, store, embFlags)
	if err != nil {
		fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	vectors, err := emb.Embed(ctx, []string{query})
	if err != nil {
		fmt.Fprintf(stderr, "embedding 失败：%v\n", err)
		return 1
	}
	start := time.Now()
	hits, stats, err := store.Retrieve(ctx, query, vectors[0], kb.SearchOptions{
		TopK:          *topK,
		Filter:        filter,
		EfSearch:      *ef,
		Probes:        *probes,
		IterativeScan: *iterative,
		Mode:          retrievalMode,
		Candidates:    *candidates,
		Rerank:        retrievalMode == kb.ModeHybridRerank,
		Expand:        *expand,
		DistinctDoc:   true,
	})
	if err != nil {
		fmt.Fprintf(stderr, "检索失败：%v\n", err)
		return 1
	}
	elapsed := time.Since(start)
	def, size, _ := store.IndexInfo(ctx)
	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetEscapeHTML(false)
		enc.SetIndent("", "  ")
		_ = enc.Encode(map[string]any{
			"query":      query,
			"filter":     filter,
			"metric":     meta.Metric,
			"mode":       retrievalMode,
			"stats":      stats,
			"index":      def,
			"index_size": size,
			"elapsed_ms": float64(elapsed.Microseconds()) / 1000,
			"hits":       hits,
		})
		return 0
	}
	fmt.Fprintf(stdout, "query: %s\n", query)
	if len(filter) > 0 {
		fmt.Fprintf(stdout, "filter: %v\n", filter)
	}
	fmt.Fprintf(stdout, "mode: %s · index: %s\n", retrievalMode, orNoIndex(def))
	for i, h := range hits {
		fmt.Fprintf(stdout, "\n#%d  score=%.4f  distance=%.4f  doc=%s  chunk=%d  id=%s\n",
			i+1, h.Score, h.Distance, h.DocID, h.ChunkIndex, h.ID)
		fmt.Fprintf(stdout, "    %s\n", h.Title)
		if len(h.Metadata) > 0 {
			metaJSON, _ := json.Marshal(h.Metadata)
			fmt.Fprintf(stdout, "    metadata: %s\n", metaJSON)
		}
		if h.Content != "" {
			fmt.Fprintf(stdout, "    %s\n", truncateRunes(strings.ReplaceAll(h.Content, "\n", " "), 180))
		}
		if len(h.Chunks) > 1 {
			fmt.Fprintf(stdout, "    neighbors: %d chunks [%d..%d]\n", len(h.Chunks), h.Chunks[0].ChunkIndex, h.Chunks[len(h.Chunks)-1].ChunkIndex)
		}
	}
	fmt.Fprintf(stdout, "\n[search] %d hits · %s · vector %.1fms · lexical %.1fms · rerank %.1fms\n",
		len(hits), elapsed.Round(time.Microsecond), stats.VectorMS, stats.LexicalMS, stats.RerankMS)
	return 0
}

func orNoIndex(def string) string {
	if def == "" {
		return "(sequential scan — no vector index)"
	}
	return def
}

func truncateRunes(s string, n int) string {
	if utf8.RuneCountInString(s) <= n {
		return s
	}
	return string([]rune(s)[:n]) + "…"
}

// ---------------------------------------------------------------- eval

func kbEval(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := newKBFlagSet("eval", stderr)
	dsn := fs.String("dsn", defaultDSN(), "PostgreSQL DSN")
	queriesPath := fs.String("queries", filepath.Join("datasets", "kb-10k", "queries.jsonl"), "查询 JSONL 路径")
	k := fs.Int("k", 5, "recall@k / hit@k 的 k")
	exactK := fs.Int("exact-k", 10, "暴力召回保留的 ground truth 数量")
	ef := fs.Int("ef-search", 40, "HNSW ef_search")
	probes := fs.Int("probes", 8, "IVFFlat probes")
	iterative := fs.String("iterative-scan", "", "过滤时的迭代扫描：relaxed_order|strict_order|off")
	mode := fs.String("mode", "vector", "检索模式：vector|hybrid|hybrid_rerank")
	candidates := fs.Int("candidates", 50, "混合召回每路候选数")
	warmup := fs.Int("warmup", 10, "计时前预热查询数")
	onlyFiltered := fs.Bool("only-filtered", false, "只评测带 metadata filter 的查询")
	answer := fs.Bool("answer", false, "运行生成质量评测（40 条金标）")
	goldPath := fs.String("gold", filepath.Join("datasets", "kb-v03", "gold.jsonl"), "金标 JSONL 路径")
	answerMode := fs.String("answer-mode", "extractive", "生成方式：extractive|llm")
	answerTopK := fs.Int("answer-top-k", 5, "生成时使用的上下文条数")
	minScore := fs.Float64("min-score", 0.24, "低分拒答阈值（top score 低于该值直接拒答）")
	chatBaseURL := fs.String("chat-base-url", envOr("DEEPSEEK_BASE_URL"), "LLM 生成 base URL")
	chatAPIKey := fs.String("chat-api-key", envOr("DEEPSEEK_API_KEY", "OPENAI_API_KEY"), "LLM 生成 API Key")
	chatModel := fs.String("chat-model", envOr("DEEPSEEK_MODEL"), "LLM 生成模型名")
	answerOut := fs.String("answer-out", "", "生成评测 Markdown 输出路径")
	jsonOut := fs.Bool("json", false, "输出 JSON")
	buildIndex := fs.String("build-index", "", "评测前建索引：hnsw|ivfflat（默认沿用现有索引）")
	m := fs.Int("m", 16, "HNSW m")
	efc := fs.Int("ef-construction", 64, "HNSW ef_construction")
	lists := fs.Int("lists", 128, "IVFFlat lists")
	var filters stringList
	fs.Var(&filters, "filter", "全局 metadata 过滤，可重复")
	var embFlags embedFlags
	addEmbedFlags(fs, &embFlags)
	if code := parseKBFlags(fs, args, stderr); code >= 0 {
		return code
	}
	filter, err := parseFilters(filters)
	if err != nil {
		fmt.Fprintf(stderr, "参数错误：%v\n", err)
		return 2
	}
	queries, err := readJSONL[kb.EvalQuery](*queriesPath)
	if err != nil {
		fmt.Fprintf(stderr, "读取查询失败：%v\n", err)
		return 1
	}
	if *onlyFiltered {
		filtered := queries[:0]
		for _, q := range queries {
			if len(q.Filter) > 0 {
				filtered = append(filtered, q)
			}
		}
		queries = filtered
		if len(queries) == 0 {
			fmt.Fprintln(stderr, "没有带 filter 的查询")
			return 1
		}
	}
	if err := validateIterativeScan(*iterative); err != nil {
		fmt.Fprintf(stderr, "参数错误：%v\n", err)
		return 2
	}
	retrievalMode, err := kb.ParseRetrievalMode(*mode)
	if err != nil {
		fmt.Fprintf(stderr, "参数错误：%v\n", err)
		return 2
	}
	store, err := openKB(ctx, *dsn)
	if err != nil {
		fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	defer store.Close()
	emb, meta, err := embedderForStore(ctx, store, embFlags)
	if err != nil {
		fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	if *buildIndex != "" && !strings.EqualFold(*buildIndex, "none") {
		spec := kb.IndexSpec{Type: kb.IndexType(strings.ToLower(*buildIndex)), M: *m, EfConstruction: *efc, Lists: *lists}
		if err := store.BuildIndex(ctx, spec); err != nil {
			fmt.Fprintf(stderr, "建索引失败：%v\n", err)
			return 1
		}
	}
	if *answer {
		return runAnswerEval(ctx, stdout, stderr, store, emb, runAnswerOptions{
			goldPath:   *goldPath,
			mode:       *answerMode,
			topK:       *answerTopK,
			minScore:   *minScore,
			efSearch:   *ef,
			candidates: *candidates,
			baseURL:    *chatBaseURL,
			apiKey:     *chatAPIKey,
			model:      *chatModel,
			outPath:    *answerOut,
			jsonOut:    *jsonOut,
		})
	}
	prepared, err := kb.PrepareEvaluation(ctx, store, emb, queries, *exactK, filter, func(msg string) {
		fmt.Fprintln(stderr, "[eval] "+msg)
	})
	if err != nil {
		fmt.Fprintf(stderr, "评测准备失败：%v\n", err)
		return 1
	}
	res, err := prepared.EvaluateMode(ctx, store, *k, *ef, *probes, *iterative, *warmup, retrievalMode, *candidates)
	if err != nil {
		fmt.Fprintf(stderr, "评测失败：%v\n", err)
		return 1
	}
	def, size, _ := store.IndexInfo(ctx)
	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetEscapeHTML(false)
		enc.SetIndent("", "  ")
		_ = enc.Encode(map[string]any{
			"meta":       meta,
			"index":      def,
			"index_size": size,
			"config": map[string]any{
				"k": *k, "exact_k": *exactK, "ef_search": *ef, "probes": *probes, "iterative_scan": *iterative,
				"mode": retrievalMode, "candidates": *candidates,
			},
			"result": res,
		})
		return 0
	}
	fmt.Fprintf(stdout, "[eval] queries=%d · k=%d · exact_k=%d · metric=%s · mode=%s\n", res.Queries, res.K, *exactK, meta.Metric, res.Mode)
	fmt.Fprintf(stdout, "index   : %s (%s)\n", orNoIndex(def), humanBytes(size))
	fmt.Fprintf(stdout, "recall@%d: %.4f\n", res.K, res.RecallAtK)
	fmt.Fprintf(stdout, "MRR@10  : %.4f\n", res.MRRAt10)
	fmt.Fprintf(stdout, "Hit@%d   : %.4f (%d labeled)\n", res.K, res.HitAtK, res.Labeled)
	fmt.Fprintf(stdout, "ANN     : p50 %.2fms · p95 %.2fms\n", res.P50MS, res.P95MS)
	fmt.Fprintf(stdout, "fill    : p50 %.2fms · p95 %.2fms\n", res.FillP50MS, res.FillP95MS)
	fmt.Fprintf(stdout, "rerank  : p50 %.2fms · p95 %.2fms\n", res.RerankP50MS, res.RerankP95MS)
	fmt.Fprintf(stdout, "exact   : p50 %.2fms · p95 %.2fms\n",
		float64(prepared.ExactP50.Microseconds())/1000, float64(prepared.ExactP95.Microseconds())/1000)
	return 0
}

// ---------------------------------------------------------------- answer eval

type runAnswerOptions struct {
	goldPath   string
	mode       string
	topK       int
	minScore   float64
	efSearch   int
	candidates int
	baseURL    string
	apiKey     string
	model      string
	outPath    string
	jsonOut    bool
}

func runAnswerEval(ctx context.Context, stdout, stderr io.Writer, store *kb.Store, emb kb.Embedder, opts runAnswerOptions) int {
	gold, err := readJSONL[kb.GoldQuery](opts.goldPath)
	if err != nil {
		fmt.Fprintf(stderr, "读取金标失败：%v\n", err)
		return 1
	}
	var gen rag.Generator = &rag.ExtractiveGenerator{}
	switch strings.ToLower(opts.mode) {
	case "", "extractive":
	case "llm":
		client := llm.New(llm.Config{
			BaseURL: opts.baseURL,
			APIKey:  opts.apiKey,
			Model:   opts.model,
		})
		gen = &rag.LLMGenerator{Client: client}
	default:
		fmt.Fprintf(stderr, "参数错误：--answer-mode 必须是 extractive 或 llm\n")
		return 2
	}
	answerer := &rag.Answerer{
		Retriever: &rag.KBRetriever{
			Store:      store,
			Embedder:   emb,
			EfSearch:   opts.efSearch,
			Candidates: opts.candidates,
		},
		Generator:  gen,
		TopK:       opts.topK,
		MinScore:   opts.minScore,
		MaxRetries: 2,
	}
	metrics, answers, err := rag.EvaluateGold(ctx, answerer, gold, func(msg string) {
		fmt.Fprintln(stderr, "[answer] "+msg)
	})
	if err != nil {
		fmt.Fprintf(stderr, "生成评测失败：%v\n", err)
		return 1
	}
	if opts.jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetEscapeHTML(false)
		enc.SetIndent("", "  ")
		_ = enc.Encode(map[string]any{"metrics": metrics, "answers": answers})
		return 0
	}
	fmt.Fprintf(stdout, "[answer] gold=%d answerable=%d negative=%d mode=%s\n", metrics.Total, metrics.Answerable, metrics.Negative, opts.mode)
	fmt.Fprintf(stdout, "citation validity : %.2f%% (程序校验 [n] 范围)\n", metrics.CitationValidity*100)
	fmt.Fprintf(stdout, "citation coverage : %.2f%%\n", metrics.Coverage*100)
	fmt.Fprintf(stdout, "gold hit          : %.2f%%\n", metrics.GoldHit*100)
	fmt.Fprintf(stdout, "negative refusal  : %.2f%% (%d/%d)\n", metrics.NegativeRefusal*100, metrics.RefusedNegatives, metrics.Negative)
	fmt.Fprintf(stdout, "answerable refused: %d\n", metrics.AnswerableRefusals)
	if opts.outPath != "" {
		if err := writeAnswerMarkdown(opts.outPath, metrics); err != nil {
			fmt.Fprintf(stderr, "写 Markdown 失败：%v\n", err)
			return 1
		}
		fmt.Fprintf(stdout, "markdown: %s\n", opts.outPath)
	}
	return 0
}

func writeAnswerMarkdown(path string, m rag.GoldMetrics) error {
	if dir := filepath.Dir(path); dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	content := fmt.Sprintf(`# v0.3 生成质量评测

| 指标 | 值 |
| --- | ---: |
| 金标总数 | %d |
| 可答 / 不可答 | %d / %d |
| 引用有效率（程序校验） | %.2f%% |
| 引用覆盖率 | %.2f%% |
| Gold 文档命中率 | %.2f%% |
| 负样本拒答率 | %.2f%%（%d/%d） |
| 可答问题误拒 | %d |
`, m.Total, m.Answerable, m.Negative, m.CitationValidity*100, m.Coverage*100,
		m.GoldHit*100, m.NegativeRefusal*100, m.RefusedNegatives, m.Negative, m.AnswerableRefusals)
	return os.WriteFile(path, []byte(content), 0o644)
}

// ---------------------------------------------------------------- sweep

func kbSweep(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := newKBFlagSet("sweep", stderr)
	dsn := fs.String("dsn", defaultDSN(), "PostgreSQL DSN")
	queriesPath := fs.String("queries", filepath.Join("datasets", "kb-10k", "queries.jsonl"), "查询 JSONL 路径")
	k := fs.Int("k", 5, "recall@k / hit@k 的 k")
	exactK := fs.Int("exact-k", 10, "ground truth 数量")
	warmup := fs.Int("warmup", 10, "每个配置的预热查询数")
	full := fs.Bool("full", false, "扫描更宽的建索引参数网格")
	outCSV := fs.String("out", "", "CSV 输出路径")
	outMD := fs.String("markdown", "", "Markdown 表格输出路径")
	var filters stringList
	fs.Var(&filters, "filter", "全局 metadata 过滤，可重复")
	var embFlags embedFlags
	addEmbedFlags(fs, &embFlags)
	if code := parseKBFlags(fs, args, stderr); code >= 0 {
		return code
	}
	filter, err := parseFilters(filters)
	if err != nil {
		fmt.Fprintf(stderr, "参数错误：%v\n", err)
		return 2
	}
	queries, err := readJSONL[kb.EvalQuery](*queriesPath)
	if err != nil {
		fmt.Fprintf(stderr, "读取查询失败：%v\n", err)
		return 1
	}
	store, err := openKB(ctx, *dsn)
	if err != nil {
		fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	defer store.Close()
	emb, meta, err := embedderForStore(ctx, store, embFlags)
	if err != nil {
		fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	// Sweep uses per-query filters only. A global filter would restrict every
	// build identically; keep it for eval, not the sweep table.
	if len(filter) > 0 {
		fmt.Fprintln(stderr, "[warn] sweep 忽略全局 --filter，使用 queries.jsonl 里的 filter")
	}
	fmt.Fprintf(stderr, "[sweep] queries=%d · k=%d · exact_k=%d · metric=%s · embed=%s/%s\n",
		len(queries), *k, *exactK, meta.Metric, emb.Provider(), emb.Model())
	start := time.Now()
	rows, err := kb.Sweep(ctx, store, emb, queries, kb.SweepConfig{
		K: *k, ExactK: *exactK, Warmup: *warmup, Full: *full,
		Progress: func(msg string) { fmt.Fprintln(stderr, "[sweep] "+msg) },
	})
	if err != nil {
		fmt.Fprintf(stderr, "sweep 失败：%v\n", err)
		return 1
	}
	printSweepTable(stdout, rows, *k)
	fmt.Fprintf(stdout, "\n[sweep] %d rows · %s\n", len(rows), time.Since(start).Round(time.Second))
	if *outCSV != "" {
		if err := writeSweepCSV(*outCSV, rows, *k); err != nil {
			fmt.Fprintf(stderr, "写 CSV 失败：%v\n", err)
			return 1
		}
		fmt.Fprintf(stdout, "csv: %s\n", *outCSV)
	}
	if *outMD != "" {
		if err := writeSweepMarkdown(*outMD, rows, *k); err != nil {
			fmt.Fprintf(stderr, "写 Markdown 失败：%v\n", err)
			return 1
		}
		fmt.Fprintf(stdout, "markdown: %s\n", *outMD)
	}
	return 0
}

func printSweepTable(w io.Writer, rows []kb.SweepRow, k int) {
	fmt.Fprintf(w, "%-9s %-32s %-14s %10s %8s %8s %8s %8s\n",
		"index", "build", "query", fmt.Sprintf("recall@%d", k), "MRR@10", "hit@5", "p50", "p95")
	for _, r := range rows {
		fmt.Fprintf(w, "%-9s %-32s %-14s %10.3f %8.3f %8.3f %7.2fms %7.2fms\n",
			r.Index, r.Build, r.QueryParam, r.RecallAtK, r.MRRAt10, r.HitAtK, r.P50MS, r.P95MS)
	}
}

func writeSweepCSV(path string, rows []kb.SweepRow, k int) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil && filepath.Dir(path) != "." {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := csv.NewWriter(f)
	defer w.Flush()
	header := []string{"index", "build", "query_param", fmt.Sprintf("recall_at_%d", k), "mrr_at_10", "hit_at_5", "p50_ms", "p95_ms", "build_ms", "index_bytes"}
	if err := w.Write(header); err != nil {
		return err
	}
	for _, r := range rows {
		record := []string{
			r.Index, r.Build, r.QueryParam,
			strconv.FormatFloat(r.RecallAtK, 'f', 4, 64),
			strconv.FormatFloat(r.MRRAt10, 'f', 4, 64),
			strconv.FormatFloat(r.HitAtK, 'f', 4, 64),
			strconv.FormatFloat(r.P50MS, 'f', 3, 64),
			strconv.FormatFloat(r.P95MS, 'f', 3, 64),
			strconv.FormatInt(r.BuildMS, 10),
			strconv.FormatInt(r.IndexBytes, 10),
		}
		if err := w.Write(record); err != nil {
			return err
		}
	}
	return w.Error()
}

func writeSweepMarkdown(path string, rows []kb.SweepRow, k int) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil && filepath.Dir(path) != "." {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	fmt.Fprintf(f, "| 索引 | 构建参数 | 查询参数 | recall@%d | MRR@10 | Hit@%d | p50 | p95 | 索引大小 | 建索引 |\n", k, k)
	fmt.Fprintln(f, "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
	for _, r := range rows {
		fmt.Fprintf(f, "| %s | %s | %s | %.3f | %.3f | %.3f | %.2f ms | %.2f ms | %s | %d ms |\n",
			r.Index, r.Build, r.QueryParam, r.RecallAtK, r.MRRAt10, r.HitAtK, r.P50MS, r.P95MS,
			humanBytes(r.IndexBytes), r.BuildMS)
	}
	return nil
}
