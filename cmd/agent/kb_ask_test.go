package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"strings"
	"testing"

	"agentcli/internal/rag"
)

func TestCitedSources(t *testing.T) {
	ans := &rag.Answer{
		Citations: []int{1, 3, 9},
		Contexts: []rag.Context{
			{Index: 1, DocID: "d1", ChunkID: "d1#0", ChunkIndex: 0, Title: "t1", Score: 0.8},
			{Index: 2, DocID: "d2", ChunkID: "d2#1", ChunkIndex: 1, Title: "t2", Score: 0.7},
			{Index: 3, DocID: "d3", ChunkID: "d3#2", ChunkIndex: 2, Title: "t3", Score: 0.6},
		},
	}
	srcs := citedSources(ans)
	if len(srcs) != 2 {
		t.Fatalf("sources = %+v", srcs)
	}
	if srcs[0].DocID != "d1" || srcs[0].ChunkIndex != 0 || srcs[1].DocID != "d3" || srcs[1].ChunkIndex != 2 {
		t.Fatalf("sources = %+v", srcs)
	}
}

func TestKBAskFlagParsing(t *testing.T) {
	fs := flag.NewFlagSet("ask", flag.ContinueOnError)
	topK := fs.Int("top-k", 5, "")
	minScore := fs.Float64("min-score", 0.24, "")
	mode := fs.String("answer-mode", "extractive", "")
	query, err := parseSearchPositional(fs, []string{"客户付了钱订单没变", "--top-k", "3", "--min-score", "0.5", "--answer-mode", "llm"})
	if err != nil {
		t.Fatal(err)
	}
	if query != "客户付了钱订单没变" || *topK != 3 || *minScore != 0.5 || *mode != "llm" {
		t.Fatalf("query=%q topK=%d minScore=%v mode=%q", query, *topK, *minScore, *mode)
	}
}

func TestAskJSONFields(t *testing.T) {
	ans := &rag.Answer{
		Question:  "问题",
		Text:      "答案 [1]",
		Citations: []int{1},
		Contexts: []rag.Context{
			{Index: 1, DocID: "d1", ChunkID: "d1#0", ChunkIndex: 0, Title: "t1", Score: 0.8},
		},
	}
	var b bytes.Buffer
	if err := writeAskJSON(&b, ans); err != nil {
		t.Fatal(err)
	}
	var parsed map[string]any
	if err := json.Unmarshal(b.Bytes(), &parsed); err != nil {
		t.Fatal(err)
	}
	if parsed["answer"] != "答案 [1]" || parsed["refused"] != false {
		t.Fatalf("json = %s", b.String())
	}
	sources, ok := parsed["sources"].([]any)
	if !ok || len(sources) != 1 {
		t.Fatalf("sources = %#v", parsed["sources"])
	}
	first := sources[0].(map[string]any)
	if first["doc_id"] != "d1" || first["chunk_index"] != float64(0) {
		t.Fatalf("source = %#v", first)
	}
}

func TestAskHumanRefusal(t *testing.T) {
	ans := &rag.Answer{Question: "问题", Text: "无法回答", Refused: true, RefusalReason: "low score"}
	var b bytes.Buffer
	writeAskHuman(&b, ans)
	out := b.String()
	if !strings.Contains(out, "refused: true") || !strings.Contains(out, "low score") {
		t.Fatalf("output = %q", out)
	}
}
