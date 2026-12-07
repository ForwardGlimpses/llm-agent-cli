package kb

import (
	"context"
	"encoding/json"
	"testing"
)

type stubSearcher struct {
	got  SearchOptions
	hits []Hit
}

func (s *stubSearcher) Retrieve(ctx context.Context, queryText string, vector []float32, opts SearchOptions) ([]Hit, RetrievalStats, error) {
	s.got = opts
	return s.hits, RetrievalStats{Mode: ModeHybridRerank}, nil
}

type stubEmbedder struct {
	dim  int
	text string
}

func (s *stubEmbedder) Provider() string { return "stub" }
func (s *stubEmbedder) Model() string    { return "stub-v1" }
func (s *stubEmbedder) Dimension() int   { return s.dim }
func (s *stubEmbedder) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	s.text = texts[0]
	return [][]float32{{1, 0, 0}}, nil
}

func TestSearchToolBuildsFilterAndReturnsResults(t *testing.T) {
	searcher := &stubSearcher{hits: []Hit{{ID: "kb-1", Title: "标题", Content: "内容", Distance: 0.1, Score: 0.9}}}
	emb := &stubEmbedder{dim: 3}
	tool := SearchTool(searcher, emb, 40)

	out, err := tool.Handler(context.Background(), json.RawMessage(`{"query":"支付回调","top_k":3,"category":"支付与退款"}`))
	if err != nil {
		t.Fatal(err)
	}
	if emb.text != "支付回调" {
		t.Fatalf("embedded text = %q", emb.text)
	}
	if searcher.got.TopK != 3 || searcher.got.EfSearch != 40 || searcher.got.Filter["category"] != "支付与退款" {
		t.Fatalf("search options = %+v", searcher.got)
	}
	var parsed struct {
		Count   int   `json:"count"`
		Results []Hit `json:"results"`
	}
	if err := json.Unmarshal([]byte(out), &parsed); err != nil {
		t.Fatal(err)
	}
	if parsed.Count != 1 || parsed.Results[0].ID != "kb-1" {
		t.Fatalf("tool output = %s", out)
	}
}

func TestSearchToolRejectsEmptyQuery(t *testing.T) {
	tool := SearchTool(&stubSearcher{}, &stubEmbedder{dim: 3}, 0)
	if _, err := tool.Handler(context.Background(), json.RawMessage(`{"query":"  "}`)); err == nil {
		t.Fatal("empty query should fail")
	}
}
