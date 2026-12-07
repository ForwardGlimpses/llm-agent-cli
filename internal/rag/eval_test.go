package rag

import (
	"context"
	"strings"
	"testing"

	"agentcli/internal/kb"
)

type conditionalGenerator struct{}

func (conditionalGenerator) Generate(ctx context.Context, req GenerateRequest) (string, error) {
	if strings.Contains(req.Question, "火星") {
		return RefusalText, nil
	}
	return "事实 [1]", nil
}

func TestEvaluateGoldMetrics(t *testing.T) {
	a := &Answerer{
		Retriever:  testRetriever{contexts: []Context{{Index: 1, DocID: "d1", Content: "事实", Score: 0.9}}},
		Generator:  conditionalGenerator{},
		TopK:       1,
		MinScore:   0.3,
		MaxRetries: 1,
	}
	gold := []kb.GoldQuery{
		{ID: "g1", Question: "正常问题", Answerable: true, GoldDocID: "d1"},
		{ID: "g2", Question: "火星签证", Answerable: false},
	}
	m, answers, err := EvaluateGold(context.Background(), a, gold, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(answers) != 2 || m.Answerable != 1 || m.Negative != 1 {
		t.Fatalf("metrics = %+v", m)
	}
	if m.CitationValidity != 1 || m.Coverage != 1 || m.GoldHit != 1 || m.NegativeRefusal != 1 {
		t.Fatalf("metrics = %+v", m)
	}
}

func TestFormatContexts(t *testing.T) {
	out := FormatContexts([]Context{{Index: 1, DocID: "d1", ChunkID: "d1#0", Title: "标题", Content: "内容", Score: 0.5}})
	if !strings.Contains(out, "[1] 标题") || !strings.Contains(out, "doc_id=d1") {
		t.Fatalf("out = %q", out)
	}
}

func TestBuildContextsWithoutNeighbors(t *testing.T) {
	ctxs := BuildContexts([]kb.Hit{{ID: "d1#0", DocID: "d1", ChunkIndex: 0, Content: "正文", Score: 0.7}})
	if len(ctxs) != 1 || ctxs[0].Content != "正文" || ctxs[0].ChunkID != "d1#0" {
		t.Fatalf("contexts = %+v", ctxs)
	}
}
