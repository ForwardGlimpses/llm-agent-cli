package rag

import (
	"context"
	"strings"
	"testing"

	"agentcli/internal/kb"
)

type seqGenerator struct {
	texts []string
	i     int
}

func (g *seqGenerator) Generate(ctx context.Context, req GenerateRequest) (string, error) {
	if g.i >= len(g.texts) {
		return g.texts[len(g.texts)-1], nil
	}
	t := g.texts[g.i]
	g.i++
	return t, nil
}

func TestAnswerRefusesLowScore(t *testing.T) {
	a := &Answerer{
		Retriever:  testRetriever{contexts: []Context{{Index: 1, DocID: "d1", Content: "事实", Score: 0.1}}},
		Generator:  testGenerator{text: "编造答案 [1]"},
		TopK:       1,
		MinScore:   0.3,
		MaxRetries: 0,
	}
	ans, err := a.Answer(context.Background(), "问题")
	if err != nil {
		t.Fatal(err)
	}
	if !ans.Refused || !strings.Contains(ans.Text, "无法从知识库") {
		t.Fatalf("answer = %+v", ans)
	}
}

func TestAnswerRepairsInvalidCitation(t *testing.T) {
	g := &seqGenerator{texts: []string{"事实 [9]", "事实 [1]"}}
	a := &Answerer{
		Retriever:  testRetriever{contexts: []Context{{Index: 1, DocID: "d1", Content: "事实", Score: 0.9}}},
		Generator:  g,
		TopK:       1,
		MinScore:   0.3,
		MaxRetries: 1,
	}
	ans, err := a.Answer(context.Background(), "问题")
	if err != nil {
		t.Fatal(err)
	}
	if ans.Retries != 1 || len(ans.Citations) != 1 || ans.Citations[0] != 1 {
		t.Fatalf("answer = %+v", ans)
	}
}

func TestIsRefusalBoundaries(t *testing.T) {
	cases := []struct {
		text string
		want bool
	}{
		{"无法从知识库回答该问题。", true},
		{"资料不足，不能确认。", true},
		{"没有足够的权限访问该文档。", false},
		{"根据现有资料，可以这样处理：检查配额 [1]。", false},
		{"", true},
	}
	for _, tc := range cases {
		if got := IsRefusal(tc.text); got != tc.want {
			t.Errorf("IsRefusal(%q) = %v, want %v", tc.text, got, tc.want)
		}
	}
}

func TestValidateCitations(t *testing.T) {
	cites, invalid := ValidateCitations("事实 [1] 和 [3]，越界 [0] [9]", 3)
	if len(invalid) != 2 || len(cites) != 2 || cites[0] != 1 || cites[1] != 3 {
		t.Fatalf("cites=%v invalid=%v", cites, invalid)
	}
}

func TestCoverageHandlesCitationAfterSentence(t *testing.T) {
	text := "第一句事实。 [1]\n第二句事实。 [2]"
	if got := Coverage(text); got != 1 {
		t.Fatalf("coverage = %v", got)
	}
}

func TestBuildContextsMergesNeighbors(t *testing.T) {
	hits := []kb.Hit{{
		ID: "d1#1", DocID: "d1", ChunkIndex: 1, Title: "t", Content: "middle", Score: 0.8,
		Chunks: []kb.Hit{{ChunkIndex: 0, Content: "before"}, {ChunkIndex: 1, Content: "middle"}, {ChunkIndex: 2, Content: "after"}},
	}}
	ctxs := BuildContexts(hits)
	if len(ctxs) != 1 || ctxs[0].ChunkIndex != 1 || !strings.Contains(ctxs[0].Content, "before") || !strings.Contains(ctxs[0].Content, "after") {
		t.Fatalf("contexts = %+v", ctxs)
	}
}

func TestExtractAnswerUsesIdentifierAndRefusesNegative(t *testing.T) {
	ctxs := []Context{{Index: 1, DocID: "d1", Content: "错误码 PAY-E6010 表示支付回调乱序，需要补写回调。", Score: 0.8}}
	ans := ExtractAnswer("用户付完钱订单没变，PAY-E6010 怎么处理？", ctxs)
	if IsRefusal(ans) || !strings.Contains(ans, "[1]") {
		t.Fatalf("answer = %q", ans)
	}
	neg := ExtractAnswer("如何申请火星长期居住签证？", ctxs)
	if !IsRefusal(neg) {
		t.Fatalf("negative answer = %q", neg)
	}
}
