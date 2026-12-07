package rag

import (
	"context"
	"testing"
)

type testRetriever struct{ contexts []Context }

func (r testRetriever) Retrieve(ctx context.Context, question string, topK int) ([]Context, error) {
	return r.contexts, nil
}

type testGenerator struct{ text string }

func (g testGenerator) Generate(ctx context.Context, req GenerateRequest) (string, error) {
	return g.text, nil
}

func TestAnswerValidatesCitationsAndCoverage(t *testing.T) {
	a := &Answerer{
		Retriever:  testRetriever{contexts: []Context{{Index: 1, DocID: "d1", Content: "事实", Score: 0.9}}},
		Generator:  testGenerator{text: "事实一 [1]\n事实二 [1]"},
		TopK:       1,
		MinScore:   0.3,
		MaxRetries: 1,
	}
	ans, err := a.Answer(context.Background(), "问题")
	if err != nil {
		t.Fatal(err)
	}
	if !ans.CitationValid || len(ans.Citations) != 1 {
		t.Fatalf("citations=%v valid=%v", ans.Citations, ans.CitationValid)
	}
	if Coverage(ans.Text) != 1 {
		t.Fatalf("coverage=%v text=%q", Coverage(ans.Text), ans.Text)
	}
}

func TestAnswerRetriesInvalidCitationThenFallsBack(t *testing.T) {
	a := &Answerer{
		Retriever:  testRetriever{contexts: []Context{{Index: 1, DocID: "d1", Content: "事实", Score: 0.9}}},
		Generator:  testGenerator{text: "事实 [9]"},
		TopK:       1,
		MinScore:   0.3,
		MaxRetries: 0,
	}
	ans, err := a.Answer(context.Background(), "问题")
	if err != nil {
		t.Fatal(err)
	}
	if !ans.Fallback || !ans.CitationValid {
		t.Fatalf("fallback=%v valid=%v text=%q", ans.Fallback, ans.CitationValid, ans.Text)
	}
	if _, invalid := ValidateCitations(ans.Text, len(ans.Contexts)); len(invalid) != 0 {
		t.Fatalf("fallback has invalid citations: %v", invalid)
	}
}
