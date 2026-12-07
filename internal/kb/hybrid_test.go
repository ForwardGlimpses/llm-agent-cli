package kb

import "testing"

func TestRRFScore(t *testing.T) {
	if got := rrfScore(0); got != 1.0/61 {
		t.Fatalf("rrfScore(0) = %v", got)
	}
	if got := rrfScore(9); got != 1.0/70 {
		t.Fatalf("rrfScore(9) = %v", got)
	}
	if rrfScore(0) <= rrfScore(9) {
		t.Fatal("earlier ranks must score higher")
	}
}

func TestIdentifierTokens(t *testing.T) {
	got := identifierTokens("错误码 PAY-E6010，工单 T-123456，年份 2026")
	want := map[string]bool{"pay-e6010": true, "t-123456": true}
	if len(got) != len(want) {
		t.Fatalf("tokens = %v", got)
	}
	for _, g := range got {
		if !want[g] {
			t.Fatalf("unexpected token %q in %v", g, got)
		}
	}
	if isYearToken("2026") != true || isYearToken("ABCD") != false {
		t.Fatal("year detection failed")
	}
}

func TestDistinctDocs(t *testing.T) {
	hits := []Hit{
		{ID: "d1#0", DocID: "d1"},
		{ID: "d1#1", DocID: "d1"},
		{ID: "d2#0", DocID: "d2"},
	}
	got := distinctDocs(hits, 2)
	if len(got) != 2 || got[0].DocID != "d1" || got[1].DocID != "d2" {
		t.Fatalf("distinct = %+v", got)
	}
}

func TestParseRetrievalMode(t *testing.T) {
	for _, tc := range []struct {
		in   string
		want RetrievalMode
		ok   bool
	}{
		{"", ModeVector, true},
		{"vector", ModeVector, true},
		{"hybrid", ModeHybrid, true},
		{"hybrid-rerank", ModeHybridRerank, true},
		{"nope", "", false},
	} {
		got, err := ParseRetrievalMode(tc.in)
		if (err == nil) != tc.ok || got != tc.want {
			t.Errorf("ParseRetrievalMode(%q) = %q, %v", tc.in, got, err)
		}
	}
}

func TestParseVectorType(t *testing.T) {
	if n, err := parseVectorType("vector(384)"); err != nil || n != 384 {
		t.Fatalf("n=%d err=%v", n, err)
	}
	if _, err := parseVectorType("text"); err == nil {
		t.Fatal("text should fail")
	}
}
