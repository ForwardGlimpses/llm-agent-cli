package kb

import (
	"reflect"
	"testing"
)

func TestGenerateCorpusIsDeterministicAndConsistent(t *testing.T) {
	docs, queries, err := GenerateCorpus(7, 200, 30)
	if err != nil {
		t.Fatal(err)
	}
	if len(docs) != 200 || len(queries) != 30 {
		t.Fatalf("got %d docs, %d queries", len(docs), len(queries))
	}
	docs2, queries2, err := GenerateCorpus(7, 200, 30)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(docs, docs2) || !reflect.DeepEqual(queries, queries2) {
		t.Fatal("same seed produced different output")
	}
	docs3, _, err := GenerateCorpus(8, 200, 30)
	if err != nil {
		t.Fatal(err)
	}
	if reflect.DeepEqual(docs, docs3) {
		t.Fatal("different seeds produced identical corpora")
	}

	byID := make(map[string]Document, len(docs))
	for _, d := range docs {
		if d.ID == "" || d.Title == "" || d.Content == "" {
			t.Fatalf("empty field in %+v", d)
		}
		if _, exists := byID[d.ID]; exists {
			t.Fatalf("duplicate id %s", d.ID)
		}
		byID[d.ID] = d
	}
	filtered := 0
	for _, q := range queries {
		if len(q.RelevantIDs) != 1 {
			t.Fatalf("query %s has %d relevant ids", q.ID, len(q.RelevantIDs))
		}
		doc, ok := byID[q.RelevantIDs[0]]
		if !ok {
			t.Fatalf("query %s points at missing document %s", q.ID, q.RelevantIDs[0])
		}
		for key, want := range q.Filter {
			got, ok := doc.Metadata[key]
			if !ok {
				t.Fatalf("filter key %q not in metadata", key)
			}
			if got != want {
				t.Fatalf("query %s filter %s=%v, doc has %v", q.ID, key, want, got)
			}
		}
		if len(q.Filter) > 0 {
			filtered++
		}
	}
	if filtered == 0 {
		t.Fatal("expected some queries to exercise metadata filters")
	}
}

func TestGenerateCorpusRejectsBadSizes(t *testing.T) {
	if _, _, err := GenerateCorpus(1, 0, 1); err == nil {
		t.Fatal("zero docs should fail")
	}
	if _, _, err := GenerateCorpus(1, 1, -1); err == nil {
		t.Fatal("negative queries should fail")
	}
}
