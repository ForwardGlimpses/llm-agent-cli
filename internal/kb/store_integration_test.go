package kb

import (
	"context"
	"os"
	"testing"
)

// TestStoreIntegration exercises the real SQL against PostgreSQL with the
// pgvector extension. It is skipped unless KB_TEST_DSN points at a disposable
// database, because Init --recreate drops the kb_* tables.
func TestStoreIntegration(t *testing.T) {
	dsn := os.Getenv("KB_TEST_DSN")
	if dsn == "" {
		t.Skip("set KB_TEST_DSN to a disposable pgvector database to run integration tests")
	}
	ctx := context.Background()
	store, err := Open(ctx, dsn)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	if err := store.Init(ctx, InitOptions{Dim: 4, Metric: MetricCosine, Recreate: true}); err != nil {
		t.Fatal(err)
	}
	docs := []Document{
		{ID: "a", Title: "A", Content: "alpha", Metadata: map[string]any{"category": "x"}, Embedding: []float32{1, 0, 0, 0}},
		{ID: "b", Title: "B", Content: "beta", Metadata: map[string]any{"category": "x"}, Embedding: []float32{0.9, 0.1, 0, 0}},
		{ID: "c", Title: "C", Content: "gamma", Metadata: map[string]any{"category": "y"}, Embedding: []float32{0, 1, 0, 0}},
		{ID: "d", Title: "D", Content: "delta", Metadata: map[string]any{"category": "y"}, Embedding: []float32{0, 0, 1, 0}},
		{ID: "e", Title: "E", Content: "epsilon", Metadata: map[string]any{"category": "x"}, Embedding: []float32{0, 0, 0, 1}},
		{ID: "f", Title: "F", Content: "zeta", Metadata: map[string]any{"category": "x"}, Embedding: []float32{0.8, 0.2, 0, 0}},
	}
	if n, err := store.Upsert(ctx, docs, 2); err != nil || n != len(docs) {
		t.Fatalf("upsert n=%d err=%v", n, err)
	}
	if n, err := store.Count(ctx); err != nil || n != int64(len(docs)) {
		t.Fatalf("count=%d err=%v", n, err)
	}

	hits, err := store.ExactSearch(ctx, []float32{1, 0, 0, 0}, SearchOptions{TopK: 3})
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 3 || hits[0].ID != "a" {
		t.Fatalf("exact top hits = %+v", hits)
	}
	if hits[0].Distance > 1e-5 {
		t.Fatalf("exact distance = %v, want 0", hits[0].Distance)
	}

	filtered, err := store.Search(ctx, []float32{1, 0, 0, 0}, SearchOptions{TopK: 10, Filter: map[string]string{"category": "x"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(filtered) != 4 {
		t.Fatalf("filtered hits = %d, want 4", len(filtered))
	}
	for _, h := range filtered {
		if h.Metadata["category"] != "x" {
			t.Fatalf("filter leaked %s: %+v", h.ID, h.Metadata)
		}
	}

	if err := store.BuildIndex(ctx, IndexSpec{Type: IndexHNSW, M: 4, EfConstruction: 8}); err != nil {
		t.Fatal(err)
	}
	hits, err = store.Search(ctx, []float32{1, 0, 0, 0}, SearchOptions{TopK: 3, EfSearch: 20})
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 3 || hits[0].ID != "a" {
		t.Fatalf("hnsw hits = %+v", hits)
	}

	if err := store.BuildIndex(ctx, IndexSpec{Type: IndexIVFFlat, Lists: 2}); err != nil {
		t.Fatal(err)
	}
	hits, err = store.Search(ctx, []float32{1, 0, 0, 0}, SearchOptions{TopK: 3, Probes: 2})
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) == 0 || hits[0].ID != "a" {
		t.Fatalf("ivfflat hits = %+v", hits)
	}
	def, size, err := store.IndexInfo(ctx)
	if err != nil || def == "" || size <= 0 {
		t.Fatalf("index info def=%q size=%d err=%v", def, size, err)
	}

	// Upsert is an update, not a duplicate.
	docs[0].Content = "alpha updated"
	docs[0].Title = "A2"
	if _, err := store.Upsert(ctx, docs[:1], 1); err != nil {
		t.Fatal(err)
	}
	if n, _ := store.Count(ctx); n != int64(len(docs)) {
		t.Fatalf("count after upsert = %d", n)
	}
	hits, err = store.ExactSearch(ctx, []float32{1, 0, 0, 0}, SearchOptions{TopK: 1})
	if err != nil {
		t.Fatal(err)
	}
	if hits[0].Title != "A2" {
		t.Fatalf("updated title = %q", hits[0].Title)
	}

	meta, err := store.Meta(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if meta.Dim != 4 || meta.Metric != MetricCosine || !meta.Normalized {
		t.Fatalf("meta = %+v", meta)
	}
	if err := store.EnsureEmbedding(ctx, "hash", "test-model", 4); err != nil {
		t.Fatal(err)
	}
	if err := store.EnsureEmbedding(ctx, "openai", "other-model", 4); err == nil {
		t.Fatal("switching embedding models in one table must fail")
	}
	if err := store.Init(ctx, InitOptions{Dim: 8, Metric: MetricCosine}); err == nil {
		t.Fatal("changing dimension without --recreate must fail")
	}
	if err := store.Init(ctx, InitOptions{Dim: 4, Metric: MetricL2}); err == nil {
		t.Fatal("changing metric without --recreate must fail")
	}
}
