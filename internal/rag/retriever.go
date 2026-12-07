package rag

import (
	"context"
	"fmt"

	"agentcli/internal/kb"
)

// KBRetriever adapts the pgvector store to the RAG Retriever interface.
type KBRetriever struct {
	Store      *kb.Store
	Embedder   kb.Embedder
	EfSearch   int
	Candidates int
}

// Retrieve embeds the question and runs hybrid RRF retrieval with neighbor
// expansion.
func (r *KBRetriever) Retrieve(ctx context.Context, question string, topK int) ([]Context, error) {
	if r.Store == nil || r.Embedder == nil {
		return nil, fmt.Errorf("rag: store and embedder are required")
	}
	vectors, err := r.Embedder.Embed(ctx, []string{question})
	if err != nil {
		return nil, err
	}
	if len(vectors) != 1 {
		return nil, fmt.Errorf("rag: embedder returned %d vectors for one question", len(vectors))
	}
	hits, _, err := r.Store.Retrieve(ctx, question, vectors[0], kb.SearchOptions{
		TopK:        topK,
		Mode:        kb.ModeHybridRerank,
		Candidates:  r.Candidates,
		EfSearch:    r.EfSearch,
		Expand:      1,
		DistinctDoc: true,
		Rerank:      true,
	})
	if err != nil {
		return nil, err
	}
	return BuildContexts(hits), nil
}
