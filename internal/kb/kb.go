// Package kb implements a pgvector-backed knowledge base: schema management,
// batch upsert, exact and approximate nearest-neighbour search, metadata
// filtering, and a reproducible recall/MRR evaluation harness.
//
// Vectors are L2-normalised before they are stored. That makes cosine
// distance (1 - cosine similarity) and L2 distance (sqrt(2 - 2*cos)) rank
// documents identically, while cosine avoids the square root and is
// invariant to the magnitude of the embedding model output.
package kb

import (
	"context"
	"fmt"
	"strings"
)

// Metric is the distance used by the vector index and by queries.
type Metric string

const (
	// MetricCosine uses pgvector's cosine distance operator <=>.
	MetricCosine Metric = "cosine"
	// MetricL2 uses pgvector's Euclidean distance operator <->.
	MetricL2 Metric = "l2"
)

// ParseMetric validates a metric name.
func ParseMetric(s string) (Metric, error) {
	switch Metric(strings.ToLower(strings.TrimSpace(s))) {
	case "", MetricCosine:
		return MetricCosine, nil
	case MetricL2:
		return MetricL2, nil
	default:
		return "", fmt.Errorf("unknown metric %q (want cosine or l2)", s)
	}
}

// Operator returns the pgvector distance operator for the metric.
func (m Metric) Operator() string {
	if m == MetricL2 {
		return "<->"
	}
	return "<=>"
}

// Opclass returns the pgvector operator class used by an index.
func (m Metric) Opclass() string {
	if m == MetricL2 {
		return "vector_l2_ops"
	}
	return "vector_cosine_ops"
}

// String implements fmt.Stringer.
func (m Metric) String() string { return string(m) }

// Document is one row of the knowledge base. Embedding is not part of the
// JSONL corpus format; it is filled in by an Embedder during ingestion.
//
// v0.3 stores chunks, not whole documents: ID is the chunk primary key
// ("docID#003"), DocID points at the source document and ChunkIndex is its
// position. For legacy 1-row-per-document ingestion both equal ID and 0.
type Document struct {
	ID         string         `json:"id"`
	DocID      string         `json:"doc_id,omitempty"`
	ChunkIndex int            `json:"chunk_index"`
	Title      string         `json:"title"`
	Content    string         `json:"content"`
	Metadata   map[string]any `json:"metadata,omitempty"`
	Embedding  []float32      `json:"-"`
}

// Hit is one search result (one chunk). Chunks is populated by neighbor
// expansion and contains the surrounding chunks of the same document.
type Hit struct {
	ID         string         `json:"id"`
	DocID      string         `json:"doc_id"`
	ChunkIndex int            `json:"chunk_index"`
	Title      string         `json:"title"`
	Content    string         `json:"content"`
	Metadata   map[string]any `json:"metadata,omitempty"`
	Distance   float64        `json:"distance"`
	// Score is cosine similarity for MetricCosine (1 - distance). For L2 it is
	// 1 / (1 + distance), a monotonic convenience value, not a true similarity.
	Score float64 `json:"score"`
	// Lexical is the pg_trgm similarity, set by hybrid retrieval.
	Lexical float64 `json:"lexical,omitempty"`
	// RRF is the reciprocal-rank-fusion score, set by hybrid retrieval.
	RRF float64 `json:"rrf,omitempty"`
	// Chunks holds the expanded neighbor chunks (including this chunk).
	Chunks []Hit `json:"chunks,omitempty"`
}

// RetrievalMode selects vector-only or hybrid retrieval.
type RetrievalMode string

const (
	ModeVector       RetrievalMode = "vector"
	ModeHybrid       RetrievalMode = "hybrid"
	ModeHybridRerank RetrievalMode = "hybrid_rerank"
)

// ParseRetrievalMode validates a CLI mode.
func ParseRetrievalMode(s string) (RetrievalMode, error) {
	switch RetrievalMode(strings.ToLower(strings.TrimSpace(s))) {
	case "", ModeVector:
		return ModeVector, nil
	case ModeHybrid:
		return ModeHybrid, nil
	case ModeHybridRerank, "hybrid-rerank", "rerank":
		return ModeHybridRerank, nil
	default:
		return "", fmt.Errorf("unknown retrieval mode %q (want vector, hybrid or hybrid_rerank)", s)
	}
}

// SearchOptions controls one query.
type SearchOptions struct {
	TopK int
	// Filter is a set of exact metadata matches, translated to JSONB
	// containment: metadata @> '{"category":"API 接入"}'.
	Filter map[string]string
	// EfSearch sets hnsw.ef_search for the statement (0 keeps the DB default).
	EfSearch int
	// Probes sets ivfflat.probes for the statement (0 keeps the DB default).
	Probes int
	// IterativeScan is "off", "relaxed_order" or "strict_order". It lets
	// pgvector keep scanning when a metadata filter removes candidates.
	IterativeScan string
	// Mode selects vector-only or hybrid retrieval.
	Mode RetrievalMode
	// Candidates is the size of each recall list before RRF/rerank (default 50).
	Candidates int
	// Rerank enables the lightweight heuristic reranker after RRF.
	Rerank bool
	// Expand > 0 attaches that many neighboring chunks on each side.
	Expand int
	// DistinctDoc keeps only the best chunk per source document.
	DistinctDoc bool
}

func (o SearchOptions) withDefaults() SearchOptions {
	if o.TopK <= 0 {
		o.TopK = 5
	}
	if o.TopK > 1000 {
		o.TopK = 1000
	}
	if o.Candidates <= 0 {
		o.Candidates = 50
	}
	if o.Candidates > 500 {
		o.Candidates = 500
	}
	if o.Expand < 0 {
		o.Expand = 0
	}
	if o.Expand > 5 {
		o.Expand = 5
	}
	return o
}

// IndexType is the ANN index implementation.
type IndexType string

const (
	IndexNone    IndexType = "none"
	IndexHNSW    IndexType = "hnsw"
	IndexIVFFlat IndexType = "ivfflat"
	// IndexExact means "do not build an index; scan sequentially".
	IndexExact IndexType = "exact"
)

// IndexSpec describes an index build. The fields are pointers-free on purpose:
// unused values are ignored by the respective index type.
type IndexSpec struct {
	Type IndexType `json:"type"`
	// HNSW
	M              int `json:"m,omitempty"`
	EfConstruction int `json:"ef_construction,omitempty"`
	// IVFFlat
	Lists int `json:"lists,omitempty"`
}

// DefaultIndexSpec returns a reasonable HNSW configuration for 10k vectors.
func DefaultIndexSpec() IndexSpec {
	return IndexSpec{Type: IndexHNSW, M: 16, EfConstruction: 64}
}

// Validate checks parameter ranges before they are interpolated into DDL.
func (s IndexSpec) Validate() error {
	switch s.Type {
	case IndexNone, IndexExact:
		return nil
	case IndexHNSW:
		if s.M < 2 || s.M > 100 {
			return fmt.Errorf("hnsw m must be between 2 and 100, got %d", s.M)
		}
		if s.EfConstruction < 4 || s.EfConstruction > 4096 {
			return fmt.Errorf("hnsw ef_construction must be between 4 and 4096, got %d", s.EfConstruction)
		}
	case IndexIVFFlat:
		if s.Lists < 1 || s.Lists > 100000 {
			return fmt.Errorf("ivfflat lists must be between 1 and 100000, got %d", s.Lists)
		}
	default:
		return fmt.Errorf("unknown index type %q (want hnsw, ivfflat, exact or none)", s.Type)
	}
	return nil
}

// String returns a compact label used by benchmark tables.
func (s IndexSpec) String() string {
	switch s.Type {
	case IndexHNSW:
		return fmt.Sprintf("hnsw(m=%d,ef_construction=%d)", s.M, s.EfConstruction)
	case IndexIVFFlat:
		return fmt.Sprintf("ivfflat(lists=%d)", s.Lists)
	case IndexExact, IndexNone:
		return "exact"
	default:
		return string(s.Type)
	}
}

// Meta is the embedding/index configuration stored next to the table. Mixing
// vectors from different models in one table silently destroys retrieval
// quality, so the store refuses to do it.
type Meta struct {
	Dim        int
	Metric     Metric
	Provider   string
	Model      string
	Normalized bool
}

// Embedder turns text into vectors. Implementations must return one vector per
// input, in input order, each of exactly Dimension() float32s.
type Embedder interface {
	Provider() string
	Model() string
	Dimension() int
	Embed(ctx context.Context, texts []string) ([][]float32, error)
}

// Searcher is the subset of Store used by the agent tool (and easy to stub in
// tests).
type Searcher interface {
	Search(ctx context.Context, vector []float32, opts SearchOptions) ([]Hit, error)
}

// RetrievalStats records where time went inside one hybrid query.
type RetrievalStats struct {
	Mode              RetrievalMode `json:"mode"`
	VectorCandidates  int           `json:"vector_candidates"`
	LexicalCandidates int           `json:"lexical_candidates"`
	Fused             int           `json:"fused"`
	VectorMS          float64       `json:"vector_ms"`
	LexicalMS         float64       `json:"lexical_ms"`
	FillMS            float64       `json:"fill_ms"`
	RerankMS          float64       `json:"rerank_ms"`
}

// Retriever is the hybrid-retrieval interface used by the RAG tool.
type Retriever interface {
	Retrieve(ctx context.Context, queryText string, vector []float32, opts SearchOptions) ([]Hit, RetrievalStats, error)
}
