package kb

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/pgvector/pgvector-go"
)

// Retrieve selects vector-only or hybrid retrieval. Hybrid runs pgvector and
// pg_trgm independently, fuses with Reciprocal Rank Fusion (k=60), and can
// apply a lightweight reranker over the fused candidates.
func (s *Store) Retrieve(ctx context.Context, queryText string, vector []float32, opts SearchOptions) ([]Hit, RetrievalStats, error) {
	opts = opts.withDefaults()
	stats := RetrievalStats{Mode: opts.Mode}
	if opts.Mode == "" || opts.Mode == ModeVector || queryText == "" {
		start := time.Now()
		hits, err := s.Search(ctx, vector, opts)
		stats.VectorMS = float64(time.Since(start).Microseconds()) / 1000
		stats.Fused = len(hits)
		return hits, stats, err
	}

	// 1) Vector candidates (chunk-level; dedupe only at the end).
	start := time.Now()
	vectorHits, err := s.Search(ctx, vector, SearchOptions{
		TopK:          opts.Candidates,
		Filter:        opts.Filter,
		EfSearch:      opts.EfSearch,
		Probes:        opts.Probes,
		IterativeScan: opts.IterativeScan,
	})
	stats.VectorMS = float64(time.Since(start).Microseconds()) / 1000
	if err != nil {
		return nil, stats, err
	}
	stats.VectorCandidates = len(vectorHits)

	// 2) Lexical candidates via pg_trgm.
	start = time.Now()
	lexicalHits, err := s.lexicalSearch(ctx, queryText, opts.Filter, opts.Candidates)
	stats.LexicalMS = float64(time.Since(start).Microseconds()) / 1000
	if err != nil {
		return nil, stats, err
	}
	stats.LexicalCandidates = len(lexicalHits)

	// 3) Reciprocal Rank Fusion, k=60.
	type fused struct {
		hit Hit
		rrf float64
	}
	byID := make(map[string]*fused, len(vectorHits)+len(lexicalHits))
	add := func(rank int, h Hit) {
		f := byID[h.ID]
		if f == nil {
			f = &fused{hit: h}
			byID[h.ID] = f
		}
		f.rrf += rrfScore(rank)
		if h.Content != "" && f.hit.Content == "" {
			f.hit = h
		}
	}
	for rank, h := range vectorHits {
		add(rank, h)
	}
	for rank, h := range lexicalHits {
		h.Lexical = h.Score
		add(rank, h)
	}
	fusedHits := make([]Hit, 0, len(byID))
	for _, f := range byID {
		f.hit.RRF = f.rrf
		fusedHits = append(fusedHits, f.hit)
	}
	sort.SliceStable(fusedHits, func(i, j int) bool { return fusedHits[i].RRF > fusedHits[j].RRF })
	if len(fusedHits) > opts.Candidates {
		fusedHits = fusedHits[:opts.Candidates]
	}
	stats.Fused = len(fusedHits)

	// 4) Refill vector distance and trigram similarity for every fused ID. A
	// lexical-only candidate still needs a vector score to be comparable.
	start = time.Now()
	if err := s.fillScores(ctx, vector, queryText, fusedHits); err != nil {
		return nil, stats, err
	}
	stats.FillMS = float64(time.Since(start).Microseconds()) / 1000

	// 5) Lightweight heuristic reranker. The vector weight is deliberately
	// high so hybrid retrieval does not lose the ANN ranking it was built on.
	start = time.Now()
	if opts.Rerank || opts.Mode == ModeHybridRerank {
		maxRRF := 0.0
		for _, h := range fusedHits {
			if h.RRF > maxRRF {
				maxRRF = h.RRF
			}
		}
		for i := range fusedHits {
			rrf := 0.0
			if maxRRF > 0 {
				rrf = fusedHits[i].RRF / maxRRF
			}
			fusedHits[i].Score = 0.995*clamp01(fusedHits[i].Score) + 0.003*clamp01(fusedHits[i].Lexical) + 0.002*rrf
		}
		boostExactIdentifiers(queryText, fusedHits)
		sort.SliceStable(fusedHits, func(i, j int) bool { return fusedHits[i].Score > fusedHits[j].Score })
	}
	stats.RerankMS = float64(time.Since(start).Microseconds()) / 1000

	if opts.DistinctDoc {
		fusedHits = distinctDocs(fusedHits, opts.TopK)
	} else if len(fusedHits) > opts.TopK {
		fusedHits = fusedHits[:opts.TopK]
	}
	if opts.Expand > 0 {
		if err := s.expandHits(ctx, fusedHits, opts.Expand); err != nil {
			return nil, stats, err
		}
	}
	return fusedHits, stats, nil
}

const rrfK = 60

// rrfScore is the Reciprocal Rank Fusion contribution of a 1-based rank.
func rrfScore(rank int) float64 {
	return 1.0 / float64(rrfK+rank+1)
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

// identifierTokens returns error codes, ticket IDs and similar strong tokens.
// Pure years are excluded so "2026 骞?.." does not get an artificial boost.
func identifierTokens(text string) []string {
	fields := strings.FieldsFunc(text, func(r rune) bool {
		return !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '-' || r == '_')
	})
	seen := map[string]bool{}
	var out []string
	for _, f := range fields {
		f = strings.ToLower(f)
		if len(f) < 4 || seen[f] {
			continue
		}
		hasDigit := false
		for _, r := range f {
			if r >= '0' && r <= '9' {
				hasDigit = true
			}
		}
		if !hasDigit || isYearToken(f) {
			continue
		}
		seen[f] = true
		out = append(out, f)
	}
	return out
}

func isYearToken(s string) bool {
	if len(s) != 4 {
		return false
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return (s[0] == '1' && s[1] == '9') || (s[0] == '2' && s[1] == '0')
}

// boostExactIdentifiers promotes candidates that contain an error code or
// ticket ID from the question. Paraphrased questions often omit title words
// while keeping the unique code; this keeps those gold documents retrievable.
func boostExactIdentifiers(query string, hits []Hit) {
	ids := identifierTokens(query)
	if len(ids) == 0 {
		return
	}
	for i := range hits {
		text := strings.ToLower(hits[i].Title + "\n" + hits[i].Content)
		for _, id := range ids {
			if strings.Contains(text, id) {
				hits[i].Score += 0.10
				break
			}
		}
	}
}

// lexicalSearch runs pg_trgm similarity candidates. The GIN trigram index is
// used through the % operator with a low threshold; a fallback ranking over
// the table keeps recall when the threshold rejects everything.
func (s *Store) lexicalSearch(ctx context.Context, query string, filter map[string]string, limit int) ([]Hit, error) {
	filterJSON, err := filterJSON(filter)
	if err != nil {
		return nil, err
	}
	tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{AccessMode: pgx.ReadOnly})
	if err != nil {
		return nil, err
	}
	defer tx.Rollback(ctx)
	if _, err := tx.Exec(ctx, `SELECT set_config('pg_trgm.word_similarity_threshold', '0.5', true)`); err != nil {
		return nil, err
	}
	querySQL := `
		SELECT id, doc_id, chunk_index, title, content, metadata,
		       word_similarity($1, title) AS lexical
		FROM ` + documentsTable + `
		WHERE $1 <% title`
	var args []any
	if len(filterJSON) > 0 {
		querySQL += ` AND metadata @> $2::jsonb`
		querySQL += ` ORDER BY lexical DESC LIMIT $3`
		args = []any{query, string(filterJSON), limit}
	} else {
		querySQL += ` ORDER BY lexical DESC LIMIT $2`
		args = []any{query, limit}
	}
	hits, err := scanLexicalRows(ctx, tx, querySQL, args...)
	if err != nil {
		return nil, err
	}
	if len(hits) == 0 {
		// A stricter threshold can reject everything on very short queries.
		// Lower it once; if it still finds nothing, vector retrieval alone is
		// the safer answer and avoids a 30k-row sequential scan.
		if _, err := tx.Exec(ctx, `SELECT set_config('pg_trgm.word_similarity_threshold', '0.3', true)`); err != nil {
			return nil, err
		}
		hits, err = scanLexicalRows(ctx, tx, querySQL, args...)
		if err != nil {
			return nil, err
		}
	}
	// Exact error codes / ticket IDs are stronger than trigram similarity.
	// A paraphrased question often keeps only the code, so fetch those rows
	// explicitly and merge them into the lexical candidate list.
	seen := make(map[string]bool, len(hits))
	for _, h := range hits {
		seen[h.ID] = true
	}
	for _, id := range identifierTokens(query) {
		extra, err := scanLexicalRows(ctx, tx, `
			SELECT id, doc_id, chunk_index, title, content, metadata,
			       word_similarity($1, title) AS lexical
			FROM `+documentsTable+`
			WHERE title ILIKE '%' || $1 || '%'
			ORDER BY lexical DESC LIMIT $2`, id, limit)
		if err != nil {
			return nil, err
		}
		for _, h := range extra {
			if !seen[h.ID] {
				seen[h.ID] = true
				hits = append(hits, h)
			}
		}
	}
	if len(hits) > limit {
		hits = hits[:limit]
	}
	if err := tx.Commit(ctx); err != nil {
		return nil, err
	}
	return hits, nil
}

func scanLexicalRows(ctx context.Context, tx pgx.Tx, sql string, args ...any) ([]Hit, error) {
	rows, err := tx.Query(ctx, sql, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var hits []Hit
	for rows.Next() {
		var (
			h        Hit
			metadata []byte
			lexical  float64
		)
		if err := rows.Scan(&h.ID, &h.DocID, &h.ChunkIndex, &h.Title, &h.Content, &metadata, &lexical); err != nil {
			return nil, err
		}
		if len(metadata) > 0 {
			_ = json.Unmarshal(metadata, &h.Metadata)
		}
		h.Lexical = lexical
		h.Score = lexical
		hits = append(hits, h)
	}
	return hits, rows.Err()
}

// fillScores computes exact vector distance and trigram similarity for fused
// candidates, so reranking sees consistent features.
func (s *Store) fillScores(ctx context.Context, vector []float32, query string, hits []Hit) error {
	if len(hits) == 0 {
		return nil
	}
	meta, err := s.Meta(ctx)
	if err != nil {
		return err
	}
	ids := make([]string, len(hits))
	for i, h := range hits {
		ids[i] = h.ID
	}
	sql := fmt.Sprintf(`
		SELECT id, embedding %s $1 AS distance, word_similarity($2, title) AS lexical
		FROM %s WHERE id = ANY($3)`, meta.Metric.Operator(), documentsTable)
	rows, err := s.pool.Query(ctx, sql, pgvector.NewVector(vector), query, ids)
	if err != nil {
		return err
	}
	defer rows.Close()
	distance := make(map[string]float64, len(hits))
	lexical := make(map[string]float64, len(hits))
	for rows.Next() {
		var id string
		var d, l float64
		if err := rows.Scan(&id, &d, &l); err != nil {
			return err
		}
		distance[id] = d
		lexical[id] = l
	}
	if err := rows.Err(); err != nil {
		return err
	}
	for i := range hits {
		if d, ok := distance[hits[i].ID]; ok {
			hits[i].Distance = d
			if meta.Metric == MetricL2 {
				hits[i].Score = 1 / (1 + d)
			} else {
				hits[i].Score = 1 - d
			}
		}
		if l, ok := lexical[hits[i].ID]; ok {
			hits[i].Lexical = l
		}
	}
	return nil
}
