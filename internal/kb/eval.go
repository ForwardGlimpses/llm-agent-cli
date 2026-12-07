package kb

import (
	"context"
	"fmt"
	"sort"
	"time"
)

// EvalResult is one benchmark configuration.
type EvalResult struct {
	Queries     int           `json:"queries"`
	K           int           `json:"k"`
	Mode        RetrievalMode `json:"mode"`
	RecallAtK   float64       `json:"recall_at_k"`
	MRRAt10     float64       `json:"mrr_at_10"`
	HitAtK      float64       `json:"hit_at_k"`
	Labeled     int           `json:"labeled_queries"`
	P50         time.Duration `json:"-"`
	P95         time.Duration `json:"-"`
	P50MS       float64       `json:"p50_ms"`
	P95MS       float64       `json:"p95_ms"`
	FillP50MS   float64       `json:"fill_p50_ms"`
	FillP95MS   float64       `json:"fill_p95_ms"`
	RerankP50MS float64       `json:"rerank_p50_ms"`
	RerankP95MS float64       `json:"rerank_p95_ms"`
}

// Prepared holds query vectors and exact kNN ground truth, so a parameter
// sweep does not re-embed queries or recompute the brute-force answers.
type Prepared struct {
	Queries  []EvalQuery
	Vectors  [][]float32
	Exact    [][]Hit
	Filters  []map[string]string
	ExactP50 time.Duration
	ExactP95 time.Duration
}

// PrepareEvaluation embeds the queries and computes exact top-N neighbours
// with sequential scans. exactK should be at least K (10 is a good default for
// MRR@10).
func PrepareEvaluation(ctx context.Context, store *Store, emb Embedder, queries []EvalQuery, exactK int, globalFilter map[string]string, progress func(string)) (*Prepared, error) {
	if len(queries) == 0 {
		return nil, fmt.Errorf("no queries to evaluate")
	}
	if exactK <= 0 {
		exactK = 10
	}
	texts := make([]string, len(queries))
	for i, q := range queries {
		texts[i] = q.Text
	}
	if progress != nil {
		progress(fmt.Sprintf("embedding %d queries with %s/%s (%d dims)", len(texts), emb.Provider(), emb.Model(), emb.Dimension()))
	}
	vectors, err := emb.Embed(ctx, texts)
	if err != nil {
		return nil, fmt.Errorf("embed queries: %w", err)
	}
	if len(vectors) != len(queries) {
		return nil, fmt.Errorf("embedder returned %d vectors for %d queries", len(vectors), len(queries))
	}
	p := &Prepared{
		Queries: queries,
		Vectors: vectors,
		Exact:   make([][]Hit, len(queries)),
		Filters: make([]map[string]string, len(queries)),
	}
	durations := make([]time.Duration, 0, len(queries))
	for i, q := range queries {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		filter := mergeFilter(globalFilter, q.Filter)
		p.Filters[i] = filter
		start := time.Now()
		hits, err := store.ExactSearch(ctx, vectors[i], SearchOptions{TopK: exactK, Filter: filter, DistinctDoc: true})
		durations = append(durations, time.Since(start))
		if err != nil {
			return nil, fmt.Errorf("exact search for %s: %w", q.ID, err)
		}
		p.Exact[i] = hits
		if progress != nil && (i+1)%50 == 0 {
			progress(fmt.Sprintf("exact ground truth: %d/%d", i+1, len(queries)))
		}
	}
	p.ExactP50, p.ExactP95 = percentile(durations, 50), percentile(durations, 95)
	return p, nil
}

// Evaluate runs vector ANN queries against prepared ground truth.
func (p *Prepared) Evaluate(ctx context.Context, store *Store, k, efSearch, probes int, iterativeScan string, warmup int) (EvalResult, error) {
	return p.EvaluateMode(ctx, store, k, efSearch, probes, iterativeScan, warmup, ModeVector, 0)
}

// EvaluateMode runs one retrieval strategy (vector, hybrid or hybrid_rerank)
// against the prepared vector ground truth.
func (p *Prepared) EvaluateMode(ctx context.Context, store *Store, k, efSearch, probes int, iterativeScan string, warmup int, mode RetrievalMode, candidates int) (EvalResult, error) {
	if k <= 0 {
		k = 5
	}
	topN := k
	if topN < 10 {
		topN = 10
	}
	res := EvalResult{Queries: len(p.Queries), K: k, Mode: mode}
	if len(p.Queries) == 0 {
		return res, fmt.Errorf("no prepared queries")
	}
	run := func(i int) ([]Hit, time.Duration, RetrievalStats, error) {
		start := time.Now()
		hits, stats, err := store.Retrieve(ctx, p.Queries[i].Text, p.Vectors[i], SearchOptions{
			TopK:          topN,
			Filter:        p.Filters[i],
			EfSearch:      efSearch,
			Probes:        probes,
			IterativeScan: iterativeScan,
			Mode:          mode,
			Candidates:    candidates,
			Rerank:        mode == ModeHybridRerank,
			DistinctDoc:   true,
		})
		return hits, time.Since(start), stats, err
	}
	for i := 0; i < warmup && i < len(p.Queries); i++ {
		if _, _, _, err := run(i); err != nil {
			return res, fmt.Errorf("warmup query %s: %w", p.Queries[i].ID, err)
		}
	}

	var (
		recallSum  float64
		mrrSum     float64
		hitSum     float64
		durations  = make([]time.Duration, 0, len(p.Queries))
		fillDurs   = make([]time.Duration, 0, len(p.Queries))
		rerankDurs = make([]time.Duration, 0, len(p.Queries))
	)
	for i := range p.Queries {
		hits, elapsed, stats, err := run(i)
		if err != nil {
			return res, fmt.Errorf("query %s: %w", p.Queries[i].ID, err)
		}
		durations = append(durations, elapsed)
		fillDurs = append(fillDurs, time.Duration(stats.FillMS*float64(time.Millisecond)))
		rerankDurs = append(rerankDurs, time.Duration(stats.RerankMS*float64(time.Millisecond)))
		exact := p.Exact[i]
		// ANN recall@K against the exact top-K document set.
		exactSet := make(map[string]bool, k)
		for j := 0; j < k && j < len(exact); j++ {
			exactSet[exact[j].DocID] = true
		}
		found := 0
		for j := 0; j < k && j < len(hits); j++ {
			if exactSet[hits[j].DocID] {
				found++
			}
		}
		recallSum += float64(found) / float64(k)
		// MRR@10: reciprocal rank of the exact nearest document.
		if len(exact) > 0 {
			for rank, h := range hits {
				if rank >= 10 {
					break
				}
				if h.DocID == exact[0].DocID {
					mrrSum += 1 / float64(rank+1)
					break
				}
			}
		}
		// Hit@K uses the labelled source document, if any.
		if len(p.Queries[i].RelevantIDs) > 0 {
			res.Labeled++
			relevant := make(map[string]bool, len(p.Queries[i].RelevantIDs))
			for _, id := range p.Queries[i].RelevantIDs {
				relevant[id] = true
			}
			for j := 0; j < k && j < len(hits); j++ {
				if relevant[hits[j].DocID] {
					hitSum++
					break
				}
			}
		}
	}
	res.RecallAtK = recallSum / float64(len(p.Queries))
	res.MRRAt10 = mrrSum / float64(len(p.Queries))
	if res.Labeled > 0 {
		res.HitAtK = hitSum / float64(res.Labeled)
	}
	res.P50, res.P95 = percentile(durations, 50), percentile(durations, 95)
	res.P50MS = float64(res.P50.Microseconds()) / 1000
	res.P95MS = float64(res.P95.Microseconds()) / 1000
	if fillDurs != nil {
		f50 := percentile(fillDurs, 50)
		f95 := percentile(fillDurs, 95)
		res.FillP50MS = float64(f50.Microseconds()) / 1000
		res.FillP95MS = float64(f95.Microseconds()) / 1000
	}
	if rerankDurs != nil {
		r50 := percentile(rerankDurs, 50)
		r95 := percentile(rerankDurs, 95)
		res.RerankP50MS = float64(r50.Microseconds()) / 1000
		res.RerankP95MS = float64(r95.Microseconds()) / 1000
	}
	return res, nil
}

func mergeFilter(global, query map[string]string) map[string]string {
	if len(global) == 0 && len(query) == 0 {
		return nil
	}
	out := make(map[string]string, len(global)+len(query))
	for k, v := range global {
		out[k] = v
	}
	for k, v := range query {
		out[k] = v
	}
	return out
}

func percentile(durations []time.Duration, p float64) time.Duration {
	if len(durations) == 0 {
		return 0
	}
	sorted := append([]time.Duration(nil), durations...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
	idx := int(float64(len(sorted))*p/100+0.999999) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

// SweepRow is one line of the benchmark table.
type SweepRow struct {
	Index      string  `json:"index"`
	Build      string  `json:"build"`
	QueryParam string  `json:"query_param"`
	RecallAtK  float64 `json:"recall_at_k"`
	MRRAt10    float64 `json:"mrr_at_10"`
	HitAtK     float64 `json:"hit_at_k"`
	P50MS      float64 `json:"p50_ms"`
	P95MS      float64 `json:"p95_ms"`
	BuildMS    int64   `json:"build_ms"`
	IndexBytes int64   `json:"index_bytes"`
}

type queryParam struct {
	label  string
	ef     int
	probes int
}

// SweepConfig selects the grid. Full expands the build-parameter grid; the
// default is a focused grid that answers "which knob moves recall?" quickly.
type SweepConfig struct {
	K        int
	ExactK   int
	Warmup   int
	Full     bool
	Progress func(string)
}

// DefaultSweepSpecs returns the index builds explored by Sweep.
func DefaultSweepSpecs(full bool) []IndexSpec {
	specs := []IndexSpec{
		{Type: IndexHNSW, M: 16, EfConstruction: 64},
		{Type: IndexHNSW, M: 8, EfConstruction: 64},
		{Type: IndexHNSW, M: 32, EfConstruction: 64},
		{Type: IndexHNSW, M: 16, EfConstruction: 32},
		{Type: IndexHNSW, M: 16, EfConstruction: 128},
		{Type: IndexIVFFlat, Lists: 64},
		{Type: IndexIVFFlat, Lists: 128},
		{Type: IndexIVFFlat, Lists: 256},
	}
	if full {
		specs = append(specs,
			IndexSpec{Type: IndexHNSW, M: 8, EfConstruction: 32},
			IndexSpec{Type: IndexHNSW, M: 8, EfConstruction: 128},
			IndexSpec{Type: IndexHNSW, M: 32, EfConstruction: 32},
			IndexSpec{Type: IndexHNSW, M: 32, EfConstruction: 128},
			IndexSpec{Type: IndexIVFFlat, Lists: 32},
			IndexSpec{Type: IndexIVFFlat, Lists: 512},
		)
	}
	return specs
}

// Sweep builds every index spec, varies ef_search/probes, and returns the rows
// in execution order. The exact baseline is included as the first row.
func Sweep(ctx context.Context, store *Store, emb Embedder, queries []EvalQuery, cfg SweepConfig) ([]SweepRow, error) {
	if cfg.K <= 0 {
		cfg.K = 5
	}
	if cfg.ExactK < cfg.K {
		cfg.ExactK = 10
	}
	if cfg.ExactK < cfg.K {
		cfg.ExactK = cfg.K
	}
	if cfg.Warmup < 0 {
		cfg.Warmup = 0
	}
	progress := cfg.Progress
	if progress == nil {
		progress = func(string) {}
	}
	prepared, err := PrepareEvaluation(ctx, store, emb, queries, cfg.ExactK, nil, progress)
	if err != nil {
		return nil, err
	}
	exactHit, exactLabeled := 0, 0
	for i, q := range prepared.Queries {
		if len(q.RelevantIDs) == 0 {
			continue
		}
		exactLabeled++
		relevant := make(map[string]bool, len(q.RelevantIDs))
		for _, id := range q.RelevantIDs {
			relevant[id] = true
		}
		for j := 0; j < cfg.K && j < len(prepared.Exact[i]); j++ {
			if relevant[prepared.Exact[i][j].ID] {
				exactHit++
				break
			}
		}
	}
	exactHitAtK := 0.0
	if exactLabeled > 0 {
		exactHitAtK = float64(exactHit) / float64(exactLabeled)
	}
	rows := []SweepRow{{
		Index:      "exact",
		Build:      "sequential scan",
		QueryParam: "-",
		RecallAtK:  1,
		MRRAt10:    1,
		HitAtK:     exactHitAtK,
		P50MS:      float64(prepared.ExactP50.Microseconds()) / 1000,
		P95MS:      float64(prepared.ExactP95.Microseconds()) / 1000,
	}}

	for _, spec := range DefaultSweepSpecs(cfg.Full) {
		if err := ctx.Err(); err != nil {
			return rows, err
		}
		progress(fmt.Sprintf("building %s", spec))
		start := time.Now()
		if err := store.BuildIndex(ctx, spec); err != nil {
			return rows, fmt.Errorf("build %s: %w", spec, err)
		}
		buildMS := time.Since(start).Milliseconds()
		_, indexBytes, err := store.IndexInfo(ctx)
		if err != nil {
			return rows, err
		}

		var params []queryParam
		if spec.Type == IndexHNSW {
			for _, ef := range []int{2, 4, 8, 16, 32, 64, 128} {
				params = append(params, queryParam{label: fmt.Sprintf("ef_search=%d", ef), ef: ef})
			}
		} else {
			for _, probes := range []int{1, 2, 4, 8, 16, 32} {
				params = append(params, queryParam{label: fmt.Sprintf("probes=%d", probes), probes: probes})
			}
		}
		for _, p := range params {
			progress(fmt.Sprintf("%s · %s", spec, p.label))
			res, err := prepared.Evaluate(ctx, store, cfg.K, p.ef, p.probes, "", cfg.Warmup)
			if err != nil {
				return rows, fmt.Errorf("%s %s: %w", spec, p.label, err)
			}
			rows = append(rows, SweepRow{
				Index:      string(spec.Type),
				Build:      spec.String(),
				QueryParam: p.label,
				RecallAtK:  res.RecallAtK,
				MRRAt10:    res.MRRAt10,
				HitAtK:     res.HitAtK,
				P50MS:      res.P50MS,
				P95MS:      res.P95MS,
				BuildMS:    buildMS,
				IndexBytes: indexBytes,
			})
		}
	}
	return rows, nil
}
