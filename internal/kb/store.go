package kb

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/pgvector/pgvector-go"
	pgxvec "github.com/pgvector/pgvector-go/pgx"
)

const (
	documentsTable = "kb_documents"
	metaTable      = "kb_meta"
	vectorIndex    = "kb_documents_embedding_idx"
	metadataIndex  = "kb_documents_metadata_gin"
	docChunkIndex  = "kb_documents_doc_chunk_uidx"
	contentTrgmIdx = "kb_documents_content_trgm"
	titleTrgmIdx   = "kb_documents_title_trgm"
)

// Store is a pgvector-backed document store. It is safe for concurrent use.
type Store struct {
	pool *pgxpool.Pool
}

// Open connects to PostgreSQL and registers the pgvector types on every
// connection in the pool. A bootstrap connection creates the extension first:
// pgx cannot register the vector type on a brand-new database before
// `CREATE EXTENSION vector` has run.
func Open(ctx context.Context, dsn string) (*Store, error) {
	if strings.TrimSpace(dsn) == "" {
		return nil, fmt.Errorf("database DSN is empty (set --dsn or KB_DSN)")
	}
	bootstrapCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	if bootstrap, err := pgx.Connect(bootstrapCtx, dsn); err == nil {
		_, _ = bootstrap.Exec(bootstrapCtx, `CREATE EXTENSION IF NOT EXISTS vector`)
		_ = bootstrap.Close(bootstrapCtx)
	}
	cancel()
	cfg, err := pgxpool.ParseConfig(dsn)
	if err != nil {
		return nil, fmt.Errorf("parse DSN: %w", err)
	}
	if cfg.MaxConns < 4 {
		cfg.MaxConns = 8
	}
	cfg.AfterConnect = func(ctx context.Context, conn *pgx.Conn) error {
		return pgxvec.RegisterTypes(ctx, conn)
	}
	pool, err := pgxpool.NewWithConfig(ctx, cfg)
	if err != nil {
		return nil, fmt.Errorf("connect: %w", err)
	}
	pingCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	if err := pool.Ping(pingCtx); err != nil {
		pool.Close()
		return nil, fmt.Errorf("ping database: %w", err)
	}
	return &Store{pool: pool}, nil
}

// Close releases the connection pool.
func (s *Store) Close() {
	if s != nil && s.pool != nil {
		s.pool.Close()
	}
}

// InitOptions configures the schema.
type InitOptions struct {
	Dim      int
	Metric   Metric
	Recreate bool
}

// Init creates the extension, the documents table, the metadata GIN index and
// the kb_meta configuration row. It refuses to change the dimension of an
// existing table, because doing so silently invalidates every stored vector.
func (s *Store) Init(ctx context.Context, opts InitOptions) error {
	if opts.Dim <= 0 || opts.Dim > 2000 {
		return fmt.Errorf("dimension must be between 1 and 2000, got %d", opts.Dim)
	}
	metric, err := ParseMetric(string(opts.Metric))
	if err != nil {
		return err
	}
	if _, err := s.pool.Exec(ctx, `CREATE EXTENSION IF NOT EXISTS vector`); err != nil {
		return fmt.Errorf("create extension vector: %w (is this a pgvector database?)", err)
	}
	if _, err := s.pool.Exec(ctx, `CREATE EXTENSION IF NOT EXISTS pg_trgm`); err != nil {
		return fmt.Errorf("create extension pg_trgm: %w", err)
	}
	if opts.Recreate {
		if _, err := s.pool.Exec(ctx, `DROP TABLE IF EXISTS `+documentsTable+` CASCADE`); err != nil {
			return fmt.Errorf("drop documents table: %w", err)
		}
		if _, err := s.pool.Exec(ctx, `DROP TABLE IF EXISTS `+metaTable+` CASCADE`); err != nil {
			return fmt.Errorf("drop meta table: %w", err)
		}
	}

	var existing string
	row := s.pool.QueryRow(ctx, `
		SELECT COALESCE(format_type(a.atttypid, a.atttypmod), '')
		FROM pg_attribute a
		WHERE a.attrelid = to_regclass('`+documentsTable+`') AND a.attname = 'embedding'`)
	if err := row.Scan(&existing); err != nil && !errors.Is(err, pgx.ErrNoRows) {
		return fmt.Errorf("inspect existing table: %w", err)
	}
	if existing != "" {
		oldDim, err := parseVectorType(existing)
		if err != nil {
			return err
		}
		if oldDim != opts.Dim {
			return fmt.Errorf("table %s already stores vector(%d), refusing to switch to vector(%d); use --recreate to rebuild",
				documentsTable, oldDim, opts.Dim)
		}
	}
	// A metric change is just as dangerous as a dimension change: the index
	// opclass and the ORDER BY operator would silently disagree.
	var metaExists bool
	if err := s.pool.QueryRow(ctx, `SELECT to_regclass('`+metaTable+`') IS NOT NULL`).Scan(&metaExists); err != nil {
		return fmt.Errorf("inspect meta table: %w", err)
	}
	if metaExists {
		var oldMetric string
		err := s.pool.QueryRow(ctx, `SELECT value FROM `+metaTable+` WHERE key = 'metric'`).Scan(&oldMetric)
		if err == nil && oldMetric != "" && oldMetric != metric.String() {
			return fmt.Errorf("table %s already uses metric=%s, refusing to switch to %s; use --recreate to rebuild",
				documentsTable, oldMetric, metric)
		}
		if err != nil && !errors.Is(err, pgx.ErrNoRows) {
			return fmt.Errorf("read existing metric: %w", err)
		}
	}

	ddl := fmt.Sprintf(`
		CREATE TABLE IF NOT EXISTS %s (
			id          text PRIMARY KEY,
			doc_id      text NOT NULL,
			chunk_index integer NOT NULL DEFAULT 0,
			title       text NOT NULL,
			content     text NOT NULL,
			metadata    jsonb NOT NULL DEFAULT '{}'::jsonb,
			embedding   vector(%d) NOT NULL,
			created_at  timestamptz NOT NULL DEFAULT now(),
			updated_at  timestamptz NOT NULL DEFAULT now()
		)`, documentsTable, opts.Dim)
	if _, err := s.pool.Exec(ctx, ddl); err != nil {
		return fmt.Errorf("create documents table: %w", err)
	}
	// v0.3 migration: add doc_id/chunk_index to a v0.2 table and backfill one
	// chunk per legacy document. Re-running is safe.
	if _, err := s.pool.Exec(ctx, `
		ALTER TABLE `+documentsTable+` ADD COLUMN IF NOT EXISTS doc_id text;
		ALTER TABLE `+documentsTable+` ADD COLUMN IF NOT EXISTS chunk_index integer;
		UPDATE `+documentsTable+` SET doc_id = id WHERE doc_id IS NULL;
		UPDATE `+documentsTable+` SET chunk_index = 0 WHERE chunk_index IS NULL;
		ALTER TABLE `+documentsTable+` ALTER COLUMN doc_id SET NOT NULL;
		ALTER TABLE `+documentsTable+` ALTER COLUMN chunk_index SET NOT NULL;
		ALTER TABLE `+documentsTable+` ALTER COLUMN chunk_index SET DEFAULT 0`); err != nil {
		return fmt.Errorf("migrate doc_id/chunk_index: %w", err)
	}
	if _, err := s.pool.Exec(ctx, `
		CREATE UNIQUE INDEX IF NOT EXISTS `+docChunkIndex+` ON `+documentsTable+` (doc_id, chunk_index)`); err != nil {
		return fmt.Errorf("create doc/chunk index: %w", err)
	}
	if _, err := s.pool.Exec(ctx, `
		CREATE TABLE IF NOT EXISTS `+metaTable+` (
			key        text PRIMARY KEY,
			value      text NOT NULL,
			updated_at timestamptz NOT NULL DEFAULT now()
		)`); err != nil {
		return fmt.Errorf("create meta table: %w", err)
	}
	if _, err := s.pool.Exec(ctx, `
		CREATE INDEX IF NOT EXISTS `+metadataIndex+` ON `+documentsTable+` USING gin (metadata jsonb_path_ops)`); err != nil {
		return fmt.Errorf("create metadata index: %w", err)
	}
	// v0.3 lexical retrieval uses title trigrams; a content trigram index on
	// 30k long chunks is large and was never selected by the planner.
	if _, err := s.pool.Exec(ctx, `DROP INDEX IF EXISTS `+contentTrgmIdx); err != nil {
		return fmt.Errorf("drop legacy content trigram index: %w", err)
	}
	if _, err := s.pool.Exec(ctx, `
		CREATE INDEX IF NOT EXISTS `+titleTrgmIdx+` ON `+documentsTable+` USING gin (title gin_trgm_ops)`); err != nil {
		return fmt.Errorf("create title trigram index: %w", err)
	}
	for key, value := range map[string]string{
		"dim":        strconv.Itoa(opts.Dim),
		"metric":     metric.String(),
		"normalized": "true",
	} {
		if _, err := s.pool.Exec(ctx, `
			INSERT INTO `+metaTable+` (key, value) VALUES ($1, $2)
			ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()`, key, value); err != nil {
			return fmt.Errorf("write meta %s: %w", key, err)
		}
	}
	return nil
}

func parseVectorType(s string) (int, error) {
	s = strings.TrimSpace(s)
	if !strings.HasPrefix(s, "vector(") || !strings.HasSuffix(s, ")") {
		return 0, fmt.Errorf("unexpected embedding column type %q", s)
	}
	return strconv.Atoi(strings.TrimSuffix(strings.TrimPrefix(s, "vector("), ")"))
}

// Meta reads the stored embedding configuration.
func (s *Store) Meta(ctx context.Context) (Meta, error) {
	rows, err := s.pool.Query(ctx, `SELECT key, value FROM `+metaTable)
	if err != nil {
		return Meta{}, fmt.Errorf("read meta: %w (run `agent kb init` first)", err)
	}
	defer rows.Close()
	values := map[string]string{}
	for rows.Next() {
		var k, v string
		if err := rows.Scan(&k, &v); err != nil {
			return Meta{}, err
		}
		values[k] = v
	}
	if err := rows.Err(); err != nil {
		return Meta{}, err
	}
	dim, err := strconv.Atoi(values["dim"])
	if err != nil || dim <= 0 {
		return Meta{}, fmt.Errorf("knowledge base is not initialised (missing dim); run `agent kb init`")
	}
	metric, err := ParseMetric(values["metric"])
	if err != nil {
		return Meta{}, err
	}
	return Meta{
		Dim:        dim,
		Metric:     metric,
		Provider:   values["embed_provider"],
		Model:      values["embed_model"],
		Normalized: values["normalized"] != "false",
	}, nil
}

// EnsureEmbedding records and validates the embedding model. Different models
// (or dimensions) must never share a table.
func (s *Store) EnsureEmbedding(ctx context.Context, provider, model string, dim int) error {
	meta, err := s.Meta(ctx)
	if err != nil {
		return err
	}
	if meta.Dim != dim {
		return fmt.Errorf("table stores vector(%d) but embedder %s/%s produces %d dimensions; recreate with --dim %d or choose a matching model",
			meta.Dim, provider, model, dim, meta.Dim)
	}
	if (meta.Provider != "" && meta.Provider != provider) || (meta.Model != "" && meta.Model != model) {
		return fmt.Errorf("table was built with %s/%s, refusing to mix embeddings from %s/%s; run `agent kb init --recreate`",
			meta.Provider, meta.Model, provider, model)
	}
	for key, value := range map[string]string{"embed_provider": provider, "embed_model": model} {
		if _, err := s.pool.Exec(ctx, `
			INSERT INTO `+metaTable+` (key, value) VALUES ($1, $2)
			ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()`, key, value); err != nil {
			return fmt.Errorf("write meta %s: %w", key, err)
		}
	}
	return nil
}

// Upsert normalises and batch-upserts documents. Each batch is sent as one
// pipelined pgx.Batch inside a single transaction, so a failure leaves the
// previous state intact.
func (s *Store) Upsert(ctx context.Context, docs []Document, batchSize int) (int, error) {
	if len(docs) == 0 {
		return 0, nil
	}
	if batchSize <= 0 {
		batchSize = 256
	}
	meta, err := s.Meta(ctx)
	if err != nil {
		return 0, err
	}
	// Validate everything before opening the transaction; partial writes are
	// worse than a clean failure.
	prepared := make([]Document, len(docs))
	for i, d := range docs {
		if strings.TrimSpace(d.ID) == "" {
			return 0, fmt.Errorf("document %d has an empty id", i)
		}
		if strings.TrimSpace(d.DocID) == "" {
			d.DocID = d.ID
		}
		if d.ChunkIndex < 0 {
			return 0, fmt.Errorf("document %s has a negative chunk index", d.ID)
		}
		if len(d.Embedding) != meta.Dim {
			return 0, fmt.Errorf("document %s has %d dimensions, table expects %d", d.ID, len(d.Embedding), meta.Dim)
		}
		vec := Normalize(d.Embedding)
		if err := CheckUnit(vec, 1e-4); err != nil {
			return 0, fmt.Errorf("document %s: %w", d.ID, err)
		}
		d.Embedding = vec
		prepared[i] = d
	}

	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return 0, err
	}
	defer tx.Rollback(ctx)

	const sql = `
		INSERT INTO ` + documentsTable + ` (id, doc_id, chunk_index, title, content, metadata, embedding)
		VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7)
		ON CONFLICT (id) DO UPDATE SET
			doc_id = EXCLUDED.doc_id,
			chunk_index = EXCLUDED.chunk_index,
			title = EXCLUDED.title,
			content = EXCLUDED.content,
			metadata = EXCLUDED.metadata,
			embedding = EXCLUDED.embedding,
			updated_at = now()`

	written := 0
	for start := 0; start < len(prepared); start += batchSize {
		end := start + batchSize
		if end > len(prepared) {
			end = len(prepared)
		}
		batch := &pgx.Batch{}
		for _, d := range prepared[start:end] {
			metadata, err := json.Marshal(d.Metadata)
			if err != nil {
				return written, fmt.Errorf("marshal metadata for %s: %w", d.ID, err)
			}
			if len(metadata) == 0 || string(metadata) == "null" {
				metadata = []byte("{}")
			}
			batch.Queue(sql, d.ID, d.DocID, d.ChunkIndex, d.Title, d.Content, string(metadata), pgvector.NewVector(d.Embedding))
		}
		results := tx.SendBatch(ctx, batch)
		for i := range prepared[start:end] {
			if _, err := results.Exec(); err != nil {
				results.Close()
				return written, fmt.Errorf("upsert batch starting at %d: %w", start+i, err)
			}
			written++
		}
		if err := results.Close(); err != nil {
			return written, err
		}
	}
	if err := tx.Commit(ctx); err != nil {
		return written, err
	}
	return written, nil
}

// DeleteDocs removes all chunks for the given source documents. It is used by
// `kb ingest --replace` when the chunking strategy changes.
func (s *Store) DeleteDocs(ctx context.Context, docIDs []string) (int64, error) {
	if len(docIDs) == 0 {
		return 0, nil
	}
	tag, err := s.pool.Exec(ctx, `DELETE FROM `+documentsTable+` WHERE doc_id = ANY($1)`, docIDs)
	if err != nil {
		return 0, err
	}
	return tag.RowsAffected(), nil
}

// Count returns the number of chunks (rows).
func (s *Store) Count(ctx context.Context) (int64, error) {
	var n int64
	if err := s.pool.QueryRow(ctx, `SELECT count(*) FROM `+documentsTable).Scan(&n); err != nil {
		return 0, err
	}
	return n, nil
}

// Search runs an approximate (or exact, depending on the indexes present)
// nearest-neighbour query.
func (s *Store) Search(ctx context.Context, vector []float32, opts SearchOptions) ([]Hit, error) {
	opts = opts.withDefaults()
	meta, err := s.Meta(ctx)
	if err != nil {
		return nil, err
	}
	if len(vector) != meta.Dim {
		return nil, fmt.Errorf("query vector has %d dimensions, table expects %d", len(vector), meta.Dim)
	}
	return s.search(ctx, vector, opts, meta, false)
}

// ExactSearch forces a sequential scan, which is the ground truth for the
// recall evaluation.
func (s *Store) ExactSearch(ctx context.Context, vector []float32, opts SearchOptions) ([]Hit, error) {
	opts = opts.withDefaults()
	meta, err := s.Meta(ctx)
	if err != nil {
		return nil, err
	}
	if len(vector) != meta.Dim {
		return nil, fmt.Errorf("query vector has %d dimensions, table expects %d", len(vector), meta.Dim)
	}
	return s.search(ctx, vector, opts, meta, true)
}

func (s *Store) search(ctx context.Context, vector []float32, opts SearchOptions, meta Meta, exact bool) ([]Hit, error) {
	filter, err := filterJSON(opts.Filter)
	if err != nil {
		return nil, err
	}
	tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{AccessMode: pgx.ReadOnly})
	if err != nil {
		return nil, err
	}
	defer tx.Rollback(ctx)

	if exact {
		for _, stmt := range []string{
			`SET LOCAL enable_indexscan = off`,
			`SET LOCAL enable_bitmapscan = off`,
			`SET LOCAL enable_indexonlyscan = off`,
			`SET LOCAL enable_seqscan = on`,
		} {
			if _, err := tx.Exec(ctx, stmt); err != nil {
				return nil, err
			}
		}
	} else {
		if opts.EfSearch > 0 {
			if _, err := tx.Exec(ctx, `SELECT set_config('hnsw.ef_search', $1, true)`, strconv.Itoa(opts.EfSearch)); err != nil {
				return nil, err
			}
		}
		if opts.Probes > 0 {
			if _, err := tx.Exec(ctx, `SELECT set_config('ivfflat.probes', $1, true)`, strconv.Itoa(opts.Probes)); err != nil {
				return nil, err
			}
		}
		if opts.IterativeScan != "" && opts.IterativeScan != "off" {
			for _, key := range []string{"hnsw.iterative_scan", "ivfflat.iterative_scan"} {
				if _, err := tx.Exec(ctx, `SELECT set_config($1, $2, true)`, key, opts.IterativeScan); err != nil {
					return nil, err
				}
			}
		}
	}

	op := meta.Metric.Operator()
	limit := opts.TopK
	if opts.DistinctDoc {
		limit = opts.TopK * 8
		if limit < opts.TopK {
			limit = opts.TopK
		}
		if limit > 500 {
			limit = 500
		}
	}
	query := fmt.Sprintf(`
		SELECT id, doc_id, chunk_index, title, content, metadata, embedding %s $1 AS distance
		FROM %s`, op, documentsTable)
	var args []any
	if len(filter) > 0 {
		query += ` WHERE metadata @> $2::jsonb`
		query += fmt.Sprintf(` ORDER BY embedding %s $1 LIMIT $3`, op)
		args = []any{pgvector.NewVector(vector), string(filter), limit}
	} else {
		query += fmt.Sprintf(` ORDER BY embedding %s $1 LIMIT $2`, op)
		args = []any{pgvector.NewVector(vector), limit}
	}
	rows, err := tx.Query(ctx, query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	hits := make([]Hit, 0, limit)
	for rows.Next() {
		var (
			h        Hit
			metadata []byte
			distance float64
		)
		if err := rows.Scan(&h.ID, &h.DocID, &h.ChunkIndex, &h.Title, &h.Content, &metadata, &distance); err != nil {
			return nil, err
		}
		if len(metadata) > 0 {
			if err := json.Unmarshal(metadata, &h.Metadata); err != nil {
				return nil, fmt.Errorf("decode metadata for %s: %w", h.ID, err)
			}
		}
		if h.DocID == "" {
			h.DocID = h.ID
		}
		h.Distance = distance
		if meta.Metric == MetricL2 {
			h.Score = 1 / (1 + distance)
		} else {
			h.Score = 1 - distance
		}
		hits = append(hits, h)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if err := tx.Commit(ctx); err != nil {
		return nil, err
	}
	if opts.DistinctDoc {
		hits = distinctDocs(hits, opts.TopK)
	}
	if opts.Expand > 0 {
		if err := s.expandHits(ctx, hits, opts.Expand); err != nil {
			return nil, err
		}
	}
	return hits, nil
}

func distinctDocs(hits []Hit, limit int) []Hit {
	seen := make(map[string]bool, len(hits))
	out := make([]Hit, 0, limit)
	for _, h := range hits {
		if seen[h.DocID] {
			continue
		}
		seen[h.DocID] = true
		out = append(out, h)
		if len(out) >= limit {
			break
		}
	}
	return out
}

func (s *Store) expandHits(ctx context.Context, hits []Hit, radius int) error {
	for i := range hits {
		chunks, err := s.NeighborChunks(ctx, hits[i].DocID, hits[i].ChunkIndex, radius)
		if err != nil {
			return err
		}
		hits[i].Chunks = chunks
	}
	return nil
}

// NeighborChunks returns chunks of the same document around chunkIndex.
func (s *Store) NeighborChunks(ctx context.Context, docID string, chunkIndex, radius int) ([]Hit, error) {
	if radius <= 0 {
		return nil, nil
	}
	rows, err := s.pool.Query(ctx, `
		SELECT id, doc_id, chunk_index, title, content, metadata
		FROM `+documentsTable+`
		WHERE doc_id = $1 AND chunk_index BETWEEN $2 AND $3
		ORDER BY chunk_index`, docID, chunkIndex-radius, chunkIndex+radius)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Hit
	for rows.Next() {
		var (
			h        Hit
			metadata []byte
		)
		if err := rows.Scan(&h.ID, &h.DocID, &h.ChunkIndex, &h.Title, &h.Content, &metadata); err != nil {
			return nil, err
		}
		if len(metadata) > 0 {
			_ = json.Unmarshal(metadata, &h.Metadata)
		}
		out = append(out, h)
	}
	return out, rows.Err()
}

func filterJSON(filter map[string]string) ([]byte, error) {
	if len(filter) == 0 {
		return nil, nil
	}
	obj := make(map[string]any, len(filter))
	for k, v := range filter {
		key := strings.TrimSpace(k)
		if key == "" {
			return nil, fmt.Errorf("metadata filter has an empty key")
		}
		// JSONB containment is type-sensitive: year=2024 must be a number,
		// not the string "2024". Parse the obvious scalar types.
		if i, err := strconv.ParseInt(v, 10, 64); err == nil {
			obj[key] = i
		} else if b, err := strconv.ParseBool(v); err == nil {
			obj[key] = b
		} else {
			obj[key] = v
		}
	}
	return json.Marshal(obj)
}

// BuildIndex drops the existing vector index and builds the requested one.
// IVFFlat must be built after the data is loaded, because its lists are
// trained on the current rows.
func (s *Store) BuildIndex(ctx context.Context, spec IndexSpec) error {
	if err := spec.Validate(); err != nil {
		return err
	}
	switch spec.Type {
	case IndexNone, IndexExact:
		return s.DropVectorIndex(ctx)
	case IndexIVFFlat:
		n, err := s.Count(ctx)
		if err != nil {
			return err
		}
		if n == 0 {
			return fmt.Errorf("cannot build an IVFFlat index on an empty table")
		}
	}
	meta, err := s.Meta(ctx)
	if err != nil {
		return err
	}
	if err := s.DropVectorIndex(ctx); err != nil {
		return err
	}
	var ddl string
	switch spec.Type {
	case IndexHNSW:
		ddl = fmt.Sprintf(`
			CREATE INDEX %s ON %s USING hnsw (embedding %s)
			WITH (m = %d, ef_construction = %d)`,
			vectorIndex, documentsTable, meta.Metric.Opclass(), spec.M, spec.EfConstruction)
	case IndexIVFFlat:
		ddl = fmt.Sprintf(`
			CREATE INDEX %s ON %s USING ivfflat (embedding %s)
			WITH (lists = %d)`,
			vectorIndex, documentsTable, meta.Metric.Opclass(), spec.Lists)
	default:
		return fmt.Errorf("cannot build index of type %q", spec.Type)
	}
	if _, err := s.pool.Exec(ctx, ddl); err != nil {
		return fmt.Errorf("build index: %w", err)
	}
	if _, err := s.pool.Exec(ctx, `ANALYZE `+documentsTable); err != nil {
		return fmt.Errorf("analyze: %w", err)
	}
	return nil
}

// DropVectorIndex removes the ANN index, leaving the table intact.
func (s *Store) DropVectorIndex(ctx context.Context) error {
	if _, err := s.pool.Exec(ctx, `DROP INDEX IF EXISTS `+vectorIndex); err != nil {
		return fmt.Errorf("drop vector index: %w", err)
	}
	return nil
}

// IndexInfo returns the CREATE INDEX statement and on-disk size.
func (s *Store) IndexInfo(ctx context.Context) (string, int64, error) {
	var def string
	err := s.pool.QueryRow(ctx, `
		SELECT indexdef FROM pg_indexes
		WHERE schemaname = current_schema() AND indexname = $1`, vectorIndex).Scan(&def)
	if errors.Is(err, pgx.ErrNoRows) {
		return "", 0, nil
	}
	if err != nil {
		return "", 0, err
	}
	var size int64
	if err := s.pool.QueryRow(ctx, `SELECT pg_relation_size(to_regclass($1))`, vectorIndex).Scan(&size); err != nil {
		return def, 0, err
	}
	return def, size, nil
}

// Stat summarizes the knowledge base.
type Stat struct {
	Documents  int64 // distinct doc_id
	Chunks     int64 // rows
	Meta       Meta
	IndexDef   string
	IndexBytes int64
	TableBytes int64
}

// Stats reads document/chunk counts, embedding config, index definition and sizes.
func (s *Store) Stats(ctx context.Context) (Stat, error) {
	meta, err := s.Meta(ctx)
	if err != nil {
		return Stat{}, err
	}
	st := Stat{Meta: meta}
	if err := s.pool.QueryRow(ctx, `SELECT count(*), count(DISTINCT doc_id) FROM `+documentsTable).Scan(&st.Chunks, &st.Documents); err != nil {
		return Stat{}, err
	}
	_ = s.pool.QueryRow(ctx, `SELECT pg_total_relation_size(to_regclass($1))`, documentsTable).Scan(&st.TableBytes)
	st.IndexDef, st.IndexBytes, err = s.IndexInfo(ctx)
	if err != nil {
		return Stat{}, err
	}
	return st, nil
}

// Exec is a narrow escape hatch used by tests and maintenance commands.
func (s *Store) Exec(ctx context.Context, sql string, args ...any) error {
	_, err := s.pool.Exec(ctx, sql, args...)
	return err
}
