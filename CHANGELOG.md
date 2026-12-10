# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).
Before `v1.0.0`, a `MINOR` release may contain breaking changes; they are
marked **Breaking** below.

## [0.4.1] - 2026-12-10

### Fixed

- `-turn-timeout` (default 2m) wraps `agent.Run` with `context.WithTimeout`;
  a hung upstream returns `turn timeout exceeded` while other concurrent
  requests continue.
- HTTP-side tool whitelist: only `get_current_time` and `calculator`; `read_file`
  is no longer exposed to remote requests.
- Added `agentsrv_requests_accepted_total` and `agentsrv_tool_calls_total`.
- Reworked the 429 table into two explicit cases: burst rejection at `c=50`
  (8 accepted, 1992 rejected, 99.6%) and `c=8` closed loop (**62.6 QPS**,
  P50 127ms, P95 130ms); removed the old single-number row.

## [0.4.0] - 2026-12-10

### Added

- `cmd/agentsrv`: HTTP/SSE `/v1/chat`, `/healthz`, `/metrics`, and
  `/debug/pprof`; the final stream is driven by `agent.New` + `Hooks.OnText`.
- Four request counters, a semaphore concurrency limit with HTTP 429, and
  optional pgxpool with `-db-max-conns` / `-db-min-conns`.
- `cmd/loadgen`: fixed-count, fixed-concurrency QPS and P50/P95/P99 tool.
- `cmd/mockllm -delay`: deterministic 10ms chunks for repeatable load tests.
- 30-second CPU profile and flame graph under load; the measured bottleneck is
  outbound mock-model SSE I/O (`runtime.cgocall` 45.2%).
- `Dockerfile`, `docker-compose.yml`, and `docker-compose.local.yml`; Compose
  `/healthz` verified at `v0.4.0`.
- `docs/benchmarks/v0.4-loadtest.md` with the rate-limit and pool comparisons.

### Notes

- `pgxpool 10` and `50` show no material difference for this workload; the DB
  check is not the bottleneck.
- MCP, concurrent ingestion, tracing, and memory compaction stay out of v0.4.

## [0.3.4] - 2026-12-09

### Added

- `datasets/kb-v03/queries-paraphrase.jsonl`: 15 code-free, symptom-only
  queries with gold document IDs. On the hash database `Hit@5` drops to
  **0/15**; on the bge-small-zh database it is **2/15**, so the semantic gap is
  visible instead of hidden behind unique error codes.
- `kb ask` CLI tests for flag parsing, refusal output, and `--json` fields.

### Notes

- The LLM generation path is still unverified: the supplied OpenAI key has no
  credits and no DeepSeek key is available. The generation table remains
  extractive-only and must not be presented as LLM answer quality.

## [0.3.3] - 2026-12-08

### Added

- `scripts/embed_server_onnx.py`: OpenAI-compatible `/v1/embeddings` for the
  official `BAAI/bge-m3` ONNX export, using onnxruntime + tokenizers (no
  PyTorch, no API key).
- Downloaded the ModelScope bge-m3 ONNX model + tokenizer (2.13 GB) and
  validated CLS pooling / 1024-dim output.
- Measured ONNX CPU throughput: 0.65–0.81 chunk/s; a full 30,000-chunk ingest
  would take about 10.4 hours, so the full bge-m3 benchmark is intentionally
  left pending rather than run overnight.

## [0.3.2] - 2026-12-08

### Added

- Offline local embedding benchmark: `BAAI/bge-small-zh-v1.5` via FastEmbed
  (512 dims), ingested into a separate `agentkb_fastembed` database and
  evaluated on the same 30,000 chunks / 300 queries / `hybrid_rerank` setup.
- `scripts/embed_server.py`: a minimal OpenAI-compatible `/v1/embeddings`
  server backed by FastEmbed, so the CLI can use a real neural embedding model
  with no API key.

### Notes

- `bge-small-zh-v1.5` scored lower than the hash baseline on this synthetic,
  error-code-heavy corpus (`Hit@5 0.8667` vs `0.9967`); the limitation is
  documented rather than hidden.
- `bge-m3` and `text-embedding-3-small` rows remain empty: no GPU, the Ollama
  installer download stalled at ~6 KB/s, and the supplied OpenAI key returned
  `no credits remaining`.

## [0.3.1] - 2026-12-07

### Added

- `agent kb ask`: user-facing RAG entry point that prints the answer, `[n]`
  citations, and the `doc_id` each citation points to (`--json` supported).
- Hand-written generation gold set: 20 colloquial paraphrases + 5 hard
  negatives, evaluated side by side with the automatic 40-question set.
- Exact identifier boost for error codes and ticket IDs in hybrid retrieval,
  plus a title-only `ILIKE` lookup so paraphrased questions still find the
  gold document without a content scan.

### Changed

- `kb ingest --replace` now defaults to true: re-running with a different
  chunk size deletes old chunks by `doc_id` instead of leaving orphans.
- `IsRefusal` now requires a sentence-start marker or a short refusal, so
  phrases like “没有足够的权限” are not misclassified.
- Retrieval timing is split into `fill_ms` and `rerank_ms`; benchmark tables
  report them separately.
- Retrieval tests cover RRF scoring, identifier tokens, doc dedupe, chunk
  rebuildability, empty/no-punctuation documents, and hard-negative refusal.

## [0.3.0] - 2026-12-07

### Added

- Chunked ingestion (`doc_id`, `chunk_index`, `UNIQUE(doc_id, chunk_index)`),
  `--chunk 512 --overlap 64` default, `--chunk 0` legacy mode, and neighbor
  expansion for RAG context.
- Hybrid retrieval: pgvector HNSW candidates plus pg_trgm title candidates,
  fused with Reciprocal Rank Fusion (k=60), then a lightweight reranker.
- `internal/rag`: numbered context, `[n]` citation validation, repair retries,
  extractive fallback, low-score refusal, citation coverage, and gold-set
  generation evaluation.
- `kb eval --answer` with 40 gold questions (30 answerable, 10 unanswerable);
  metrics for citation validity, coverage, gold-document hit rate, and negative
  refusal.
- Long-form v0.3 corpus profile (`kb gen --profile long`), 200-line sample,
  and four benchmark documents under `docs/benchmarks/v0.3-*.md`.
- `knowledge_search` now uses hybrid retrieval with neighbor expansion.

### Breaking

- `kb_documents` gains `doc_id` and `chunk_index`; run `kb init` to migrate a
  v0.2 table (backfills one chunk per legacy document).
- `kb ingest` now chunks by default (`--chunk 512`); `--chunk 0` restores the
  v0.2 whole-document behavior.
- `kb search` result structure adds `doc_id`/`chunk_index`/`chunks` and defaults
  to `hybrid_rerank`; `--mode vector` restores vector-only ranking.

### Changed

- Version bumped to `0.3.0`.

## [0.2.0] - 2026-11-09

### Added

- pgvector-backed knowledge base (`internal/kb`): `kb_documents` schema, JSONB
  metadata with a GIN index, L2 normalisation, batch `INSERT ... ON CONFLICT`
  upsert, and a `kb_meta` record that refuses to mix embedding models or
  dimensions in one table.
- `agent kb` commands: `gen`, `init`, `ingest`, `search`, `eval`, `sweep`,
  `index`, `stats`.
- Embedding providers behind one interface: offline `local-hash-v2`,
  OpenAI-compatible `text-embedding-3-small`, and local `bge-m3` via Ollama;
  batching, retries and dimension validation included.
- cosine/L2 search with HNSW (`m`, `ef_construction`, `ef_search`) and IVFFlat
  (`lists`, `probes`) index management, metadata filters, and pgvector 0.8
  iterative scans.
- Reproducible retrieval benchmark: 10,000 synthetic support documents, 300
  labelled queries, exact-kNN ground truth, `recall@5` / `MRR@10` / `Hit@5`,
  latency percentiles, CSV and Markdown sweep output.
- `knowledge_search` agent tool, enabled automatically when `--kb-dsn` or
  `KB_DSN` is set.
- `scripts/kb-demo.ps1` and benchmark documentation under `docs/benchmarks/`.

### Changed

- Go requirement raised to 1.25 to match `pgx/v5` and `pgvector-go`.
- Version bumped to `0.2.0`.

## [0.1.0] - 2026-11-08

Initial public baseline.

### Added

- OpenAI-compatible chat completions over the official `openai-go` SDK,
  with DeepSeek defaults.
- SSE streaming with incremental text output and a CLI renderer that keeps
  answers on stdout and diagnostics on stderr.
- Tool-calling loop: `tool_calls` fragments are assembled by `index`, tools are
  executed locally, and results are fed back as `tool` messages.
- Built-in tools: `get_current_time`, `calculator` (safe recursive-descent
  parser), and `read_file` restricted to a working-directory root.
- Structured output: JSON Schema validation, extraction from Markdown fences,
  and repair rounds that feed `$.path` validation errors back to the model.
- Retry policy with exponential backoff and jitter, `Retry-After` support, and
  a hard rule against retrying after visible output or local timeouts.
- Layered timeouts and cancellation: turn, request, tool, and Ctrl+C handling.
- Token accounting and cost estimation, including cached input tokens and
  DeepSeek's `prompt_cache_hit_tokens`.
- CLI modes: one-shot question, interactive REPL, piped stdin, and flags before
  or after the question.
- Local `mockllm` OpenAI-compatible SSE server for offline demos and tests.
- Architecture diagrams and release/development documentation.

### Notes

- Default prices are estimates in USD per 1M tokens and may be stale; override
  them with `--price-in`, `--price-cached`, and `--price-out`.
