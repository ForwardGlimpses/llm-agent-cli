# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).
Before `v1.0.0`, a `MINOR` release may contain breaking changes; they are
marked **Breaking** below.

## [Unreleased]

### Planned

- Config file and model profiles
- Context budget and history compaction
- Parallel tool calls and tool approval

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
