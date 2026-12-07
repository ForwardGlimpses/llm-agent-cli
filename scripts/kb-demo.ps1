# 一键跑通 v0.2 的 pgvector 知识库：gen -> init -> ingest -> eval -> sweep。
# 需要 Docker 和 Go 1.25+。默认使用本机 55432 端口，避免和已有 PostgreSQL 冲突。
param(
    [string]$DSN = "postgres://postgres:agentkb@127.0.0.1:55432/agentkb?sslmode=disable",
    [int]$N = 10000,
    [int]$Queries = 300,
    [int]$Seed = 42,
    [switch]$Recreate
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Invoke-Agent {
    param([string[]]$Arguments)
    Write-Host "`n>>> agent $($Arguments -join ' ')" -ForegroundColor Cyan
    & go run ./cmd/agent @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "agent kb command failed with exit code $LASTEXITCODE"
    }
}

# 1) Ensure PostgreSQL + pgvector is running.
$container = docker ps -a --filter "name=^agent-kb-pg$" --format "{{.Names}}"
if (-not $container) {
    Write-Host ">>> creating container agent-kb-pg" -ForegroundColor Cyan
    docker run -d --name agent-kb-pg `
        -e POSTGRES_PASSWORD=agentkb -e POSTGRES_DB=agentkb `
        -p 55432:5432 pgvector/pgvector:pg17 | Out-Null
} else {
    docker start agent-kb-pg | Out-Null
}
for ($i = 0; $i -lt 30; $i++) {
    docker exec agent-kb-pg pg_isready -U postgres -d agentkb *> $null
    if ($LASTEXITCODE -eq 0) { break }
    Start-Sleep -Seconds 2
}
if ($LASTEXITCODE -ne 0) { throw "PostgreSQL did not become ready" }

# 2) Generate a deterministic corpus and queries.
Invoke-Agent @("kb", "gen", "--n", "$N", "--queries", "$Queries", "--seed", "$Seed", "--out", "datasets/kb-10k")

# 3) Create the schema. --recreate is destructive and opt-in.
$initArgs = @("kb", "init", "--dsn", $DSN, "--dim", "384", "--metric", "cosine")
if ($Recreate) { $initArgs += "--recreate" }
Invoke-Agent $initArgs

# 4) Embed and upsert in batches, then build HNSW.
Invoke-Agent @(
    "kb", "ingest", "--dsn", $DSN,
    "--file", "datasets/kb-10k/corpus.jsonl",
    "--embed", "hash", "--batch", "256",
    "--build-index", "hnsw", "--m", "16", "--ef-construction", "64"
)

# 5) Show the knowledge base and one query.
Invoke-Agent @("kb", "stats", "--dsn", $DSN)
Invoke-Agent @(
    "kb", "search", "--dsn", $DSN, "--top-k", "3",
    "Webhook 回调丢失（API-E5141）的解决步骤是什么？"
)

# 6) Evaluate recall@5 / MRR@10 at ef_search=32.
Invoke-Agent @(
    "kb", "eval", "--dsn", $DSN,
    "--queries", "datasets/kb-10k/queries.jsonl",
    "--k", "5", "--ef-search", "32"
)

# 7) Full parameter sweep, written as CSV + Markdown.
Invoke-Agent @(
    "kb", "sweep", "--dsn", $DSN,
    "--queries", "datasets/kb-10k/queries.jsonl",
    "--k", "5", "--exact-k", "10", "--warmup", "10",
    "--out", "docs/benchmarks/v0.2-kb-sweep.csv",
    "--markdown", "docs/benchmarks/v0.2-kb-sweep.md"
)

Write-Host "`n[done] datasets/kb-10k, docs/benchmarks/v0.2-kb-sweep.{csv,md}" -ForegroundColor Green
