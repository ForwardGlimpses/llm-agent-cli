# v0.3 RAG demo: long corpus -> chunking -> hybrid/rerank -> citations/refusal.
# Requires Docker + Go 1.25+. Reuses the agent-kb-pg container if present.
param(
    [string]$DSN = "postgres://postgres:agentkb@127.0.0.1:55432/agentkb_v03?sslmode=disable",
    [int]$N = 10000,
    [int]$Queries = 300,
    [switch]$Recreate
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Invoke-Agent {
    param([string[]]$Arguments)
    Write-Host "`n>>> agent $($Arguments -join ' ')" -ForegroundColor Cyan
    & go run ./cmd/agent @Arguments
    if ($LASTEXITCODE -ne 0) { throw "agent command failed: $LASTEXITCODE" }
}

$container = docker ps -a --filter "name=^agent-kb-pg$" --format "{{.Names}}"
if (-not $container) {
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

Invoke-Agent @("kb", "gen", "--n", "$N", "--queries", "$Queries", "--gold", "40",
    "--profile", "long", "--seed", "42", "--out", "datasets/kb-v03")

$initArgs = @("kb", "init", "--dsn", $DSN, "--dim", "384", "--metric", "cosine")
if ($Recreate) { $initArgs += "--recreate" }
Invoke-Agent $initArgs

Invoke-Agent @("kb", "ingest", "--dsn", $DSN,
    "--file", "datasets/kb-v03/corpus.jsonl", "--embed", "hash",
    "--chunk", "512", "--overlap", "64",
    "--build-index", "hnsw", "--m", "16", "--ef-construction", "64")

Invoke-Agent @("kb", "eval", "--dsn", $DSN,
    "--queries", "datasets/kb-v03/queries.jsonl",
    "--k", "5", "--ef-search", "128", "--mode", "hybrid_rerank")

Invoke-Agent @("kb", "eval", "--dsn", $DSN, "--answer",
    "--gold", "datasets/kb-v03/gold.jsonl", "--answer-mode", "extractive",
    "--ef-search", "128", "--min-score", "0.24",
    "--answer-out", "docs/benchmarks/v0.3-generation.md")

Write-Host "`n[done] v0.3 retrieval + generation benchmark" -ForegroundColor Green
