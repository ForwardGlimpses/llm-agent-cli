# 3-minute v0.4 demo / recording script.
# Prerequisites: Go 1.25+, curl.exe, Windows PowerShell.
# Start the two processes in separate terminals for a clean recording:
#   go run ./cmd/mockllm -addr 127.0.0.1:18080 -delay 10ms
#   go run ./cmd/agentsrv -addr 127.0.0.1:8080 -base-url http://127.0.0.1:18080/v1 -max-concurrency 8
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "`n[1/5] health" -ForegroundColor Cyan
curl.exe -sS http://127.0.0.1:8080/healthz
Write-Host "`n[2/5] question -> real SSE stream (Ctrl-C to stop if needed)" -ForegroundColor Cyan
[IO.File]::WriteAllText((Join-Path (Get-Location) '.demo-request.json'), '{"message":"你好，用一句话介绍你自己"}', [Text.UTF8Encoding]::new($false))
curl.exe -N -sS -X POST http://127.0.0.1:8080/v1/chat -H "Content-Type: application/json" --data-binary "@.demo-request.json"
Remove-Item .demo-request.json -Force

Write-Host "`n[3/5] metrics after one request" -ForegroundColor Cyan
curl.exe -sS http://127.0.0.1:8080/metrics | Select-String 'agentsrv_requests_(total|active|rejected|failed|completed)'

Write-Host "`n[4/5] burst: 2000 requests / 50 concurrency against limit=8: expect 8 accepted + 429s" -ForegroundColor Cyan
go run ./cmd/loadgen -url http://127.0.0.1:8080/v1/chat -n 2000 -c 50

Write-Host "`n[5/5] c=8 closed loop: expect ~62.6 QPS, then restart unlimited for baseline" -ForegroundColor Yellow
Write-Host "  go run ./cmd/loadgen -url http://127.0.0.1:8080/v1/chat -n 2000 -c 8"
Write-Host "  go run ./cmd/agentsrv -addr 127.0.0.1:8080 -base-url http://127.0.0.1:18080/v1 -max-concurrency 0"
Write-Host "  go run ./cmd/loadgen -url http://127.0.0.1:8080/v1/chat -n 2000 -c 50"
Write-Host "`nExpected: burst -> 8 accepted + 99.6% 429; c=8 -> 62.6 QPS; unlimited -> ~383 QPS, p95 ~134ms." -ForegroundColor Green
