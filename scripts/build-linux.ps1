# Build Linux/amd64 binaries for Dockerfile.local.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
New-Item -ItemType Directory -Force dist\linux-amd64 | Out-Null
$env:CGO_ENABLED = "0"
$env:GOOS = "linux"
$env:GOARCH = "amd64"
go build -trimpath -ldflags "-s -w -X agentcli/internal/version.Version=0.4.1" -o dist\linux-amd64\agentsrv .\cmd\agentsrv
go build -trimpath -ldflags "-s -w -X agentcli/internal/version.Version=0.4.1" -o dist\linux-amd64\mockllm .\cmd\mockllm
Write-Host "built dist/linux-amd64/{agentsrv,mockllm}"
