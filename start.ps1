$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

if (-not (Test-Path "frontend\dist\index.html")) {
    Write-Host "Building frontend production bundle..." -ForegroundColor Cyan
    Push-Location frontend
    npm run build
    Pop-Location
}

Write-Host "Starting ChessGuard AI on http://127.0.0.1:8000 ..." -ForegroundColor Green
Start-Job -ScriptBlock {
    Start-Sleep -Seconds 2
    Start-Process "http://127.0.0.1:8000"
} | Out-Null

& ".\.venv\Scripts\uvicorn.exe" src.api.main:app --host 127.0.0.1 --port 8000
