<#
.SYNOPSIS
    Starts the built EvoSearch AI Interactive Web UI locally on Windows (offline-ready).
.DESCRIPTION
    Serves both the FastAPI backend (/api/*) and the pre-built frontend (frontend/dist)
    on http://127.0.0.1:<Port> without downloading packages or modifying PowerShell policy.
.EXAMPLE
    .\scripts\start_ui.ps1
    .\scripts\start_ui.ps1 -Port 8000
#>
param(
    [int]$Port = 8000,
    [string]$BindHost = "127.0.0.1"
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$DistIndex = Join-Path $RepoRoot "frontend\dist\index.html"

if (-not (Test-Path $PythonExe)) {
    Write-Host "Hata: Sanal ortam bulunamadi: $PythonExe" -ForegroundColor Red
    Write-Host "Ilk kurulum:" -ForegroundColor Yellow
    Write-Host "  python -m venv .venv"
    Write-Host "  .\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt"
    exit 1
}

if (-not (Test-Path $DistIndex)) {
    Write-Host "Hata: Derlenmis arayuz (frontend\dist\index.html) bulunamadi." -ForegroundColor Red
    Write-Host "Arayuzu derlemek icin proje kokunden su komutlari calistirin:" -ForegroundColor Yellow
    Write-Host "  npm --prefix frontend install"
    Write-Host "  npm --prefix frontend run build"
    exit 1
}

& $PythonExe -c "import fastapi, uvicorn" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Hata: FastAPI veya Uvicorn .venv icinde kurulu degil." -ForegroundColor Red
    Write-Host "Kurulum icin:" -ForegroundColor Yellow
    Write-Host "  .\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt"
    exit 1
}

Write-Host ""
Write-Host "EvoSearch AI yerel sunucusu baslatiliyor (cevrimdisi hazir)..." -ForegroundColor Cyan
Write-Host "Tarayicida acin: http://${BindHost}:${Port}/" -ForegroundColor Green
Write-Host "Durdurmak icin Ctrl+C tuslarina basin." -ForegroundColor DarkGray
Write-Host ""

Push-Location $RepoRoot
try {
    & $PythonExe -m uvicorn src.ui.app:app --host $BindHost --port $Port
}
finally {
    Pop-Location
}
