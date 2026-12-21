$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot
Write-Host "[1/4] Checking Python 3.12..." -ForegroundColor Cyan
py -3.12 --version
if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Host "[2/4] Creating project virtual environment..." -ForegroundColor Cyan
    py -3.12 -m venv .venv
}
Write-Host "[3/4] Installing DataMind dependencies (backend + frontend)..." -ForegroundColor Cyan
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements\backend.txt
& .\.venv\Scripts\python.exe -m pip install -r requirements\frontend.txt
if (-not (Test-Path ".\.env")) {
    Copy-Item ".\.env.example" ".\.env"
    Write-Host "Created .env from template. Add your own GROQ_API_KEY to enable AI." -ForegroundColor Yellow
}
if (-not (Test-Path ".\data")) { New-Item -ItemType Directory -Path ".\data" | Out-Null }
Write-Host "[4/4] Setup complete." -ForegroundColor Green
Write-Host "Start API in terminal 1: .\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --port 8000"
Write-Host "Start UI in terminal 2: .\.venv\Scripts\python.exe -m streamlit run frontend\Home.py"
