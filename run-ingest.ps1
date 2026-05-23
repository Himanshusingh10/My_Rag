# Use Python 3.10 for Chroma (3.14 not supported). Run from project folder.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Prefer Python 3.10
$py310 = Get-Command py -ErrorAction SilentlyContinue
if (-not $py310) { Write-Host "Install Python 3.10 and ensure 'py' is on PATH"; exit 1 }

# Create venv with 3.10 if missing
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating venv with Python 3.10..."
    & py -3.10 -m venv .venv
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Failed. Try: py -3.10 -m venv .venv"
        exit 1
    }
}

# Activate and run
.\.venv\Scripts\Activate.ps1
pip install -q -r requirements.txt
python data-injestion.py
