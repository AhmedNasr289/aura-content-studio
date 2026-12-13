# AURA Content Studio v17 — 1-Click Windows Installer & Model Pre-Warmer
$ErrorActionPreference = 'Stop'

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  AURA Content Studio v17 — Local AI Studio Installer" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

Set-Location $PSScriptRoot

# 1. Verify Python 3.10+
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Error "Python 3.10+ is required. Install Python from https://www.python.org/downloads/ and re-run install.ps1."
}
$verOut = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
Write-Host "[1/4] Detected Python $verOut" -ForegroundColor Green

# 2. Create isolated virtual environment
$venvDir = Join-Path $PSScriptRoot '.venv'
if (-not (Test-Path $venvDir)) {
    Write-Host "[2/4] Creating local virtual environment (.venv)..." -ForegroundColor Yellow
    & python -m venv $venvDir
} else {
    Write-Host "[2/4] Using existing .venv" -ForegroundColor Green
}

$venvPy = Join-Path $venvDir 'Scripts\python.exe'
Write-Host "[3/4] Installing dependencies (FFmpeg static binary, ONNX Runtime, faster-whisper, Pillow, NumPy)..." -ForegroundColor Yellow
& $venvPy -m pip install --upgrade pip
& $venvPy -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')

# 3. Pre-warm lightweight open neural models (~1.4 MB) & 16-SFX studio library
Write-Host "[4/4] Pre-warming neural noise models (~1.4 MB) & synthesizing 16-SFX 48 kHz library..." -ForegroundColor Yellow
& $venvPy -c "from models import ensure_model; from neural_enhancer import ensure_gtcrn_model; from soundboard import ensure_sfx_library; [ensure_model(k) for k in ('voice','std','heavy')]; ensure_gtcrn_model(); ensure_sfx_library(); print('READY: Neural models & 16-SFX library initialized!')"

Write-Host ""
Write-Host "Installation complete! Launching AURA Content Studio at http://127.0.0.1:8765 ..." -ForegroundColor Green
Write-Host "Tip: Double-click run.bat or launch_studio.ps1 anytime to open AURA again." -ForegroundColor Cyan
& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'launch_studio.ps1')
