#!/usr/bin/env bash
# AURA Content Studio v17 — 1-Click macOS & Linux Installer
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================"
echo "  AURA Content Studio v17 — Local AI Studio Installer"
echo "============================================================"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: python3 (3.10+) is required." >&2
  exit 1
fi

echo "[1/4] Detected $("$PYTHON_BIN" --version)"

if [ ! -d ".venv" ]; then
  echo "[2/4] Creating local virtual environment (.venv)..."
  "$PYTHON_BIN" -m venv .venv
else
  echo "[2/4] Using existing .venv"
fi

echo "[3/4] Installing dependencies (FFmpeg static binary, ONNX Runtime, faster-whisper, Pillow, NumPy)..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

echo "[4/4] Pre-warming neural noise models (~1.4 MB) & synthesizing 16-SFX 48 kHz library..."
.venv/bin/python -c "from models import ensure_model; from neural_enhancer import ensure_gtcrn_model; from soundboard import ensure_sfx_library; [ensure_model(k) for k in ('voice','std','heavy')]; ensure_gtcrn_model(); ensure_sfx_library(); print('READY: Neural models & 16-SFX library initialized!')"

echo ""
echo "Installation complete! Starting AURA Content Studio at http://127.0.0.1:${AURA_PORT:-8765}"
exec ./run.sh
