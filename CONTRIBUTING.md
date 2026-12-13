# Contributing to AURA Content Studio

Thank you for helping improve **AURA Content Studio**! Everything here runs 100% locally with zero cloud APIs or external SaaS lock-in.

## Development Setup

```bash
git clone https://github.com/AhmedNasr289/aura-content-studio.git
cd aura-content-studio
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Running Locally

```bash
python app.py 8765
# Open http://127.0.0.1:8765
```

## Verification & Regression Suite

Start the server in one terminal (`python app.py 8765`) and run the unified **14-suite regression runner** in another:

```bash
python run_all_tests.py
```

For fast targeted checks during development:

```bash
python test_ui_and_webm.py
python test_v17_closed_loop_agentic.py
```

## Coding & PR Standards
- Follow **Conventional Commits** (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`).
- Keep zero external cloud dependencies; prefer bundled static FFmpeg (`imageio-ffmpeg`), NumPy, Pillow, ONNX Runtime, and `faster-whisper`.
- Preserve existing HTML element IDs in `web/index.html` and verify `node --check` passes via `test_ui_and_webm.py`.
- Never commit generated media (`workspace/`, `inbox/`, `outbox/`, `sfx_library/`), model weights (`models/`), or personal JSON state (`learning_store.json`, `brand_kit.json`, etc.).
