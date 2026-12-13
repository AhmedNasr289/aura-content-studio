# AURA Content Studio v12 — Full End-to-End Creator Suite Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Transform **AURA Voice Studio** into **AURA Content Studio v12** — a complete, 100% local, zero-subscription all-in-one content creator workspace unifying 5 studios: **Voice & Audio AI Studio**, **Script & Teleprompter Studio**, **Video Auto-Reframe & Karaoke Captions Studio**, **Thumbnail & Podcast Cover Studio**, and **Royalty-Free Creator Soundboard**.

**Architecture:** Clean modular Python backend (`scripts_vault.py`, `video_studio.py`, `thumbnail_studio.py`, `soundboard.py`) built strictly on existing zero-bloat dependencies (`PIL`, `numpy`, `onnxruntime`, `faster_whisper`, `FFmpeg 7.1`), exposed via REST endpoints in `app.py` and unified in a sleek 5-tab workspace UI (`web/index.html`).

---

### Task 1: Script Vault (`scripts_vault.py`) & Royalty-Free SFX Soundboard (`soundboard.py`)
- **`scripts_vault.py`:** CRUD persistence (`scripts_store.json`), reading-time calculator (WPM), and 4 starter creator script templates (YouTube Hook-Story-CTA, 60s Viral Short, Podcast Outline, Calm Story).
- **`soundboard.py`:** Procedural 48 kHz 24-bit royalty-free SFX generator (Whoosh, Pop Ding, Sub Boom, Soft Chime, Tension Riser, UI Click, Podcast Chord Bumper, 10s Calm Rain Ambience Bed) cached under `sfx_library/`.

### Task 2: High-CTR Thumbnail & Podcast Cover Generator (`thumbnail_studio.py`)
- Render razor-sharp `1280×720` YouTube Thumbnails and `1400×1400` Podcast Cover Art via Pillow (`PIL`) with 5 studio themes, optional user photo/video-frame background (auto-extracts a frame from any uploaded MP4!), cinematic vignette, accent badge pill, and high-CTR outlined typography.

### Task 3: Video Auto-Reframe + Hormozi/Neon/Luxury Word-by-Word Karaoke Captions (`video_studio.py`)
- Use Whisper `word_timestamps=True` to build true `.ASS` dynamic word-highlight karaoke captions (`hormozi_gold`, `neon_cyber`, `minimal_luxury`) with 3–4 words per energetic punch line.
- Process any video (`.mp4`/`.mov`/`.mkv`) in one pass: **AURA AI Voice Mastering** + **Auto-Reframe** (`9:16` center crop, `9:16` blurred-cinema fill, `1:1` square, or `keep_original`) + **Burned-In Karaoke Captions**.

### Task 4: Wire v12 API Endpoints (`app.py`) & 5-Tab AURA Content Studio UI (`web/index.html`)
- Add endpoints: `/api/scripts` (GET/POST/DELETE), `/api/sfx` (GET list & serve WAV), `/api/thumbnail` (POST), `/api/video-studio` (POST), and update `/api/health` to `12.0-content-studio`.
- Upgrade `web/index.html` with a crisp **5-Tab Top Navigation Bar** (`🎙 Voice Studio` | `📜 Teleprompter` | `🎬 Video & Karaoke` | `🖼️ Thumbnails` | `🎛️ Soundboard`) so all existing v11 voice features stay fast & accessible while unlocking the full creator lifecycle.

### Task 5: Full 9-Suite Master Regression + Live Browser Verification
- Write `test_v12_content_studio.py`, register as Suite #9 in `run_all_tests.py`, restart server, run all 9 suites, and verify all 5 tabs interactively in the live browser.
