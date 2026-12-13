# AURA Content Studio v13 — Subagent-Driven Competitor-Killer Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate every high-priority gap uncovered by our 3 parallel research subagents (SaaS Competitor Gaps, Open-Source Repo Techniques, and AURA Codebase Audit) — shipping a persistent Creator Brand Kit, Synchronized Video Jump-Cut + Retake Remover, 2-Speaker Podcast Leveler with Cross-Bleed Suppression, Direct Soundboard Injection, Cross-Studio Asset Bus, and all critical stability/UX fixes.

---

### Task 1: Persistent Creator Brand Kit & Fast Pixel-Safe Graphics (`brand_kit.py`, `thumbnail_studio.py`, `audiogram.py`)
- Create `brand_kit.py` persisting `brand_kit.json` (`channel_name`, `badge_text`, `primary_hex`, `accent_hex`, `badge_bg_hex`, `karaoke_highlight_hex`).
- Upgrade `thumbnail_studio.py` and `audiogram.py` to:
  - Consume `load_brand_kit()` for channel footer, badge defaults, and custom brand colors.
  - Use vectorized NumPy gradient generation (replaces slow row-by-row Python `draw.line` loops).
  - Measure real pixel width (`draw.textlength`) when wrapping headlines (zero right-edge clipping).

### Task 2: Synchronized Video Jump-Cut, Dead-Air & False-Start Retake Remover (`jumpcut_engine.py`)
- Create `jumpcut_engine.py` combining:
  - FFmpeg `silencedetect` dead-air removal with Reaction Guard & configurable pre/post padding (100 ms) so breaths/laughs aren't clipped.
  - Whisper `word_timestamps=True` **Retake / False-Start Pruning** (`difflib.SequenceMatcher` detects stumbled repeated sentences and keeps only the clean final take) + verbal filler pruning.
  - Click-free synchronized `trim` + `atrim` + `afade` + `concat=v=1:a=1` for videos (runs BEFORE Reframe + Karaoke in `video_studio.py` so captions have ZERO desync!).

### Task 3: Multi-Track 2-Speaker Podcast & Interview Leveler (`podcast_duet.py`)
- Create `podcast_duet.py` accepting separate **Host** and **Guest** audio tracks:
  - Runs independent 4-Agent Spectral Mastering (`run_agentic_master`) on each speaker so both match exact `-16 LUFS` broadcast loudness.
  - Applies subtle cross-sidechain bleed suppression (ducks inactive mic -6 dB when the other speaker talks).
  - Mixes with `amix=inputs=2:normalize=0` (proper gain staging!) + final 2-pass EBU R128 broadcast QC verification.

### Task 4: Cross-Studio Wiring, Soundboard Direct Injection & Critical Audit Fixes (`app.py`, `processor.py`, `video_studio.py`, `web/index.html`)
- Add `threading.Lock` for `JOB_REGISTRY` & `SESSION_HISTORY` in `app.py`; fix `_handle_workspace_cleanup` to delete `history_store.json`.
- Fix `amix=normalize=0` + return real QC checks in `mix_voice_with_music` (`processor.py`).
- Probe actual source video width/height in `video_studio.py` + wire optional `jumpcut=True` (Dead Air + Retakes) & `agentic_audio=True`.
- Add endpoints: `GET/POST /api/brand-kit`, `POST /api/podcast-duet`, `sfx_id` support (`intro_sfx_id`, `outro_sfx_id`, `music_sfx_id`) in `/api/stitch-episode`, and `workspace_filename` bus on `/api/video-studio` & `/api/thumbnail`.
- Fix frontend bugs caught in audit: update `#downloadBtn` after Filler Cleaning, pass `script_id` on Script Vault save (stops duplicate creation), flow Teleprompter title/category across studios, add 1-click **"Send to Intro / Outro / Bed"** buttons on Soundboard cards, add **🎨 Brand Kit** modal/bar, **🎙🎙 2-Speaker Podcast Mixer**, and **✂️ Auto Jump-Cut Video** toggle!

### Task 5: Full 10-Suite Master Regression + Live Browser Verification
- Write `test_v13_gaps_crushed.py`, register as Suite #10 in `run_all_tests.py`, restart server, run all 10 suites, and verify live in browser.
