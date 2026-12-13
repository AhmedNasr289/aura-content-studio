# AURA Voice Studio v5 (Agentic Self-Improving Creator Suite) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Transform Voice Studio into **AURA Voice Studio v5** — an agentic, self-improving voice mastering and creator suite with real-time dynamic audio diagnosis, an iterative self-correcting mastering loop, persistent user-preference learning, a dynamic in-app Best-Quality Guide, multi-size Whisper AI models, a 1-click Creator Pack generator, and elevated studio branding.

**Architecture:** Three focused new modules (`advisor.py`, `agent_master.py`, `creator_kit.py`) integrated cleanly with existing `analyzer.py`, `processor.py`, `transcriber.py`, `audiogram.py`, and `app.py`, plus a redesigned **AURA Voice Studio** glassmorphic UI (`web/index.html`) featuring Dark/Light themes, an Audio Health Score ring, an Agentic Co-Pilot panel, and 👍/👎 self-learning feedback.

**Tech Stack:** Python 3.14, FFmpeg 7.1 (`imageio_ffmpeg`), RNNoise Neural AI (`arnndn`), `faster-whisper` (`tiny`/`base`/`small`), Pillow, HTML5 Canvas + Web Audio API.

---

### Task 1: Agentic Audio Advisor & Self-Learning Preference Memory (`advisor.py`)
**Files:**
- Create: `C:\dev\voice-studio\advisor.py`
**Interfaces:**
- Produces: `AudioAdvice`, `LearningMemory`, `diagnose_and_advise(audio_path, target_preset) -> AudioAdvice`, `record_feedback(preset, tone, denoise_mode, ai_mix, rating, note) -> dict`, `get_learning_summary() -> dict`, `get_dynamic_guide(preset_name) -> dict`

- [ ] Implement acoustic scoring (0–100 Health Score), actionable diagnoses, optimal parameter recommendation (incorporating learned user preferences from `learning_store.json`), and context-aware per-target Best-Quality Guides.

---

### Task 2: Self-Correcting Agentic Mastering Loop & Creator Pack (`agent_master.py`, `creator_kit.py`)
**Files:**
- Create: `C:\dev\voice-studio\agent_master.py`
- Create: `C:\dev\voice-studio\creator_kit.py`
**Interfaces:**
- Produces: `AgentMasterResult`, `run_agentic_master(input_path, preset, output_path, base_options) -> AgentMasterResult`, `build_creator_pack(title, preset, transcript, chapters, metrics) -> dict`

- [ ] Implement autonomous 1–3 iteration mastering loop: Diagnose → Master → Verify QC → Self-Correct (adjusting compression/AI mix/re-pass if LUFS, True Peak, or ACX RMS fails) with full step-by-step reasoning trace.
- [ ] Implement Creator Pack generator producing ready-to-paste YouTube Description + Chapters, Podcast Show Notes, Social Hook Quotes, and Quality Scorecard Markdown.

---

### Task 3: v5 Agentic API Endpoints (`app.py`)
**Files:**
- Modify: `C:\dev\voice-studio\app.py`
**Endpoints Added:**
- `GET /api/guide?preset=<name>` — Dynamic Best-Quality Guide + Learned Preferences summary
- `POST /api/advise` — Instant raw file acoustic diagnosis + Health Score + optimal settings
- `POST /api/agent-master` — Autonomous self-correcting mastering with live reasoning trace
- `POST /api/feedback` — Record 👍 / 👎 self-learning preference signal
- `POST /api/creator-pack` — Generate ready-to-paste Creator Pack from mastered clip + transcript

---

### Task 4: AURA Voice Studio Rebrand & Dynamic Guidance UI (`web/index.html`)
**Files:**
- Modify: `C:\dev\voice-studio\web/index.html`
- [ ] Rebrand to **AURA Voice Studio** with animated aurora branding, Dark/Light theme switcher, Audio Health Score ring, **✨ Auto-Pilot Agentic Master** button, live Agent Reasoning Trace viewer, **👍 / 👎 Teach AI** feedback pills, Dynamic Best-Quality Guide panel, Whisper model selector (`tiny`/`base`/`small`), and **1-Click Creator Pack** panel.

---

### Task 5: End-to-End Verification & Live Deployment
- [ ] Verify `/api/advise`, `/api/agent-master`, `/api/feedback`, `/api/guide`, `/api/creator-pack`, and Whisper `base`/`tiny` live on `http://127.0.0.1:8765`.
