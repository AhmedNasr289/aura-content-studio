# AURA Voice Studio v11 — Multi-Agent Spectral Mastering & AI Shootout Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Evolve AURA Voice Studio into a true **Multi-Agent Psychoacoustic Mastering System** with real 6-band FFT spectral voice analysis, F0 pitch-adaptive EQ, a 4-Agent Mastering Council, a 1-click **3-Way AI Studio Shootout** that trains self-learning memory, **Loudness-Matched A/B Monitoring** (like iZotope Ozone), and persistent session history across restarts.

---

### Task 1: Psychoacoustic 6-Band Spectral AI & Pitch-Adaptive EQ (`spectral_ai.py`)
- Analyze 48 kHz voice audio in pure NumPy to measure:
  - 6 psychoacoustic frequency bands (Sub-Rumble `20–80 Hz`, Warmth `80–220 Hz`, Mud `220–450 Hz`, Presence/Harshness `2.2–4.5 kHz`, Sibilance `5.5–9 kHz`, Studio Air `9–18 kHz`) normalized against overall speech body energy.
  - Fundamental vocal pitch (`F0 Hz`) via autocorrelation + register label (`Deep Bass`, `Warm Baritone / Alto`, `Tenor / Soprano`).
  - Synthesize an `AdaptiveEQ` prescription (custom high-pass cutoff adapted to F0, surgical mud cut, anti-harshness cut, air restoration, and adaptive de-esser intensity).
- Wire optional `adaptive_eq` into `processor.py` (`ProcessingOptions.adaptive_eq_filters`).

### Task 2: 4-Agent Mastering Council & 3-Way AI Studio Shootout (`agent_master.py` + `advisor.py`)
- Upgrade `advisor.py` (`diagnose_and_advise`) to include the full `spectral_profile` + `adaptive_eq` insights in its Health Score & Co-Pilot diagnoses.
- Upgrade `agent_master.py` into a 4-Agent Council (`Diagnostician → Adaptive EQ Architect → Critic/Self-Corrector → Shootout Director`) and add `run_agentic_shootout()` producing 3 distinct mastered variants (**Velvet Natural**, **Broadcast Pro**, **GTCRN Ultra-Pure**) for instant side-by-side comparison.

### Task 3: v11 API Endpoints & Persistent Session History (`app.py`)
- Persist `SESSION_HISTORY` & `JOB_REGISTRY` to `workspace/history_store.json` (auto-pruning missing files on boot).
- Add `POST /api/agent-shootout` and update `/api/health` to `11.0-multi-agent-spectral`.

### Task 4: Studio UI — 6-Band Spectral Bar Meter, Loudness-Matched A/B & 3-Way Shootout (`web/index.html`)
- Display live **6-Band Voice Spectral Fingerprint** + **Pitch (F0 Hz)** inside the Co-Pilot card on every drop/record.
- Add **⚖️ Loudness-Match A/B** toggle using Web Audio `GainNode` so A and B play at matched perceived loudness.
- Add **⚔️ AI 3-Way Shootout** button & interactive winner-picker card that feeds directly into AURA's self-learning memory.

### Task 5: 8-Suite Master Regression Verification (`test_v11_spectral_agents.py` + `run_all_tests.py`)
- Verify spectral band analysis, F0 pitch estimation, adaptive EQ application, 3-Way AI Shootout, persistent history, and all prior 7 suites live on `http://127.0.0.1:8765`.
