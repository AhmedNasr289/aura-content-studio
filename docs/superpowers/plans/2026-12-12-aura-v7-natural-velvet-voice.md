# AURA Voice Studio v7 — Natural, Warm & Relaxing Studio Voice Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Elevate voice quality to sound deeply natural, warm, human, and relaxing to every listener — eliminating AI robotic artifacts, ear-fatiguing 3 kHz harshness, and over-compressed "pumping" while preserving studio clarity.

**Architecture:**
1. **Acoustic Naturalness Guard (`advisor.py`):** Dynamically scales RNNoise AI wet/dry mix down to `25–35%` on already-clean rooms (noise floor `< -65 dB`) so micro-harmonics and natural breath are never stripped, and computes a **Listener Comfort & Naturalness** diagnosis.
2. **Velvet Vocal Tone & Relaxing Target (`presets.py`, `creative_fx.py`):**
   - New `velvet_relaxing` Vocal Tone: `+2.2 dB` warm chest shelf (`135 Hz`), `-2.2 dB` boxiness dip (`280 Hz`), `-1.6 dB` ear-fatigue anti-harshness dip (`3100 Hz`), `+1.4 dB` silky air shelf (`11.5 kHz`).
   - New `relaxing_story` target (`-18 LUFS`, `-1.5 dBTP`, gentle `2.0:1` optical-style compression, `30 ms` attack / `320 ms` release, zero harshness).
   - New `velvet_studio` (Neumann U87 warmth) and `meditation_calm` (ultra-soothing storytelling with gentle stereo bloom) Creative FX.
3. **Smooth Optical-Style Dynamics (`processor.py`):** Wide soft-knee (`knee=6`), transparent attack/release curves, and `natural_mode` option that prevents over-compression and robotic AI artifacts.
4. **UI Integration (`web/index.html`):** Adds **🌙 Relaxing / Calm Narration** target card, **Velvet Relaxing** tone pill, **✨ Naturalness Guard** toggle (ON by default), and **Neumann Velvet / Calm Meditation** FX options.
