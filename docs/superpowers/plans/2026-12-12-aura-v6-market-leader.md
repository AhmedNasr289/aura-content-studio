# AURA Voice Studio v6 — Competitive Market Research & Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Outperform every paid SaaS competitor (Adobe Podcast Enhance, Descript, Auphonic, Riverside Magic Clips, Cleanvoice AI) in a single 100% local, zero-subscription, agentic creator platform with **8 platform targets**, **AI Filler-Word Surgical Removal**, **AI Viral Clip & Hook Finder**, and **1-Click Multi-Platform ZIP Export**.

## Competitive Market Research Summary (2025–2026)

| Competitor | Price | Core Strength | Key Gap AURA v6 Exploits |
|---|---|---|---|
| **Adobe Podcast Enhance** | Free / CC | 1-click noise & reverb rescue | Zero manual controls, no LUFS targets, cloud file limits |
| **Descript** | \$16–\$24/mo | Text editing + filler removal | Heavy cloud lock-in, expensive for high-volume creators |
| **Auphonic** | \$11+/mo (2h free) | Broadcast LUFS + multi-output | No viral clips, no creative FX, no local AI subtitles |
| **Riverside Magic Audio/Clips** | \$19–\$24/mo | Remote recording + AI short clips | Subscription required, watermarks on free tier |
| **Cleanvoice AI** | €13+/mo | Multilingual filler/click removal | No broadcast loudness mastering or video remux |

---

### Task 1: Expand Platform Targets to 8 Creator Niches (`presets.py` + `advisor.py`)
- Add **`shorts_reels`** (-13 LUFS mobile-speaker punch), **`course_tutorial`** (-15 LUFS long-listen non-fatiguing clarity), **`streaming_gaming`** (-14 LUFS extreme keyboard/fan AI denoise + fast shout limiter), and **`broadcast_tv`** (-23 LUFS EBU R128 TV/Radio commercial) alongside `youtube`, `podcast`, `audiobook`, and `voicememo`.
- Add tailored Dynamic Quality Guides for all 8 targets in `advisor.py`.

### Task 2: AI Filler-Word Detector & Surgical Auto-Cutter (`filler_cleaner.py`)
- Use `faster-whisper` (`word_timestamps=True`) to detect English & Arabic verbal fillers (`um`, `uh`, `uhm`, `erm`, `hmm`, `ah`, `er`, `you know`, `يعني`, `آه`, `امم`).
- Surgically remove detected filler time ranges with FFmpeg `atrim` + `concat` and return `fillers_found`, `fillers_removed`, `time_saved_sec`, and the cleaned audio path.

### Task 3: AI Viral Clip & Hook Finder (`viral_clips.py`)
- Score transcript windows on hook power (questions, numbers, strong action/emotion keywords, ideal 15–60s pacing) to rank the top viral moments.
- Provide `extract_clip(audio_path, start_sec, end_sec, out_path)` so any viral clip can be downloaded or turned into a 9:16 Audiogram Short in one click.

### Task 4: 1-Click Multi-Platform Export Bundle (`multi_export.py`)
- Produce a single `.ZIP` bundle containing mastered outputs for **YouTube (-14 LUFS WAV)**, **Podcast (-16 LUFS MP3)**, **Shorts/Reels (-13 LUFS MP3)**, **Audacity Labels (.txt)**, and **Creator Notes (.md)**.

### Task 5: Wire v6 API Endpoints & Upgrade AURA UI (`app.py` + `web/index.html`)
- Add `/api/clean-fillers`, `/api/viral-clips`, `/api/extract-clip`, and `/api/multi-export`.
- Upgrade UI with all **8 Platform Target cards**, **✂️ AI Filler-Word Remover** panel, **🔥 AI Viral Clip Finder** panel (with 1-click "Render as 9:16 Short"), and **📦 1-Click Multi-Platform ZIP Bundle** button.
