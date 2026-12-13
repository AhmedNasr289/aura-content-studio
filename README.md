# AURA Content Studio v17

**100% Local, Offline, Closed-Loop Multi-Agent AI Studio for Creators** — Voice Mastering, Script & Teleprompter, Video/Montage/Auto-Shorts, WCAG-Verified Thumbnails, and Royalty-Free Soundboard in one zero-subscription local web app.

[![Live Website](https://img.shields.io/badge/Live%20Website-GitHub%20Pages-f59e0b.svg)](https://ahmednasr289.github.io/aura-content-studio/)
[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![100% Local](https://img.shields.io/badge/Privacy-100%25%20Local%20Offline-22c55e.svg)](#architecture)

> **🌐 Try it live right now in your browser:** **https://ahmednasr289.github.io/aura-content-studio/** (interactive Web Audio mastering sandbox, AR/EN teleprompter & script coach, WCAG thumbnail generator & 48 kHz soundboard — or install locally below for the full ONNX/Whisper/FFmpeg v17 engine!)

---

## Why AURA Content Studio?

Most creator toolchains scatter your workflow across 5+ paid subscriptions (Descript, Adobe Podcast, OpusClip, CapCut, Canva) while uploading raw footage to cloud servers. **AURA Content Studio** runs entirely on your own CPU using bundled static FFmpeg, ONNX neural speech enhancers, Silero VAD v6, `faster-whisper` (INT8), Pillow, and NumPy — with **closed-loop AI critics** that measure, verify, and self-correct every audio, video, and thumbnail render before handing it to you.

---

## The 5 Integrated Studios

### 1. Voice & Ultra Recording Studio Mastering Console
- **9 Broadcast Platform Targets:** YouTube (`-14 LUFS`), Relaxing/Calm Velvet (`-18 LUFS`), Shorts/Reels (`-13 LUFS`), Podcast (`-16 LUFS`), Audiobook ACX (`-20 LUFS / -3 dBTP`), Courses/Tech (`-15 LUFS`), Streaming/Gaming, Broadcast TV (`-23 LUFS`), and Voice Memo Rescue.
- **5-Agent Closed-Loop Mastering Council (`agent_master.py`):**
  - Diagnoses loudness, noise floor, F0 vocal register, 50/60 Hz hum, plosives, sibilance spikes, and spectral resonances.
  - Runs **Ultra Recording Studio DSP**: Zero-Phase De-Plosive Shield -> Silero-VAD Surgical De-Breath -> Dynamic Sibilance Soothe -> Calibrated Resonance Tamer -> 10-Band Reference Tone Matching (U87 / Crisp YT / Velvet ACX or custom sample) -> Analytical `0 VU` Gain Staging -> Serial `1176 FET -> LA-2A Optical` Compression -> 4× Unity Console Harmonic Sheen -> 4× Oversampled True-Peak ASC Limiter.
  - **Best-Pass Staging & Regression Rollback:** Runs loudness-matched perceptual A/B scoring on *every* pass and automatically rolls back if a retry degrades naturalness or quality.
- **Parallel 3-Way Ultra Shootout:** Generates Velvet Ultra, Broadcast Ultra, and Dual-Neural Rescue masters in parallel with objective perceptual scoring.
- **Creator Production Tools:** Lossless MP4 video audio remux (`-c:v copy`), Sync-Locked 2-Speaker Podcast Duet Leveler, Episode Intro/Outro/Music Stitcher, Batch Season Mastering ZIP (up to 20 episodes to uniform LUFS), Whisper AI Subtitles (`.SRT`/`.VTT`), AI Filler-Word Cleaner (`um`/`uh`/`يعني`), Viral Clip Finder, and Social Audiograms.

### 2. Script Vault & Auto-Scrolling Teleprompter
- **AI Script & Pacing Coach (`POST /api/scripts/analyze`):** Detects Arabic/English + RTL automatically, scores your opening hook (`0–100`), calibrates WPM, checks Shorts duration budgets, flags >24-word run-on breath sentences and draft fillers, and distills a punchy 2–4 word thumbnail headline.
- **Smart Teleprompter:** Font-calibrated smooth eye-line scrolling, horizontal glass-rig Mirror mode, RTL auto-direction, and simultaneous live mic recording that routes straight into Voice Studio & syncs titles to Thumbnails.

### 3. Video, Beat-Synced Montage & Auto-Shorts Factory
- **Single Video + Cinema FX:** 16:9->9:16 Blurred Fill / Center Crop / 1:1 Square, Silero VAD v6 Jump-Cut + False-Start Retake Pruning, 10 FFmpeg Cinema Color Grades, 2× Supersampled Dynamic Zoom, Rubberband Speed, Rounded PiP Cutaways, Frosted Reactive Waveform Bar, Brand-Kit Lower-Thirds, and Arabic/English Word-by-Word Karaoke Captions.
- **Beat-Synced Multi-Clip Montage:** Stitches 2–8 mixed-resolution/FPS clips with 12+ `xfade` transitions snapped to music BPM beat grids (`beat_detector.py`) and optional cut SFX.
- **1-Click Auto-Shorts Factory:** Runs a single Whisper pass on long videos to rank hooks and export Top 1–3 vertical 9:16 Karaoke Shorts + 1080×1920 Covers + Upload Kit ZIP (handles silent B-roll gracefully).
- **Closed-Loop Video QC (`video_qc.py`):** Verifies output resolution, A/V sync (`±ms`), black frames, Shorts duration bounds (`<= 59.5s`), and post-mux loudness — auto-remuxing lossless `-c:v copy` with a 4× limiter if post-mux audio drifts.

### 4. High-CTR Thumbnail & Cover Art Studio
- **12 Visual Themes + 6 Composable FX Layers** across YouTube (`1280×720`), Podcast (`1400×1400`), and Shorts (`1080×1920`), with direct MP4 frame extraction and a persistent **Creator Brand Kit**.
- **Closed-Loop WCAG 2.1 Contrast & Safe-Zone Critic (`thumbnail_studio.py`):** Automatically checks headline & subheadline contrast against the actual pixels behind the text and escalates directional scrim, outline stroke, or frosted backing across up to 3 passes until contrast exceeds `4.5:1`. Includes logical-order Arabic multi-line wrapping so Arabic headlines never invert vertically.

### 5. Royalty-Free Soundboard & Multimodal AI Director
- **16 Broadcast 48 kHz WAV SFX & Ambient Beds** synthesized locally (`soundboard.py`) — 100% royalty-free forever, linkable in 1 click to Episode Stitcher & Montage Builder.
- **Multimodal 4-Agent AI Director (`ai_director.py`):** Accepts natural-language briefs (EN/AR), active audio/video, and your script to coordinate all 5 studios simultaneously, continuously learning your 5-trait **Creator DNA** from 👍/👎 ratings across every studio.

---

## Quick Start (1-Click Install)

### Windows (PowerShell)
```powershell
git clone https://github.com/AhmedNasr289/aura-content-studio.git
cd aura-content-studio
.\install.ps1
```
*(Or simply double-click **`run.bat`** after cloning!)*

### macOS & Linux
```bash
git clone https://github.com/AhmedNasr289/aura-content-studio.git
cd aura-content-studio
chmod +x install.sh run.sh
./install.sh
```

Then open **`http://127.0.0.1:8765`** in any modern browser.

### Manual Setup (Any OS)
```bash
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt
python app.py 8765
```

---

## CLI Usage (`voice_studio.py`)

In addition to the full web studio, AURA ships with a standalone CLI:

```bash
# Master a voiceover for YouTube (-14 LUFS)
python voice_studio.py process input.wav -p youtube

# Watch an inbox folder and auto-master dropped files
python voice_studio.py watch --inbox ./inbox --outbox ./outbox -p podcast

# Generate Whisper AI subtitles (.SRT / .VTT)
python voice_studio.py transcribe input.wav --model tiny --language auto

# Render an animated 9:16 social audiogram
python voice_studio.py audiogram mastered.wav --aspect shorts --theme cyber_indigo
```

---

## Configuration (Environment Variables)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AURA_HOST` | `127.0.0.1` | Bind host for the local HTTP server |
| `AURA_PORT` | `8765` | Port for the local HTTP server |
| `AURA_AUDACITY_EXE` | Auto-detected | Optional path to local Audacity executable for "Edit in Audacity" |

---

## Architecture

```text
app.py                  # Multi-threaded local HTTP API (HTTP 206 streaming) & static UI host
web/index.html          # Flagship 5-Studio Console UI (dark/light, 10-band EQ canvas, Ctrl+K palette)
agent_master.py         # 5-Agent Closed-Loop Mastering Council, Best-Pass Rollback & Parallel Shootout
processor.py            # Ultra Recording Studio DSP chain (0 VU -> 1176 -> LA-2A -> 4x Sheen -> 4x Limiter)
neural_enhancer.py      # GTCRN ONNX + RNNoise Dual-Neural Hybrid 48 kHz enhancer + Auto De-Hum
deplosive.py            # Zero-phase <140 Hz P/B transient plosive shield
debreath.py             # Silero VAD v6 + spectral flatness surgical breath attenuator
eq_matcher.py           # 10-band active-speech Reference Tone Matcher
spectral_ai.py          # 6-band spectral diagnostics & loudness-matched perceptual A/B scorer
advisor.py              # Acoustic & spectral co-pilot + preference learning store
ai_director.py          # Multimodal 4-Agent Cross-Studio Production Director & 5-trait Creator DNA
video_studio.py         # Single Video Reframe, Jump-Cut, Cinema FX, PiP, Waveform & Karaoke
montage_engine.py       # 2-8 Clip Beat-Synced xfade Montage Builder + 10 Cinema Color Grades
shorts_factory.py       # Single-pass Whisper Auto-Viral-Shorts Factory + Covers + ZIP Pack
video_qc.py             # Closed-loop post-render Video/Audio QC & lossless auto-remux critic
thumbnail_studio.py     # 12 Themes, 6 FX Layers, Arabic multi-line wrap & WCAG 2.1 contrast critic
script_coach.py         # AR/EN Hook, Pacing, Filler, Shorts Budget & Headline Distiller
soundboard.py           # 16 synthesized royalty-free 48 kHz WAV SFX & ambient beds
run_all_tests.py        # Unified 14-suite end-to-end regression runner
```

---

## Testing & Verification

AURA ships with **14 automated end-to-end regression suites** covering audio DSP, neural models, closed-loop rollback, podcast duet sync, WCAG thumbnail auto-correction, video/montage/shorts QC, script coach, multimodal director, and UI/JS integrity:

```bash
# Terminal 1
python app.py 8765

# Terminal 2
python run_all_tests.py
```

---

## Third-Party Open Models & Tools

AURA Content Studio's source code is MIT-licensed and automatically fetches/uses these awesome open-source components locally at runtime:
- **FFmpeg** (via `imageio-ffmpeg`) — broadcast audio/video processing & EBU R128 loudness normalization.
- **RNNoise Models** ([GregorR/rnnoise-models](https://github.com/GregorR/rnnoise-models)) — real-time neural voice denoising.
- **GTCRN ONNX** ([Xiaobin-Rong/gtcrn](https://github.com/Xiaobin-Rong/gtcrn)) — ultra-lightweight deep neural speech enhancement & dereverberation.
- **Silero VAD v6** (bundled via `faster-whisper`) — high-speed CPU neural voice activity detection.
- **faster-whisper** ([SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)) — local INT8 Whisper speech-to-text across 98 languages.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
