"""Local AI speech-to-text transcription (5 Whisper INT8 Tiers + Cache Inspector + Async Downloader)."""

from __future__ import annotations

import gc
import os
import subprocess
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
from faster_whisper import WhisperModel

from analyzer import get_ffmpeg_exe

WHISPER_TIERS: Dict[str, Dict[str, object]] = {
    "tiny": {
        "repo_id": "Systran/faster-whisper-tiny",
        "label": "Whisper Tiny (Fastest Draft · ~75 MB)",
        "size_mb": 75,
        "multilingual": True,
        "best_for": "Instant previews, quick Shorts drafts & fast English checks",
        "pro_tip": "Runs ~20x faster than real-time on CPU — ideal for rapid iteration.",
    },
    "base": {
        "repo_id": "Systran/faster-whisper-base",
        "label": "Whisper Base (Quick Clean · ~145 MB)",
        "size_mb": 145,
        "multilingual": True,
        "best_for": "Clean English voice notes & quick YouTube timestamps",
        "pro_tip": "Strong upgrade over Tiny for proper nouns at almost zero wait.",
    },
    "small": {
        "repo_id": "Systran/faster-whisper-small",
        "label": "Whisper Small (Balanced Daily · ~485 MB)",
        "size_mb": 485,
        "multilingual": True,
        "best_for": "Daily creator workflow — strong English + multilingual accuracy",
        "pro_tip": "Best everyday speed-to-accuracy sweet spot for 10–30 min videos.",
    },
    "distil-large-v3": {
        "repo_id": "Systran/faster-distil-whisper-large-v3",
        "label": "Distil-Large-v3 (Pro English · ~1.5 GB)",
        "size_mb": 1500,
        "multilingual": False,
        "best_for": "Maximum English caption accuracy (~99% Large-v3 quality)",
        "pro_tip": "English-specialized distilled model — razor-sharp technical terms.",
    },
    "large-v3-turbo": {
        "repo_id": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "label": "Whisper Large-v3-Turbo (Flagship AR+EN · ~1.55 GB)",
        "size_mb": 1550,
        "multilingual": True,
        "best_for": "Flagship Arabic, Egyptian/Gulf dialects, bilingual & final publish captions",
        "pro_tip": "Already cached locally on this workstation — 4-layer turbo decoder!",
    },
}

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: OrderedDict[str, WhisperModel] = OrderedDict()
_MAX_RAM_MODELS = 2
_DOWNLOAD_STATUS: Dict[str, Dict[str, str]] = {}
_CACHE_TTL_SEC = 30.0
_CACHE_SCAN_TS: float = 0.0
_CACHE_LOCAL_MAP: Dict[str, bool] = {}
_CACHE_SCAN_LOCK = threading.Lock()


@dataclass(frozen=True)
class WordToken:
    """Single word-level timestamp token from Whisper."""

    start_sec: float
    end_sec: float
    word: str


@dataclass(frozen=True)
class TranscriptSegment:
    """Single timed subtitle/transcript cue."""

    index: int
    start_sec: float
    end_sec: float
    text: str


@dataclass(frozen=True)
class TranscriptionResult:
    """Full AI transcription output with SRT, VTT, and plain text."""

    language: str
    language_probability: float
    text: str
    srt: str
    vtt: str
    segments: List[TranscriptSegment]
    model_used: str = "tiny"


@dataclass(frozen=True)
class RichTranscriptionResult:
    """Single-pass AI transcription returning BOTH segments AND word-level timestamps."""

    language: str
    language_probability: float
    text: str
    srt: str
    vtt: str
    segments: List[TranscriptSegment]
    words: List[WordToken]
    model_used: str = "tiny"


def _fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _fmt_vtt_time(seconds: float) -> str:
    return _fmt_srt_time(seconds).replace(",", ".")


def _is_model_cached_local(repo_id: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        res = try_to_load_from_cache(repo_id=repo_id, filename="model.bin")
        return isinstance(res, str) and Path(res).is_file()
    except Exception:
        return False


def _invalidate_model_cache_scan() -> None:
    global _CACHE_SCAN_TS
    with _CACHE_SCAN_LOCK:
        _CACHE_SCAN_TS = 0.0


def list_whisper_models(*, force_refresh: bool = False) -> List[Dict[str, object]]:
    """Inspect local HuggingFace cache (30s TTL cached, zero network) and return tier statuses."""
    global _CACHE_SCAN_TS
    now = time.monotonic()
    with _CACHE_SCAN_LOCK:
        if force_refresh or not _CACHE_LOCAL_MAP or (now - _CACHE_SCAN_TS) >= _CACHE_TTL_SEC:
            for key, meta in WHISPER_TIERS.items():
                _CACHE_LOCAL_MAP[key] = _is_model_cached_local(str(meta["repo_id"]))
            _CACHE_SCAN_TS = now
        cached_snapshot = dict(_CACHE_LOCAL_MAP)

    out: List[Dict[str, object]] = []
    for key, meta in WHISPER_TIERS.items():
        cached = bool(cached_snapshot.get(key, False))
        dl = _DOWNLOAD_STATUS.get(key, {})
        out.append(
            {
                "id": key,
                "label": meta["label"],
                "size_mb": meta["size_mb"],
                "multilingual": meta["multilingual"],
                "best_for": meta["best_for"],
                "pro_tip": meta["pro_tip"],
                "cached": cached,
                "loaded_in_ram": key in _MODEL_CACHE,
                "download_state": dl.get("state", "ready" if cached else "not_downloaded"),
                "download_message": dl.get("message", ""),
            }
        )
    return out


def start_whisper_download(model_size: str) -> Dict[str, str]:
    """Start non-blocking background download of a curated Whisper tier."""
    size = model_size if model_size in WHISPER_TIERS else "small"
    _invalidate_model_cache_scan()
    if _is_model_cached_local(str(WHISPER_TIERS[size]["repo_id"])):
        _DOWNLOAD_STATUS[size] = {"state": "ready", "message": f"{size} is already cached locally."}
        return _DOWNLOAD_STATUS[size]
    if _DOWNLOAD_STATUS.get(size, {}).get("state") == "downloading":
        return _DOWNLOAD_STATUS[size]

    _DOWNLOAD_STATUS[size] = {"state": "downloading", "message": f"Downloading Whisper {size} into local cache..."}

    def _worker() -> None:
        try:
            from faster_whisper.utils import download_model

            download_model(size)
            _invalidate_model_cache_scan()
            _DOWNLOAD_STATUS[size] = {"state": "ready", "message": f"Whisper {size} downloaded & ready offline!"}
        except Exception as exc:
            _DOWNLOAD_STATUS[size] = {"state": "error", "message": str(exc)[:180]}

    threading.Thread(target=_worker, daemon=True, name=f"whisper-dl-{size}").start()
    return _DOWNLOAD_STATUS[size]


def _decode_to_16k_mono_float32(src: Path) -> np.ndarray:
    """Decode any audio/video file to 16 kHz mono float32 PCM via FFmpeg (bypasses PyAV)."""
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")[-500:]
        raise RuntimeError(f"FFmpeg decode for Whisper failed (rc={proc.returncode}): {err}")
    if not proc.stdout:
        return np.zeros(16000, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _get_model(model_size: str = "tiny") -> WhisperModel:
    size = model_size if model_size in WHISPER_TIERS else "tiny"
    with _MODEL_LOCK:
        if size in _MODEL_CACHE:
            _MODEL_CACHE.move_to_end(size)
            return _MODEL_CACHE[size]
        while len(_MODEL_CACHE) >= _MAX_RAM_MODELS:
            _MODEL_CACHE.popitem(last=False)
            gc.collect()
        cpu_threads = min(8, max(2, (os.cpu_count() or 4) // 2))
        _MODEL_CACHE[size] = WhisperModel(
            size,
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
            num_workers=1,
        )
        return _MODEL_CACHE[size]


def transcribe_audio(
    audio_path: str | Path,
    *,
    model_size: str = "tiny",
    language: str | None = None,
) -> TranscriptionResult:
    """Transcribe an audio/video file locally on CPU and produce SRT, VTT, and text."""
    src = Path(audio_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {src}")

    size = model_size if model_size in WHISPER_TIERS else "tiny"
    audio_np = _decode_to_16k_mono_float32(src)
    model = _get_model(size)
    lang_arg = language.strip().lower() if language and language.strip() and language != "auto" else None
    raw_segments, info = model.transcribe(audio_np, language=lang_arg, vad_filter=True)

    segments: List[TranscriptSegment] = []
    srt_lines: List[str] = []
    vtt_lines: List[str] = ["WEBVTT", ""]
    plain_parts: List[str] = []

    for idx, seg in enumerate(raw_segments, start=1):
        txt = seg.text.strip()
        if not txt:
            continue
        item = TranscriptSegment(
            index=idx,
            start_sec=round(float(seg.start), 3),
            end_sec=round(float(seg.end), 3),
            text=txt,
        )
        segments.append(item)
        plain_parts.append(txt)
        srt_lines.append(f"{idx}\n{_fmt_srt_time(item.start_sec)} --> {_fmt_srt_time(item.end_sec)}\n{txt}\n")
        vtt_lines.append(f"{_fmt_vtt_time(item.start_sec)} --> {_fmt_vtt_time(item.end_sec)}\n{txt}\n")

    return TranscriptionResult(
        language=str(info.language),
        language_probability=round(float(info.language_probability), 3),
        text=" ".join(plain_parts),
        srt="\n".join(srt_lines),
        vtt="\n".join(vtt_lines),
        segments=segments,
        model_used=size,
    )


def transcribe_with_words(
    audio_path: str | Path,
    *,
    model_size: str = "tiny",
    language: str | None = None,
) -> RichTranscriptionResult:
    """Single-pass Whisper transcription returning segments, SRT/VTT AND exact word timestamps."""
    src = Path(audio_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {src}")

    size = model_size if model_size in WHISPER_TIERS else "tiny"
    audio_np = _decode_to_16k_mono_float32(src)
    model = _get_model(size)
    lang_arg = language.strip().lower() if language and language.strip() and language != "auto" else None
    raw_segments, info = model.transcribe(
        audio_np, language=lang_arg, vad_filter=True, word_timestamps=True
    )

    segments: List[TranscriptSegment] = []
    words: List[WordToken] = []
    srt_lines: List[str] = []
    vtt_lines: List[str] = ["WEBVTT", ""]
    plain_parts: List[str] = []

    for idx, seg in enumerate(raw_segments, start=1):
        txt = seg.text.strip()
        if not txt:
            continue
        item = TranscriptSegment(
            index=idx,
            start_sec=round(float(seg.start), 3),
            end_sec=round(float(seg.end), 3),
            text=txt,
        )
        segments.append(item)
        plain_parts.append(txt)
        srt_lines.append(f"{idx}\n{_fmt_srt_time(item.start_sec)} --> {_fmt_srt_time(item.end_sec)}\n{txt}\n")
        vtt_lines.append(f"{_fmt_vtt_time(item.start_sec)} --> {_fmt_vtt_time(item.end_sec)}\n{txt}\n")
        for w in getattr(seg, "words", None) or []:
            wtxt = str(getattr(w, "word", "")).strip()
            if not wtxt:
                continue
            ws = max(0.0, float(w.start))
            we = max(ws + 0.06, float(w.end))
            words.append(WordToken(start_sec=round(ws, 3), end_sec=round(we, 3), word=wtxt))

    return RichTranscriptionResult(
        language=str(info.language),
        language_probability=round(float(info.language_probability), 3),
        text=" ".join(plain_parts),
        srt="\n".join(srt_lines),
        vtt="\n".join(vtt_lines),
        segments=segments,
        words=words,
        model_used=size,
    )
