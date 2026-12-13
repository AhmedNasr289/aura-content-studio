"""Local HTTP server for AURA Content Studio v17 (True Closed-Loop Multi-Agent Studio: Best-Pass Rollback, Video/Thumb QC Critics, Script Coach & Multimodal Director)."""

from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from advisor import diagnose_and_advise, get_dynamic_guide, get_learning_summary, record_feedback
from agent_master import run_agentic_master, run_agentic_shootout
from ai_director import (
    DIRECTOR_ARCHETYPES,
    STUDIO_COACH_RECIPES,
    get_creator_dna,
    plan_production,
    record_cross_studio_feedback,
    reset_learning_store,
)
from analyzer import analyze_audio, check_compliance, get_ffmpeg_exe
from audiogram import create_audiogram
from automator import VIDEO_EXTENSIONS, remux_video_with_mastered_audio, watch_folder_once
from batch_season import master_season_batch
from beat_detector import analyze_beats
from brand_kit import BrandKit, load_brand_kit, save_brand_kit
from creative_fx import CREATIVE_FX
from creator_kit import build_creator_pack
from eq_matcher import (
    compute_tone_match,
    delete_reference_profile,
    extract_reference_profile,
    load_reference_profiles,
)
from filler_cleaner import remove_fillers
from models import list_installed_models
from montage_engine import (
    DYNAMIC_ZOOM_MODES,
    MONTAGE_TRANSITIONS,
    VIDEO_COLOR_GRADES,
    render_video_montage,
)
from neural_enhancer import GTCRN_PATH
from podcast_duet import master_podcast_duet
from presets import PRESETS, VOCAL_TONES, ProcessingOptions, get_preset
from processor import mix_voice_with_music, process_voice
from profiles import calibrate_profile, delete_profile, load_profiles
from script_coach import analyze_script
from scripts_vault import SCRIPT_TEMPLATES, delete_script, load_scripts, save_script
from segments import detect_speech_segments, format_audacity_labels, format_youtube_chapters
from shorts_factory import run_shorts_factory
from soundboard import SFX_CATALOG, SFX_CATEGORY_GUIDES, SFX_DIR, ensure_sfx_library
from spectral_ai import analyze_spectral_profile, compare_loudness_matched
from studio_mixer import generate_qc_certificate_html, stitch_episode
from thumbnail_studio import THUMB_FX_CATALOG, THUMB_THEMES, generate_thumbnail
from transcriber import list_whisper_models, start_whisper_download, transcribe_audio
from vad_engine import VAD_PROFILES, analyze_speech_vad, is_silero_vad_available
from video_studio import KARAOKE_STYLES, process_video_studio
from viral_clips import build_multi_platform_bundle, extract_clip, find_viral_clips

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
WORK_DIR = BASE_DIR / "workspace"
INBOX_DIR = BASE_DIR / "inbox"
OUTBOX_DIR = BASE_DIR / "outbox"


def _find_audacity_exe() -> Path:
    """Resolve optional Audacity executable cleanly across Windows, macOS & Linux."""
    env_path = os.environ.get("AURA_AUDACITY_EXE", "").strip()
    if env_path:
        return Path(env_path)
    for name in ("audacity", "Audacity4", "Audacity"):
        found = shutil.which(name)
        if found:
            return Path(found)
    candidates = [
        Path(r"C:\dev\tools\audacity\bin\Audacity4.exe"),
        Path(r"C:\Program Files\Audacity\Audacity.exe"),
        Path(r"C:\Program Files (x86)\Audacity\Audacity.exe"),
        Path("/Applications/Audacity.app/Contents/MacOS/Audacity"),
        Path("/usr/bin/audacity"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


AUDACITY_EXE = _find_audacity_exe()

for _d in (WORK_DIR, INBOX_DIR, OUTBOX_DIR):
    _d.mkdir(parents=True, exist_ok=True)

HISTORY_FILE = WORK_DIR / "history_store.json"
STATE_LOCK = threading.Lock()
SESSION_HISTORY: list[dict[str, Any]] = []
JOB_REGISTRY: dict[str, dict[str, Any]] = {}


def _load_persistent_history() -> None:
    if not HISTORY_FILE.is_file():
        return
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        with STATE_LOCK:
            for item in data.get("history", []):
                fn = item.get("filename", "")
                if fn and (WORK_DIR / fn).is_file():
                    SESSION_HISTORY.append(item)
            for jid, job in data.get("jobs", {}).items():
                fn = job.get("output_filename", "")
                if fn and (WORK_DIR / fn).is_file():
                    JOB_REGISTRY[jid] = job
    except (OSError, json.JSONDecodeError):
        pass


def _save_persistent_history() -> None:
    with STATE_LOCK:
        try:
            payload = json.dumps(
                {"history": SESSION_HISTORY[:12], "jobs": dict(list(JOB_REGISTRY.items())[-20:])},
                indent=2,
            )
            tmp = HISTORY_FILE.with_suffix(".tmp")
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, HISTORY_FILE)
        except OSError:
            pass


_load_persistent_history()


def _has_video_stream(media_path: Path) -> bool:
    """Probe actual media streams via bundled FFmpeg so audio-only .webm files never crash video remux!"""
    try:
        proc = subprocess.run(
            [get_ffmpeg_exe(), "-hide_banner", "-i", str(media_path)],
            capture_output=True, text=True, check=False,
        )
        for line in proc.stderr.splitlines():
            if re.search(r"Stream\s+#\d+:\d+.*?Video:", line) and "attached pic" not in line.lower():
                return True
        return False
    except Exception:
        return False


def _natural_key_sort(item: tuple[str, Any]) -> tuple[str, int]:
    key = item[0]
    m = re.search(r"(\d+)$", key)
    if m:
        return (key[: m.start()], int(m.group(1)))
    return (key, -1)


def _resolve_sfx_path(sfx_id: str | None) -> Path | None:
    if not sfx_id or not sfx_id.strip():
        return None
    ensure_sfx_library()
    for item in SFX_CATALOG:
        if item.id == sfx_id.strip():
            p = SFX_DIR / item.filename
            return p if p.is_file() else None
    return None


def _safe_filename(name: str, fallback: str = "recording.webm") -> str:
    stem = Path(name).stem
    ext = Path(name).suffix
    clean_stem = "".join(c if c.isascii() and (c.isalnum() or c in "._-") else "_" for c in stem).strip("_")
    clean_ext = "".join(c if c.isascii() and (c.isalnum() or c == ".") else "" for c in ext)
    if not clean_stem:
        clean_stem = Path(fallback).stem
    if not clean_ext:
        clean_ext = Path(fallback).suffix
    return f"{clean_stem}{clean_ext}"


def _parse_bool(val: str | None) -> bool | None:
    if val is None or val == "" or val == "auto":
        return None
    return val.lower() == "true"


def _parse_float(val: str | None) -> float | None:
    if val is None or not val.strip():
        return None
    return float(val.strip())


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Minimal, reliable multipart/form-data parser for Python 3.14."""
    boundary_marker = "boundary="
    if boundary_marker not in content_type:
        raise ValueError("Missing multipart boundary.")
    boundary = content_type.split(boundary_marker, 1)[1].split(";", 1)[0].strip().strip('"').encode("utf-8")
    delimiter = b"--" + boundary

    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}

    for part in body.split(delimiter)[1:]:
        if part.startswith(b"--") or not part.strip():
            continue
        if part.startswith(b"\r\n"):
            part = part[2:]
        header_end = part.find(b"\r\n\r\n")
        if header_end == -1:
            continue
        raw_headers = part[:header_end].decode("utf-8", errors="replace")
        payload = part[header_end + 4 :]
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]

        field_name = ""
        filename = ""
        for line in raw_headers.split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                for token in line.split(";"):
                    token = token.strip()
                    if token.startswith('name="'):
                        field_name = token[6:-1]
                    elif token.startswith('filename="'):
                        filename = token[10:-1]
        if not field_name:
            continue
        if filename:
            key = field_name
            if key in files:
                idx = 1
                while f"{field_name}__{idx}" in files:
                    idx += 1
                key = f"{field_name}__{idx}"
            files[key] = (filename, payload)
        else:
            fields[field_name] = payload.decode("utf-8", errors="replace")

    return fields, files


class VoiceStudioHandler(BaseHTTPRequestHandler):
    """HTTP request handler for AURA Content Studio v17 UI & JSON API (with HTTP 206 streaming & HEAD)."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def _send_file(self, file_path: Path, *, download: bool = False, head_only: bool = False) -> None:
        if not file_path.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found."})
            return
        mime, _ = mimetypes.guess_type(str(file_path))
        content_type = mime or "application/octet-stream"
        file_size = file_path.stat().st_size

        start = 0
        end = max(0, file_size - 1)
        is_partial = False
        range_hdr = self.headers.get("Range", "").strip()
        if range_hdr.lower().startswith("bytes=") and file_size > 0:
            spec = range_hdr[6:].split(",", 1)[0].strip()
            if "-" in spec:
                s_str, e_str = spec.split("-", 1)
                try:
                    if not s_str and e_str:
                        suffix = int(e_str)
                        if suffix <= 0:
                            raise ValueError("Invalid suffix range")
                        start = max(0, file_size - suffix)
                        end = file_size - 1
                    else:
                        start = int(s_str)
                        end = int(e_str) if e_str else (file_size - 1)
                    if start < 0 or start >= file_size or end < start:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{file_size}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    end = min(end, file_size - 1)
                    is_partial = True
                except ValueError:
                    is_partial = False
                    start, end = 0, file_size - 1

        content_len = (end - start + 1) if file_size > 0 else 0
        try:
            self.send_response(HTTPStatus.PARTIAL_CONTENT if is_partial else HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(content_len))
            self.send_header("Accept-Ranges", "bytes")
            if is_partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{file_path.name}"')
            self.end_headers()
            if head_only or content_len == 0:
                return
            remaining = content_len
            chunk_sz = 65536
            with file_path.open("rb") as fh:
                fh.seek(start)
                while remaining > 0:
                    buf = fh.read(min(chunk_sz, remaining))
                    if not buf:
                        break
                    self.wfile.write(buf)
                    remaining -= len(buf)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def do_HEAD(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_file(WEB_DIR / "index.html", head_only=True)
            return
        if parsed.path.startswith("/api/files/"):
            rel = Path(unquote(parsed.path.removeprefix("/api/files/"))).name
            target = (WORK_DIR / rel).resolve()
            if target.parent != WORK_DIR.resolve():
                self.send_response(HTTPStatus.FORBIDDEN)
                self.end_headers()
                return
            self._send_file(target, head_only=True)
            return
        if parsed.path.startswith("/api/sfx/"):
            rel = Path(unquote(parsed.path.removeprefix("/api/sfx/"))).name
            ensure_sfx_library()
            target = (SFX_DIR / rel).resolve()
            if target.parent != SFX_DIR.resolve():
                self.send_response(HTTPStatus.FORBIDDEN)
                self.end_headers()
                return
            self._send_file(target, head_only=True)
            return
        if parsed.path == "/api/health":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            return
        self.send_response(HTTPStatus.NOT_FOUND)
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_file(WEB_DIR / "index.html")
            return
        if parsed.path == "/api/health":
            models = list_installed_models()
            ref_profs = load_reference_profiles()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "brand": "AURA Content Studio",
                    "version": "17.0-agentic-closed-loop",
                    "studios": ["voice", "teleprompter", "video", "thumbnails", "soundboard"],
                    "engine": "AURA Content Studio v17 (True Closed-Loop Multi-Agent Studio: Best-Pass Rollback + Creator-DNA Ultra Studio + Parallel Ultra Shootout + Video/Montage/Shorts Closed-Loop QC + WCAG 2.1 Thumbnail Critic + AR/EN Script Coach + Multimodal Director)",
                    "targets": list(PRESETS.keys()),
                    "audacity_available": AUDACITY_EXE.is_file(),
                    "ai_models": list(models.keys()),
                    "gtcrn_onnx_available": GTCRN_PATH.is_file(),
                    "silero_vad_available": is_silero_vad_available(),
                    "whisper_available": True,
                    "whisper_models": list_whisper_models(),
                    "creative_fx": list(CREATIVE_FX.keys()),
                    "reference_profiles": list(ref_profs.keys()),
                    "karaoke_styles": list(KARAOKE_STYLES.keys()),
                    "video_grades": list(VIDEO_COLOR_GRADES.keys()),
                    "montage_transitions": list(MONTAGE_TRANSITIONS.keys()),
                    "thumb_themes": list(THUMB_THEMES.keys()),
                    "thumb_fx": list(THUMB_FX_CATALOG.keys()),
                    "director_archetypes": list(DIRECTOR_ARCHETYPES.keys()),
                    "v15_features": [
                        "reference_tone_match", "surgical_debreath", "dynamic_resonance_tamer",
                        "analog_sheen", "perceptual_scorecard", "batch_season_master",
                        "auto_shorts_factory", "beat_synced_montage", "pip_cutaway",
                        "reactive_waveform_bar", "http_206_range",
                    ],
                    "v16_features": [
                        "ultra_recording_studio", "deplosive_transient_shield", "dynamic_sibilance_soothe",
                        "calibrated_resonance_tamer", "zero_vu_gain_staging", "serial_1176_la2a_comp",
                        "unity_4x_console_sheen", "oversampled_4x_true_peak_limiter", "eq_curve_10band",
                        "flagship_console_ui", "command_palette", "calibrated_dbfs_vu_meter",
                    ],
                    "v17_features": [
                        "best_pass_rollback", "creator_dna_ultra_studio", "parallel_ultra_shootout",
                        "video_closed_loop_qc", "thumbnail_wcag_critic", "arabic_multiline_fix",
                        "script_pacing_coach", "multimodal_director", "filler_fade_fix", "zero_desync_duet",
                    ],
                    "brand_kit": asdict(load_brand_kit()),
                    "learning": get_learning_summary(),
                    "creator_dna": get_creator_dna(),
                    "inbox_dir": str(INBOX_DIR),
                    "outbox_dir": str(OUTBOX_DIR),
                },
            )
            return
        if parsed.path == "/api/targets":
            self._send_json(HTTPStatus.OK, {"targets": [asdict(p) for p in PRESETS.values()]})
            return
        if parsed.path == "/api/models/status":
            models = list_installed_models()
            self._send_json(
                HTTPStatus.OK,
                {
                    "rnnoise": list(models.keys()),
                    "gtcrn_onnx": GTCRN_PATH.is_file(),
                    "silero_vad_v6": is_silero_vad_available(),
                    "whisper": list_whisper_models(),
                    "dual_neural_hybrid": GTCRN_PATH.is_file() and bool(models),
                },
            )
            return
        if parsed.path == "/api/director/dna":
            self._send_json(HTTPStatus.OK, {"creator_dna": get_creator_dna(), "archetypes": DIRECTOR_ARCHETYPES})
            return
        if parsed.path == "/api/guide":
            qs = parse_qs(parsed.query)
            preset_name = qs.get("preset", ["youtube"])[0]
            studio_name = qs.get("studio", ["voice"])[0]
            self._send_json(HTTPStatus.OK, get_dynamic_guide(preset_name, studio=studio_name))
            return
        if parsed.path == "/api/presets":
            self._send_json(
                HTTPStatus.OK,
                {
                    "presets": [asdict(p) for p in PRESETS.values()],
                    "tones": [asdict(t) for t in VOCAL_TONES.values()],
                    "creative_fx": [asdict(fx) for fx in CREATIVE_FX.values()],
                    "video_grades": VIDEO_COLOR_GRADES,
                    "montage_transitions": MONTAGE_TRANSITIONS,
                    "dynamic_zoom_modes": DYNAMIC_ZOOM_MODES,
                    "karaoke_styles": KARAOKE_STYLES,
                    "vad_profiles": VAD_PROFILES,
                    "thumb_themes": {k: {fk: fv for fk, fv in v.items() if isinstance(fv, (str, list, bool))} for k, v in THUMB_THEMES.items()},
                    "thumb_fx": THUMB_FX_CATALOG,
                    "sfx_categories": SFX_CATEGORY_GUIDES,
                    "director_archetypes": DIRECTOR_ARCHETYPES,
                    "studio_recipes": STUDIO_COACH_RECIPES,
                    "whisper_models": list_whisper_models(),
                    "reference_profiles": [asdict(p) for p in load_reference_profiles().values()],
                },
            )
            return
        if parsed.path == "/api/reference-profiles":
            profs = load_reference_profiles()
            self._send_json(HTTPStatus.OK, {"profiles": [asdict(p) for p in profs.values()]})
            return
        if parsed.path == "/api/profiles":
            profs = load_profiles()
            self._send_json(HTTPStatus.OK, {"profiles": [asdict(p) for p in profs.values()]})
            return
        if parsed.path == "/api/scripts":
            docs = load_scripts()
            self._send_json(
                HTTPStatus.OK,
                {"scripts": [asdict(d) for d in docs], "templates": SCRIPT_TEMPLATES},
            )
            return
        if parsed.path == "/api/brand-kit":
            self._send_json(HTTPStatus.OK, {"brand_kit": asdict(load_brand_kit())})
            return
        if parsed.path == "/api/sfx":
            self._send_json(HTTPStatus.OK, {"sfx": ensure_sfx_library()})
            return
        if parsed.path.startswith("/api/sfx/"):
            rel = Path(unquote(parsed.path.removeprefix("/api/sfx/"))).name
            ensure_sfx_library()
            target = (SFX_DIR / rel).resolve()
            if target.parent != SFX_DIR.resolve():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid SFX path."})
                return
            qs = parse_qs(parsed.query)
            self._send_file(target, download=qs.get("download", ["0"])[0] == "1")
            return
        if parsed.path == "/api/history":
            with STATE_LOCK:
                hist = list(SESSION_HISTORY[:12])
            self._send_json(HTTPStatus.OK, {"history": hist})
            return
        if parsed.path.startswith("/api/job/"):
            job_id = Path(unquote(parsed.path.removeprefix("/api/job/"))).name
            with STATE_LOCK:
                job = JOB_REGISTRY.get(job_id)
            if not job:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Job not found in current session."})
                return
            self._send_json(HTTPStatus.OK, job)
            return
        if parsed.path == "/api/workspace/stats":
            count = 0
            total_bytes = 0
            for p in WORK_DIR.iterdir():
                try:
                    if p.is_file():
                        total_bytes += p.stat().st_size
                        count += 1
                except (FileNotFoundError, PermissionError, OSError):
                    continue
            self._send_json(
                HTTPStatus.OK,
                {"file_count": count, "total_mb": round(total_bytes / (1024 * 1024), 2)},
            )
            return
        if parsed.path.startswith("/api/certificate/"):
            job_id = Path(unquote(parsed.path.removeprefix("/api/certificate/"))).name
            with STATE_LOCK:
                job = JOB_REGISTRY.get(job_id)
            if not job:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Job certificate not found in current session."})
                return
            cert_html = generate_qc_certificate_html(job).encode("utf-8")
            try:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(cert_html)))
                self.send_header("Content-Disposition", f'attachment; filename="AURA_QC_{job_id}.html"')
                self.end_headers()
                self.wfile.write(cert_html)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            return
        if parsed.path.startswith("/api/files/"):
            rel = Path(unquote(parsed.path.removeprefix("/api/files/"))).name
            target = (WORK_DIR / rel).resolve()
            if target.parent != WORK_DIR.resolve():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid file path."})
                return
            qs = parse_qs(parsed.query)
            download = qs.get("download", ["0"])[0] == "1"
            self._send_file(target, download=download)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/reference-profiles/"):
            name = unquote(parsed.path.removeprefix("/api/reference-profiles/"))
            deleted = delete_reference_profile(name)
            self._send_json(HTTPStatus.OK, {"deleted": deleted, "name": name})
            return
        if parsed.path.startswith("/api/profiles/"):
            name = unquote(parsed.path.removeprefix("/api/profiles/"))
            deleted = delete_profile(name)
            self._send_json(HTTPStatus.OK, {"deleted": deleted, "name": name})
            return
        if parsed.path.startswith("/api/scripts/"):
            sid = unquote(parsed.path.removeprefix("/api/scripts/"))
            deleted = delete_script(sid)
            self._send_json(HTTPStatus.OK, {"deleted": deleted, "id": sid})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b""

        try:
            if parsed.path == "/api/process":
                self._handle_process(body)
                return
            if parsed.path in ("/api/advise", "/api/advice"):
                self._handle_advise(body)
                return
            if parsed.path == "/api/director/plan":
                self._handle_director_plan(body)
                return
            if parsed.path == "/api/director/learning/reset":
                self._send_json(HTTPStatus.OK, reset_learning_store())
                return
            if parsed.path == "/api/models/whisper/download":
                data = json.loads(body.decode("utf-8")) if body else {}
                st = start_whisper_download(str(data.get("model_size", "small")))
                self._send_json(HTTPStatus.OK, {"download": st, "whisper_models": list_whisper_models()})
                return
            if parsed.path == "/api/analyze/beats":
                self._handle_analyze_beats(body)
                return
            if parsed.path == "/api/analyze/vad":
                self._handle_analyze_vad(body)
                return
            if parsed.path == "/api/montage":
                self._handle_montage(body)
                return
            if parsed.path == "/api/shorts-factory":
                self._handle_shorts_factory(body)
                return
            if parsed.path == "/api/reference-profiles":
                self._handle_save_reference_profile(body)
                return
            if parsed.path == "/api/tone-match":
                self._handle_tone_match(body)
                return
            if parsed.path == "/api/batch-season":
                self._handle_batch_season(body)
                return
            if parsed.path == "/api/agent-master":
                self._handle_agent_master(body)
                return
            if parsed.path == "/api/agent-shootout":
                self._handle_agent_shootout(body)
                return
            if parsed.path == "/api/feedback":
                self._handle_feedback(body)
                return
            if parsed.path == "/api/creator-pack":
                self._handle_creator_pack(body)
                return
            if parsed.path == "/api/clean-fillers":
                self._handle_clean_fillers(body)
                return
            if parsed.path == "/api/viral-clips":
                self._handle_viral_clips(body)
                return
            if parsed.path == "/api/extract-clip":
                self._handle_extract_clip(body)
                return
            if parsed.path == "/api/multi-export":
                self._handle_multi_export(body)
                return
            if parsed.path == "/api/stitch-episode":
                self._handle_stitch_episode(body)
                return
            if parsed.path == "/api/workspace/cleanup":
                self._handle_workspace_cleanup()
                return
            if parsed.path == "/api/scripts":
                self._handle_save_script(body)
                return
            if parsed.path == "/api/scripts/analyze":
                self._handle_analyze_script(body)
                return
            if parsed.path == "/api/thumbnail":
                self._handle_thumbnail(body)
                return
            if parsed.path == "/api/video-studio":
                self._handle_video_studio(body)
                return
            if parsed.path == "/api/brand-kit":
                self._handle_save_brand_kit(body)
                return
            if parsed.path == "/api/podcast-duet":
                self._handle_podcast_duet(body)
                return
            if parsed.path == "/api/transcribe":
                self._handle_transcribe(body)
                return
            if parsed.path == "/api/audiogram":
                self._handle_audiogram(body)
                return
            if parsed.path == "/api/calibrate":
                self._handle_calibrate(body)
                return
            if parsed.path == "/api/process-inbox":
                self._handle_process_inbox(body)
                return
            if parsed.path == "/api/open-audacity":
                self._handle_open_audacity(body)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def _resolve_workspace_file(self, filename: str) -> Path:
        target = (WORK_DIR / Path(filename).name).resolve()
        if not target.is_file() or target.parent != WORK_DIR.resolve():
            raise FileNotFoundError(f"Workspace file not found: {filename}")
        return target

    def _handle_advise(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        fields, files = _parse_multipart(ctype, body)
        if "audio" not in files:
            raise ValueError("Upload or record audio to diagnose.")
        preset_name = fields.get("preset", "youtube")
        orig_name, raw_bytes = files["audio"]
        sample_path = WORK_DIR / f"adv_{uuid.uuid4().hex[:6]}_{_safe_filename(orig_name)}"
        sample_path.write_bytes(raw_bytes)
        try:
            advice = diagnose_and_advise(sample_path, preset_name)
        finally:
            sample_path.unlink(missing_ok=True)
        self._send_json(HTTPStatus.OK, {"advice": asdict(advice)})

    def _handle_agent_master(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        fields, files = _parse_multipart(ctype, body)
        if "audio" not in files:
            raise ValueError("No audio file uploaded for Agentic Auto-Master.")

        preset_name = fields.get("preset", "youtube")
        preset = get_preset(preset_name)
        job_id = uuid.uuid4().hex[:8]
        orig_name, raw_bytes = files["audio"]
        orig_ext = Path(orig_name).suffix.lower()
        in_path = WORK_DIR / f"{job_id}_in_{_safe_filename(orig_name)}"
        in_path.write_bytes(raw_bytes)

        remux_video = (
            fields.get("remux_video", "false").lower() == "true"
            and orig_ext in VIDEO_EXTENSIONS
            and not orig_name.lower().startswith(("mic_recording_", "teleprompter_take_"))
            and _has_video_stream(in_path)
        )
        music_path: Path | None = None
        music_is_temp = False
        if "music" in files and files["music"][1]:
            m_name, m_bytes = files["music"]
            music_path = WORK_DIR / f"{job_id}_music_{_safe_filename(m_name, 'music.mp3')}"
            music_path.write_bytes(m_bytes)
            music_is_temp = True
        elif fields.get("music_sfx_id"):
            music_path = _resolve_sfx_path(fields.get("music_sfx_id"))

        out_ext = fields.get("format", preset.default_format).strip().lower()
        if out_ext not in ("wav", "mp3", "flac", "m4a"):
            out_ext = preset.default_format

        ai_mix_raw = fields.get("ai_mix", "").strip()
        ai_mix = float(ai_mix_raw) / 100.0 if ai_mix_raw else None
        respect_user = fields.get("respect_user_engine", "false").lower() == "true"
        quality_tier = fields.get("quality_tier", "").strip().lower()
        ultra_studio = (_parse_bool(fields.get("ultra_studio")) is not False) and (quality_tier != "fast")
        max_iters = 1 if quality_tier == "fast" else 3
        trim_start_val = _parse_float(fields.get("trim_start"))
        trim_end_val = _parse_float(fields.get("trim_end"))

        overrides = ProcessingOptions(
            denoise_mode=fields.get("denoise_mode", "ai").strip() or "ai",
            ai_mix=ai_mix,
            tone=fields.get("tone", "").strip() or None,
            creative_fx=fields.get("creative_fx", "none").strip() or "none",
            pitch_semitones=_parse_float(fields.get("pitch_semitones")) or 0.0,
            speed=1.0 if remux_video else (_parse_float(fields.get("speed")) or 1.0),
            repair=_parse_bool(fields.get("repair")),
            dereverb=_parse_bool(fields.get("dereverb")),
            debreath=bool(_parse_bool(fields.get("debreath"))),
            deplosive=bool(_parse_bool(fields.get("deplosive"))) if fields.get("deplosive") else ultra_studio,
            dynamic_resonance_tamer=(_parse_bool(fields.get("dynamic_resonance_tamer")) is not False),
            dynamic_deess=(_parse_bool(fields.get("dynamic_deess")) is not False) if fields.get("dynamic_deess") else ultra_studio,
            serial_studio_comp=(_parse_bool(fields.get("serial_studio_comp")) is not False) if fields.get("serial_studio_comp") else ultra_studio,
            ultra_studio=ultra_studio,
            analog_sheen=fields.get("analog_sheen", "subtle").strip().lower() or "subtle",
            reference_profile=fields.get("reference_profile", "").strip() or None,
            reference_match_strength=_parse_float(fields.get("reference_match_strength")) or 0.85,
            multiband=_parse_bool(fields.get("multiband")),
            trim_silence=False if remux_video else _parse_bool(fields.get("trim_silence")),
            trim_start=trim_start_val,
            trim_end=trim_end_val,
        )

        # Stage 1: Full Super-Quality Multi-Agent Mastering Council on voice track
        if remux_video or music_path is not None:
            voice_out = WORK_DIR / _safe_filename(f"{job_id}_agent_voice.wav")
        else:
            voice_out = WORK_DIR / _safe_filename(f"{job_id}_{Path(orig_name).stem}_{preset.name}_aura.{out_ext}")

        temp_to_clean: list[Path] = []
        if music_is_temp and music_path is not None:
            temp_to_clean.append(music_path)

        try:
            ares = run_agentic_master(
                in_path,
                preset,
                voice_out,
                user_overrides=overrides,
                respect_user_engine=respect_user,
                ultra_studio=ultra_studio,
                max_iterations=max_iters,
            )
            res = ares.final_result
            stages_applied = list(res.stages_applied)
            trace = list(ares.reasoning_trace)
            final_path = voice_out
            final_after = res.after
            final_qc = res.qc_checks
            is_video_out = False

            # Stage 2: Optional Auto-Ducked Background Music Mix (skip_voice_chain=True -> ZERO double EQ!)
            if music_path is not None:
                temp_to_clean.append(voice_out)
                mix_ext = "wav" if remux_video else out_ext
                mix_out = WORK_DIR / _safe_filename(f"{job_id}_{Path(orig_name).stem}_{preset.name}_aura_mix.{mix_ext}")
                after_mix, _mix_eng, _mix_stages = mix_voice_with_music(
                    voice_out,
                    music_path,
                    mix_out,
                    preset,
                    options=ProcessingOptions(denoise_mode="off", repair=False, dereverb=False, multiband=False, trim_silence=False),
                    music_volume_db=float(fields.get("music_volume_db", "-18.0") or -18.0),
                    skip_voice_chain=True,
                )
                final_path = mix_out
                final_after = after_mix
                final_qc = check_compliance(after_mix, preset)
                stages_applied.append("Auto-Ducked Background Music Mix")
                trace.append(f"[Agent 4 · Music Mixer] Sidechain-ducked background bed cleanly -> {after_mix.integrated_lufs:.1f} LUFS.")

            # Stage 3: Optional Lossless Video Remux (-c:v copy) with matching trim_args!
            if remux_video:
                temp_to_clean.append(final_path)
                vid_out = WORK_DIR / _safe_filename(f"{job_id}_{Path(orig_name).stem}_{preset.name}_aura.mp4")
                ffmpeg = get_ffmpeg_exe()
                trim_args: list[str] = []
                if trim_start_val is not None and trim_start_val > 0.0:
                    trim_args.extend(["-ss", f"{trim_start_val:.3f}"])
                if trim_end_val is not None and trim_end_val > (trim_start_val or 0.0):
                    trim_args.extend(["-to", f"{trim_end_val:.3f}"])
                rproc = subprocess.run(
                    [
                        ffmpeg, "-hide_banner", "-y",
                        *trim_args, "-i", str(in_path), "-i", str(final_path),
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "copy", "-movflags", "+faststart",
                        "-c:a", "aac", "-b:a", "256k", "-ar", str(preset.sample_rate),
                        "-shortest", str(vid_out),
                    ],
                    capture_output=True, text=True, check=False,
                )
                if rproc.returncode != 0:
                    raise RuntimeError(f"Agentic lossless video remux failed:\n{rproc.stderr[-600:]}")
                final_path = vid_out
                final_after = analyze_audio(vid_out)
                final_qc = check_compliance(final_after, preset)
                is_video_out = True
                stages_applied.append("Lossless Video Remux (-c:v copy)")
                trace.append(f"[Agent 4 · Video Remux] Losslessly remuxed mastered 256k AAC audio into {vid_out.name}.")
        finally:
            for tp in temp_to_clean:
                if tp != final_path:
                    tp.unlink(missing_ok=True)

        segments = detect_speech_segments(final_path)
        labels_path = WORK_DIR / _safe_filename(f"{job_id}_{Path(orig_name).stem}_labels.txt", f"{job_id}_labels.txt")
        labels_path.write_text(format_audacity_labels(segments), encoding="utf-8")
        yt_chapters = format_youtube_chapters(segments)

        payload = {
            "job_id": job_id,
            "preset": preset.name,
            "is_video": is_video_out,
            "agentic": True,
            "ultra_studio": ares.ultra_studio,
            "quality_tier": quality_tier or ("ultra" if ares.ultra_studio else "pro"),
            "plosives_tamed": ares.plosives_tamed,
            "breaths_attenuated": ares.breaths_attenuated,
            "iterations": ares.iterations,
            "best_pass_selected": ares.best_pass_selected,
            "rolled_back": ares.rolled_back,
            "all_qc_passed": all(c.passed for c in final_qc),
            "master_quality_score": ares.master_quality_score,
            "snr_improvement_db": ares.snr_improvement_db,
            "after_spectral": asdict(ares.after_spectral) if ares.after_spectral else None,
            "perceptual_comparison": asdict(ares.perceptual_comparison) if ares.perceptual_comparison else None,
            "final_options": asdict(ares.final_options) if ares.final_options else None,
            "reasoning_trace": trace,
            "advice": asdict(ares.advice),
            "engine_used": res.engine_used,
            "stages_applied": stages_applied,
            "input_url": f"/api/files/{in_path.name}",
            "output_url": f"/api/files/{final_path.name}",
            "download_url": f"/api/files/{final_path.name}?download=1",
            "labels_download_url": f"/api/files/{labels_path.name}?download=1",
            "certificate_url": f"/api/certificate/{job_id}",
            "youtube_chapters": yt_chapters,
            "segment_count": len(segments),
            "output_filename": final_path.name,
            "output_path": str(final_path),
            "before": asdict(res.before),
            "after": asdict(final_after),
            "qc": [asdict(c) for c in final_qc],
        }
        with STATE_LOCK:
            JOB_REGISTRY[job_id] = payload
            SESSION_HISTORY.insert(
                0,
                {
                    "job_id": job_id,
                    "filename": final_path.name,
                    "preset": preset.name,
                    "lufs": round(final_after.integrated_lufs, 1),
                    "true_peak": round(final_after.true_peak_dbtp, 2),
                    "download_url": payload["download_url"],
                    "labels_download_url": payload["labels_download_url"],
                    "certificate_url": payload["certificate_url"],
                    "is_video": is_video_out,
                },
            )
            del SESSION_HISTORY[12:]
        _save_persistent_history()
        self._send_json(HTTPStatus.OK, payload)

    def _handle_agent_shootout(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        fields, files = _parse_multipart(ctype, body)
        if "audio" not in files:
            raise ValueError("Upload or record audio to run a 3-Way AI Shootout.")
        preset = get_preset(fields.get("preset", "youtube"))
        job_id = uuid.uuid4().hex[:8]
        orig_name, raw_bytes = files["audio"]
        in_path = WORK_DIR / f"{job_id}_in_{_safe_filename(orig_name)}"
        in_path.write_bytes(raw_bytes)

        ultra_studio = (_parse_bool(fields.get("ultra_studio")) is not False)
        sres = run_agentic_shootout(in_path, preset, WORK_DIR, job_id, ultra_studio=ultra_studio)
        out_variants = []
        for v in sres.variants:
            out_p = Path(v.result.output_path)
            vid_job_id = f"{job_id}_{v.variant_id}"
            segs = detect_speech_segments(out_p)
            lbl_p = WORK_DIR / f"{vid_job_id}_labels.txt"
            lbl_p.write_text(format_audacity_labels(segs), encoding="utf-8")
            yt_ch = format_youtube_chapters(segs)
            perc_dict = asdict(v.perceptual_comparison) if v.perceptual_comparison else None

            full_job = {
                "job_id": vid_job_id,
                "preset": preset.name,
                "is_video": False,
                "agentic": True,
                "ultra_studio": v.ultra_studio,
                "all_qc_passed": v.all_qc_passed,
                "master_quality_score": v.master_quality_score,
                "plosives_tamed": v.plosives_tamed,
                "breaths_attenuated": v.breaths_attenuated,
                "perceptual_comparison": perc_dict,
                "engine_used": v.result.engine_used,
                "stages_applied": v.result.stages_applied,
                "input_url": f"/api/files/{in_path.name}",
                "output_url": f"/api/files/{out_p.name}",
                "download_url": f"/api/files/{out_p.name}?download=1",
                "labels_download_url": f"/api/files/{lbl_p.name}?download=1",
                "certificate_url": f"/api/certificate/{vid_job_id}",
                "youtube_chapters": yt_ch,
                "segment_count": len(segs),
                "output_filename": out_p.name,
                "output_path": str(out_p),
                "before": asdict(v.result.before),
                "after": asdict(v.result.after),
                "qc": [asdict(c) for c in v.result.qc_checks],
            }
            with STATE_LOCK:
                JOB_REGISTRY[vid_job_id] = full_job
            out_variants.append(
                {
                    "variant_id": v.variant_id,
                    "job_id": vid_job_id,
                    "label": v.label,
                    "tagline": v.tagline,
                    "tone": v.tone,
                    "denoise_mode": v.denoise_mode,
                    "ai_mix_pct": v.ai_mix_pct,
                    "recommended": v.variant_id == sres.recommended_id,
                    "ultra_studio": v.ultra_studio,
                    "all_qc_passed": v.all_qc_passed,
                    "master_quality_score": v.master_quality_score,
                    "plosives_tamed": v.plosives_tamed,
                    "breaths_attenuated": v.breaths_attenuated,
                    "perceptual_comparison": perc_dict,
                    "output_url": full_job["output_url"],
                    "download_url": full_job["download_url"],
                    "lufs": round(v.result.after.integrated_lufs, 1),
                    "true_peak": round(v.result.after.true_peak_dbtp, 2),
                    "noise_floor": round(v.result.after.noise_floor_db, 1),
                    "engine_used": v.result.engine_used,
                }
            )

        _save_persistent_history()
        self._send_json(
            HTTPStatus.OK,
            {
                "job_id": job_id,
                "preset": preset.name,
                "recommended_id": sres.recommended_id,
                "advice": asdict(sres.advice),
                "variants": out_variants,
            },
        )

    def _handle_feedback(self, body: bytes) -> None:
        data = json.loads(body.decode("utf-8")) if body else {}
        studio = str(data.get("studio", "voice")).strip().lower()
        rating = int(data.get("rating", 1))
        note = str(data.get("note", ""))
        preset = str(data.get("preset", "youtube"))
        archetype = str(data.get("archetype", "youtube_pro"))
        adjust_reason = str(data.get("adjust_reason", ""))

        # Always keep voice legacy preferences updated when Voice Studio feedback arrives
        if studio == "voice":
            record_feedback(
                preset=preset,
                tone=str(data.get("tone", "crisp_youtube")),
                denoise_mode=str(data.get("denoise_mode", "ai")),
                ai_mix=float(data.get("ai_mix", 82)) / (100.0 if float(data.get("ai_mix", 82)) > 1.0 else 1.0),
                rating=rating,
                note=note,
            )

        settings = dict(data.get("settings") or {})
        for k in (
            "tone", "creative_fx", "denoise_mode", "ai_mix", "reference_profile", "analog_sheen",
            "quality_tier", "ultra_studio", "whisper_model", "caption_style", "color_grade",
            "dynamic_zoom", "transition", "theme", "intro_sfx", "bed_sfx",
        ):
            if k in data and k not in settings:
                settings[k] = data[k]

        cs_summary = record_cross_studio_feedback(
            studio=studio,
            archetype=archetype,
            preset=preset,
            settings=settings,
            rating=rating,
            adjust_reason=adjust_reason,
            note=note,
        )
        self._send_json(
            HTTPStatus.OK,
            {
                "learning": {
                    **get_learning_summary(),
                    "dna_traits": cs_summary["dna_traits"],
                    "learned_message": cs_summary["learned_message"],
                },
                "dna_traits": cs_summary["dna_traits"],
                "learned_message": cs_summary["learned_message"],
            },
        )

    def _handle_creator_pack(self, body: bytes) -> None:
        data = json.loads(body.decode("utf-8")) if body else {}
        pack = build_creator_pack(
            title=data.get("title", "New Episode"),
            preset=data.get("preset", "youtube"),
            transcript=data.get("transcript", ""),
            chapters=data.get("chapters", ""),
            metrics=data.get("metrics", {}),
        )
        self._send_json(HTTPStatus.OK, {"pack": pack})

    def _handle_clean_fillers(self, body: bytes) -> None:
        data = json.loads(body.decode("utf-8")) if body else {}
        filename = data.get("filename", "")
        if not filename:
            raise ValueError("Missing filename for filler-word removal.")
        target = self._resolve_workspace_file(filename)
        out_name = _safe_filename(f"{target.stem}_nofillers{target.suffix}")
        out_path = WORK_DIR / out_name
        res = remove_fillers(
            target,
            out_path,
            model_size=data.get("model_size", "tiny"),
            language=data.get("language", "auto"),
        )
        self._send_json(
            HTTPStatus.OK,
            {
                "fillers_found": [asdict(h) for h in res.fillers_found],
                "fillers_removed": res.fillers_removed,
                "time_saved_sec": res.time_saved_sec,
                "filename": out_path.name,
                "output_url": f"/api/files/{out_path.name}",
                "download_url": f"/api/files/{out_path.name}?download=1",
            },
        )

    def _handle_viral_clips(self, body: bytes) -> None:
        data = json.loads(body.decode("utf-8")) if body else {}
        filename = data.get("filename", "")
        if not filename:
            raise ValueError("Missing filename for viral clip discovery.")
        target = self._resolve_workspace_file(filename)
        clips = find_viral_clips(
            target,
            model_size=data.get("model_size", "tiny"),
            language=data.get("language", "auto"),
        )
        self._send_json(HTTPStatus.OK, {"clips": [asdict(c) for c in clips]})

    def _handle_extract_clip(self, body: bytes) -> None:
        data = json.loads(body.decode("utf-8")) if body else {}
        filename = data.get("filename", "")
        if not filename:
            raise ValueError("Missing filename.")
        target = self._resolve_workspace_file(filename)
        start_sec = float(data.get("start_sec", 0.0))
        end_sec = float(data.get("end_sec", 15.0))
        rank = int(data.get("rank", 1))
        out_name = _safe_filename(f"{target.stem}_viral_clip{rank}.mp3")
        out_path = WORK_DIR / out_name
        extract_clip(target, start_sec, end_sec, out_path)
        self._send_json(
            HTTPStatus.OK,
            {
                "filename": out_path.name,
                "output_url": f"/api/files/{out_path.name}",
                "download_url": f"/api/files/{out_path.name}?download=1",
            },
        )

    def _handle_multi_export(self, body: bytes) -> None:
        data = json.loads(body.decode("utf-8")) if body else {}
        filename = data.get("filename", "")
        if not filename:
            raise ValueError("Missing filename for multi-platform bundle.")
        target = self._resolve_workspace_file(filename)
        title = data.get("title", "AURA Episode")
        targets = data.get("targets") or ["youtube", "podcast", "shorts_reels"]
        zip_name = _safe_filename(f"{target.stem}_multi_platform_bundle.zip")
        zip_path = WORK_DIR / zip_name
        build_multi_platform_bundle(target, zip_path, title=title, targets=targets)
        self._send_json(
            HTTPStatus.OK,
            {
                "filename": zip_path.name,
                "download_url": f"/api/files/{zip_path.name}?download=1",
                "targets": targets,
            },
        )

    def _handle_transcribe(self, body: bytes) -> None:
        data = json.loads(body.decode("utf-8")) if body else {}
        filename = data.get("filename", "")
        if not filename:
            raise ValueError("Missing filename for transcription.")
        target = self._resolve_workspace_file(filename)
        model_size = data.get("model_size", "tiny")
        language = data.get("language", "auto")

        res = transcribe_audio(target, model_size=model_size, language=language)
        stem = target.stem
        srt_path = WORK_DIR / f"{stem}.srt"
        vtt_path = WORK_DIR / f"{stem}.vtt"
        srt_path.write_text(res.srt, encoding="utf-8")
        vtt_path.write_text(res.vtt, encoding="utf-8")

        self._send_json(
            HTTPStatus.OK,
            {
                "language": res.language,
                "confidence": res.language_probability,
                "text": res.text,
                "srt": res.srt,
                "srt_filename": srt_path.name,
                "srt_download_url": f"/api/files/{srt_path.name}?download=1",
                "vtt_download_url": f"/api/files/{vtt_path.name}?download=1",
                "segment_count": len(res.segments),
                "segments": [asdict(s) for s in res.segments],
            },
        )

    def _handle_audiogram(self, body: bytes) -> None:
        data = json.loads(body.decode("utf-8")) if body else {}
        filename = data.get("filename", "")
        if not filename:
            raise ValueError("Missing mastered audio filename for audiogram.")
        target = self._resolve_workspace_file(filename)

        aspect = data.get("aspect", "shorts")
        style = data.get("style", "waveform")
        theme = data.get("theme", "cyber_indigo")
        title = data.get("title", "Voice Studio Master")
        subtitle = data.get("subtitle", "Studio AI · Broadcast Mastering")
        burn_subs = bool(data.get("burn_subtitles", False))

        srt_path: Path | None = None
        if burn_subs:
            candidate = WORK_DIR / f"{target.stem}.srt"
            if candidate.is_file():
                srt_path = candidate
            else:
                tr = transcribe_audio(target, model_size="tiny")
                candidate.write_text(tr.srt, encoding="utf-8")
                srt_path = candidate

        out_name = _safe_filename(f"{target.stem}_audiogram_{aspect}.mp4")
        out_path = WORK_DIR / out_name
        res = create_audiogram(
            target,
            out_path,
            title=title,
            subtitle=subtitle,
            aspect=aspect,
            style=style,
            theme=theme,
            srt_path=srt_path,
        )
        self._send_json(
            HTTPStatus.OK,
            {
                "video_url": f"/api/files/{out_path.name}",
                "download_url": f"/api/files/{out_path.name}?download=1",
                "filename": out_path.name,
                "width": res.width,
                "height": res.height,
                "burned_subtitles": res.burned_subtitles,
            },
        )

    def _handle_calibrate(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        fields, files = _parse_multipart(ctype, body)
        if "audio" not in files:
            raise ValueError("Upload or record a voice sample to calibrate.")
        name = fields.get("name", "My Voice").strip() or "My Voice"
        orig_name, raw_bytes = files["audio"]
        sample_path = WORK_DIR / f"cal_{uuid.uuid4().hex[:6]}_{_safe_filename(orig_name)}"
        sample_path.write_bytes(raw_bytes)
        try:
            profile = calibrate_profile(sample_path, name)
        finally:
            sample_path.unlink(missing_ok=True)
        self._send_json(HTTPStatus.OK, {"profile": asdict(profile)})

    def _handle_process_inbox(self, body: bytes) -> None:
        data = json.loads(body.decode("utf-8")) if body else {}
        preset = get_preset(data.get("preset", "youtube"))
        results = watch_folder_once(INBOX_DIR, OUTBOX_DIR, preset)
        summary = [
            {
                "output": getattr(r, "output_video", getattr(r, "output_path", "")),
                "lufs": round(r.after.integrated_lufs, 1),
                "true_peak": round(r.after.true_peak_dbtp, 2),
            }
            for r in results
        ]
        self._send_json(
            HTTPStatus.OK,
            {
                "processed_count": len(summary),
                "inbox_dir": str(INBOX_DIR),
                "outbox_dir": str(OUTBOX_DIR),
                "items": summary,
            },
        )

    def _handle_process(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        fields, files = _parse_multipart(ctype, body)

        if "audio" not in files:
            raise ValueError("No audio or video file uploaded.")

        preset_name = fields.get("preset", "youtube")
        preset = get_preset(preset_name)

        job_id = uuid.uuid4().hex[:8]
        orig_name, raw_bytes = files["audio"]
        orig_ext = Path(orig_name).suffix.lower()
        safe_in = f"{job_id}_in_{_safe_filename(orig_name)}"
        in_path = WORK_DIR / safe_in
        in_path.write_bytes(raw_bytes)

        ai_mix_raw = fields.get("ai_mix", "").strip()
        ai_mix = float(ai_mix_raw) / 100.0 if ai_mix_raw else None
        denoise_nr = _parse_float(fields.get("denoise_nr"))
        tone = fields.get("tone", "").strip() or None
        creative_fx = fields.get("creative_fx", "none").strip() or "none"
        pitch = _parse_float(fields.get("pitch_semitones")) or 0.0
        speed = _parse_float(fields.get("speed")) or 1.0

        manual_ultra = bool(_parse_bool(fields.get("ultra_studio")))
        options = ProcessingOptions(
            denoise_mode=fields.get("denoise_mode", "ai").strip().lower(),
            ai_mix=ai_mix,
            denoise_nr=denoise_nr,
            tone=tone,
            creative_fx=creative_fx,
            pitch_semitones=pitch,
            speed=speed,
            repair=_parse_bool(fields.get("repair")),
            dereverb=_parse_bool(fields.get("dereverb")),
            debreath=bool(_parse_bool(fields.get("debreath"))),
            deplosive=bool(_parse_bool(fields.get("deplosive"))) if fields.get("deplosive") else manual_ultra,
            dynamic_resonance_tamer=(_parse_bool(fields.get("dynamic_resonance_tamer")) is not False),
            dynamic_deess=bool(_parse_bool(fields.get("dynamic_deess"))) if fields.get("dynamic_deess") else manual_ultra,
            serial_studio_comp=bool(_parse_bool(fields.get("serial_studio_comp"))) if fields.get("serial_studio_comp") else manual_ultra,
            ultra_studio=manual_ultra,
            analog_sheen=fields.get("analog_sheen", "subtle").strip().lower() or "subtle",
            reference_profile=fields.get("reference_profile", "").strip() or None,
            reference_match_strength=_parse_float(fields.get("reference_match_strength")) or 0.85,
            multiband=_parse_bool(fields.get("multiband")),
            trim_silence=_parse_bool(fields.get("trim_silence")),
            trim_start=_parse_float(fields.get("trim_start")),
            trim_end=_parse_float(fields.get("trim_end")),
        )

        remux_video = (
            fields.get("remux_video", "false").lower() == "true"
            and orig_ext in VIDEO_EXTENSIONS
            and not orig_name.lower().startswith(("mic_recording_", "teleprompter_take_"))
            and _has_video_stream(in_path)
        )
        is_video_out = False
        plosives_tamed = 0
        breaths_attenuated = 0

        if remux_video:
            out_name = _safe_filename(f"{job_id}_{Path(orig_name).stem}_{preset.name}_mastered.mp4")
            out_path = WORK_DIR / out_name
            vres = remux_video_with_mastered_audio(in_path, preset, out_path, options=options)
            before = vres.before
            after = vres.after
            engine_used = vres.engine_used
            stages = vres.stages_applied
            qc = [asdict(c) for c in vres.qc_checks]
            is_video_out = True
        else:
            out_ext = fields.get("format", preset.default_format).strip().lower()
            if out_ext not in ("wav", "mp3", "flac", "m4a"):
                out_ext = preset.default_format
            out_name = _safe_filename(f"{job_id}_{Path(orig_name).stem}_{preset.name}.{out_ext}")
            out_path = WORK_DIR / out_name

            music_path: Path | None = None
            music_is_temp = False
            if "music" in files and files["music"][1]:
                music_name, music_bytes = files["music"]
                music_path = WORK_DIR / f"{job_id}_music_{_safe_filename(music_name, 'music.mp3')}"
                music_path.write_bytes(music_bytes)
                music_is_temp = True
            elif fields.get("music_sfx_id"):
                music_path = _resolve_sfx_path(fields.get("music_sfx_id"))

            if music_path is not None:
                try:
                    music_db = float(fields.get("music_volume_db") or fields.get("music_db") or "-18")
                    before = analyze_audio(in_path)
                    after, engine_used, stages = mix_voice_with_music(
                        in_path, music_path, out_path, preset, options=options, music_volume_db=music_db
                    )
                    qc_objs = check_compliance(after, preset)
                    qc = [asdict(c) for c in qc_objs]
                finally:
                    if music_is_temp:
                        music_path.unlink(missing_ok=True)
            else:
                res = process_voice(in_path, preset, out_path, options=options)
                before = res.before
                after = res.after
                engine_used = res.engine_used
                stages = res.stages_applied
                qc_objs = res.qc_checks
                qc = [asdict(c) for c in qc_objs]
                plosives_tamed = res.plosives_tamed
                breaths_attenuated = res.breaths_attenuated

        all_qc_ok = all(bool(c.get("passed", True)) for c in qc)
        perceptual_dict: dict[str, Any] | None = None
        after_spec_dict: dict[str, Any] | None = None
        master_score = 92 if all_qc_ok else 76
        try:
            after_spec = analyze_spectral_profile(out_path)
            after_spec_dict = asdict(after_spec)
            perc = compare_loudness_matched(in_path, out_path, target_profile=options.reference_profile)
            perceptual_dict = asdict(perc)
            # Compute honest master quality score matching agentic council scale
            failed_n = sum(1 for c in qc if not c.get("passed", True))
            sc = 100.0 - failed_n * 14.0 - max(0.0, (100 - after_spec.timbre_score) * 0.28)
            if after.noise_floor_db > -52.0:
                sc -= min(14.0, (after.noise_floor_db - (-52.0)) * 0.9)
            if after.crest_factor_db < 7.0 and after.rms_db > -45.0:
                sc -= (7.0 - after.crest_factor_db) * 2.5
            if after.true_peak_dbtp <= -0.95:
                sc = min(100.0, sc + 1.5)
            master_score = int(max(40, min(100, round(sc))))
        except Exception:
            pass

        segments = detect_speech_segments(out_path)
        labels_name = f"{job_id}_{Path(orig_name).stem}_audacity_labels.txt"
        labels_path = WORK_DIR / _safe_filename(labels_name, f"{job_id}_labels.txt")
        labels_path.write_text(format_audacity_labels(segments), encoding="utf-8")
        yt_chapters = format_youtube_chapters(segments)

        payload = {
            "job_id": job_id,
            "preset": preset.name,
            "is_video": is_video_out,
            "ultra_studio": manual_ultra,
            "all_qc_passed": all_qc_ok,
            "master_quality_score": master_score,
            "plosives_tamed": plosives_tamed,
            "breaths_attenuated": breaths_attenuated,
            "after_spectral": after_spec_dict,
            "perceptual_comparison": perceptual_dict,
            "engine_used": engine_used,
            "stages_applied": stages,
            "input_url": f"/api/files/{in_path.name}",
            "output_url": f"/api/files/{out_path.name}",
            "download_url": f"/api/files/{out_path.name}?download=1",
            "labels_download_url": f"/api/files/{labels_path.name}?download=1",
            "certificate_url": f"/api/certificate/{job_id}",
            "youtube_chapters": yt_chapters,
            "segment_count": len(segments),
            "output_filename": out_path.name,
            "output_path": str(out_path),
            "before": asdict(before),
            "after": asdict(after),
            "qc": qc,
        }
        with STATE_LOCK:
            JOB_REGISTRY[job_id] = payload
            SESSION_HISTORY.insert(
                0,
                {
                    "job_id": job_id,
                    "filename": out_path.name,
                    "preset": preset.name,
                    "lufs": round(after.integrated_lufs, 1),
                    "true_peak": round(after.true_peak_dbtp, 2),
                    "download_url": payload["download_url"],
                    "labels_download_url": payload["labels_download_url"],
                    "certificate_url": payload["certificate_url"],
                    "is_video": is_video_out,
                },
            )
            del SESSION_HISTORY[12:]
        _save_persistent_history()
        self._send_json(HTTPStatus.OK, payload)

    def _handle_workspace_cleanup(self) -> None:
        removed = 0
        freed = 0
        with STATE_LOCK:
            for p in WORK_DIR.iterdir():
                try:
                    if p.is_file():
                        freed += p.stat().st_size
                        p.unlink(missing_ok=True)
                        removed += 1
                except (FileNotFoundError, PermissionError, OSError):
                    continue
            SESSION_HISTORY.clear()
            JOB_REGISTRY.clear()
            try:
                if HISTORY_FILE.is_file():
                    HISTORY_FILE.unlink(missing_ok=True)
            except OSError:
                pass
        self._send_json(
            HTTPStatus.OK,
            {"removed_files": removed, "freed_mb": round(freed / (1024 * 1024), 2)},
        )

    def _handle_save_brand_kit(self, body: bytes) -> None:
        data = json.loads(body.decode("utf-8")) if body else {}
        cur = load_brand_kit()
        updated = BrandKit(
            channel_name=str(data.get("channel_name", cur.channel_name)).strip() or cur.channel_name,
            tagline=str(data.get("tagline", cur.tagline)).strip() or cur.tagline,
            badge_text=str(data.get("badge_text", cur.badge_text)).strip() or cur.badge_text,
            primary_hex=str(data.get("primary_hex", cur.primary_hex)).strip() or cur.primary_hex,
            accent_hex=str(data.get("accent_hex", cur.accent_hex)).strip() or cur.accent_hex,
            karaoke_highlight_hex=str(data.get("karaoke_highlight_hex", cur.karaoke_highlight_hex)).strip() or cur.karaoke_highlight_hex,
        )
        save_brand_kit(updated)
        self._send_json(HTTPStatus.OK, {"brand_kit": asdict(updated)})

    def _handle_podcast_duet(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        fields, files = _parse_multipart(ctype, body)
        if "host" not in files or "guest" not in files:
            raise ValueError("Please upload both Host and Guest audio tracks.")
        preset = get_preset(fields.get("preset", "podcast"))
        job_id = uuid.uuid4().hex[:8]
        host_p = WORK_DIR / f"{job_id}_host_{_safe_filename(files['host'][0], 'host.wav')}"
        guest_p = WORK_DIR / f"{job_id}_guest_{_safe_filename(files['guest'][0], 'guest.wav')}"
        host_p.write_bytes(files["host"][1])
        guest_p.write_bytes(files["guest"][1])

        out_ext = fields.get("format", preset.default_format).strip().lower()
        if out_ext not in ("wav", "mp3", "flac", "m4a"):
            out_ext = preset.default_format
        out_name = _safe_filename(f"{job_id}_podcast_duet.{out_ext}")
        out_path = WORK_DIR / out_name
        cross_bleed = fields.get("cross_bleed", "true").lower() == "true"
        ultra_studio = (_parse_bool(fields.get("ultra_studio")) is not False)

        res = master_podcast_duet(
            host_p,
            guest_p,
            preset,
            out_path,
            cross_bleed_suppression=cross_bleed,
            ultra_studio=ultra_studio,
        )
        segs = detect_speech_segments(out_path)
        lbl_p = WORK_DIR / f"{job_id}_duet_labels.txt"
        lbl_p.write_text(format_audacity_labels(segs), encoding="utf-8")

        payload = {
            "job_id": job_id,
            "preset": preset.name,
            "is_video": False,
            "agentic": True,
            "ultra_studio": res.ultra_studio,
            "all_qc_passed": all(c.passed for c in res.qc_checks),
            "master_quality_score": res.master_quality_score,
            "plosives_tamed": res.plosives_tamed,
            "breaths_attenuated": res.breaths_attenuated,
            "perceptual_comparison": res.perceptual_comparison,
            "reasoning_trace": res.reasoning_trace or [],
            "engine_used": "2-Speaker Parallel 5-Agent Ultra Podcast Leveler",
            "stages_applied": res.stages_applied,
            "input_url": f"/api/files/{host_p.name}",
            "output_url": f"/api/files/{out_path.name}",
            "download_url": f"/api/files/{out_path.name}?download=1",
            "labels_download_url": f"/api/files/{lbl_p.name}?download=1",
            "certificate_url": f"/api/certificate/{job_id}",
            "youtube_chapters": format_youtube_chapters(segs),
            "segment_count": len(segs),
            "output_filename": out_path.name,
            "output_path": str(out_path),
            "before": asdict(res.host_before),
            "guest_before": asdict(res.guest_before),
            "after": asdict(res.after),
            "qc": [asdict(c) for c in res.qc_checks],
        }
        with STATE_LOCK:
            JOB_REGISTRY[job_id] = payload
            SESSION_HISTORY.insert(0, {
                "job_id": job_id, "filename": out_path.name, "preset": preset.name,
                "lufs": round(res.after.integrated_lufs, 1), "true_peak": round(res.after.true_peak_dbtp, 2),
                "download_url": payload["download_url"], "labels_download_url": payload["labels_download_url"],
                "certificate_url": payload["certificate_url"], "is_video": False,
            })
            del SESSION_HISTORY[12:]
        _save_persistent_history()
        self._send_json(HTTPStatus.OK, payload)

    def _handle_stitch_episode(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        fields, files = _parse_multipart(ctype, body)
        if "audio" not in files:
            raise ValueError("Main voice audio file is required to stitch an episode.")
        preset = get_preset(fields.get("preset", "podcast"))
        job_id = uuid.uuid4().hex[:8]

        def _save_upload(key: str, default_name: str) -> Path | None:
            if key not in files or not files[key][1]:
                return None
            orig, raw = files[key]
            p = WORK_DIR / f"{job_id}_{key}_{_safe_filename(orig, default_name)}"
            p.write_bytes(raw)
            return p

        voice_p = _save_upload("audio", "voice.wav")
        assert voice_p is not None
        intro_p = _save_upload("intro", "intro.mp3") or _resolve_sfx_path(fields.get("intro_sfx_id"))
        outro_p = _save_upload("outro", "outro.mp3") or _resolve_sfx_path(fields.get("outro_sfx_id"))
        music_p = _save_upload("music", "music.mp3") or _resolve_sfx_path(fields.get("music_sfx_id"))

        out_ext = fields.get("format", preset.default_format).strip().lower()
        if out_ext not in ("wav", "mp3", "flac", "m4a"):
            out_ext = preset.default_format
        out_name = _safe_filename(f"{job_id}_episode_{preset.name}.{out_ext}")
        out_path = WORK_DIR / out_name

        ultra_studio = (_parse_bool(fields.get("ultra_studio")) is not False)
        ai_mix_raw = fields.get("ai_mix", "").strip()
        ai_mix = float(ai_mix_raw) / 100.0 if ai_mix_raw else None
        ep_opts = ProcessingOptions(
            denoise_mode=fields.get("denoise_mode", "ai").strip() or "ai",
            ai_mix=ai_mix,
            tone=fields.get("tone", "").strip() or None,
            creative_fx=fields.get("creative_fx", "none").strip() or "none",
            debreath=bool(_parse_bool(fields.get("debreath"))) if fields.get("debreath") else ultra_studio,
            deplosive=bool(_parse_bool(fields.get("deplosive"))) if fields.get("deplosive") else ultra_studio,
            dynamic_resonance_tamer=(_parse_bool(fields.get("dynamic_resonance_tamer")) is not False),
            dynamic_deess=(_parse_bool(fields.get("dynamic_deess")) is not False) if fields.get("dynamic_deess") else ultra_studio,
            serial_studio_comp=(_parse_bool(fields.get("serial_studio_comp")) is not False) if fields.get("serial_studio_comp") else ultra_studio,
            ultra_studio=ultra_studio,
            analog_sheen=fields.get("analog_sheen", "subtle").strip().lower() or "subtle",
            reference_profile=fields.get("reference_profile", "").strip() or None,
            reference_match_strength=_parse_float(fields.get("reference_match_strength")) or 0.85,
        )

        before = analyze_audio(voice_p)
        res = stitch_episode(
            voice_p,
            preset,
            out_path,
            intro_path=intro_p,
            outro_path=outro_p,
            music_path=music_p,
            options=ep_opts,
            crossfade_sec=float(fields.get("crossfade_sec", "0.6") or 0.6),
            music_volume_db=float(fields.get("music_volume_db") or fields.get("music_db") or "-18.0"),
            ultra_studio=ultra_studio,
        )
        segs = detect_speech_segments(out_path)
        labels_path = WORK_DIR / f"{job_id}_episode_labels.txt"
        labels_path.write_text(format_audacity_labels(segs), encoding="utf-8")
        yt_chapters = format_youtube_chapters(segs)
        ep_qc = check_compliance(res.after, preset)

        payload = {
            "job_id": job_id,
            "preset": preset.name,
            "is_video": False,
            "agentic": True,
            "ultra_studio": res.ultra_studio,
            "all_qc_passed": all(c.passed for c in ep_qc),
            "master_quality_score": res.master_quality_score,
            "plosives_tamed": res.plosives_tamed,
            "breaths_attenuated": res.breaths_attenuated,
            "perceptual_comparison": res.perceptual_comparison,
            "reasoning_trace": res.reasoning_trace or [],
            "engine_used": res.engine_used,
            "stages_applied": [*res.parts_included, f"Smooth Crossfade Episode Stitch ({preset.target_lufs:.0f} LUFS)"],
            "input_url": f"/api/files/{voice_p.name}",
            "output_url": f"/api/files/{out_path.name}",
            "download_url": f"/api/files/{out_path.name}?download=1",
            "labels_download_url": f"/api/files/{labels_path.name}?download=1",
            "certificate_url": f"/api/certificate/{job_id}",
            "youtube_chapters": yt_chapters,
            "segment_count": len(segs),
            "output_filename": out_path.name,
            "output_path": str(out_path),
            "before": asdict(before),
            "after": asdict(res.after),
            "qc": [asdict(c) for c in ep_qc],
        }
        with STATE_LOCK:
            JOB_REGISTRY[job_id] = payload
            SESSION_HISTORY.insert(0, {
                "job_id": job_id, "filename": out_path.name, "preset": preset.name,
                "lufs": round(res.after.integrated_lufs, 1), "true_peak": round(res.after.true_peak_dbtp, 2),
                "download_url": payload["download_url"], "labels_download_url": payload["labels_download_url"],
                "certificate_url": payload["certificate_url"], "is_video": False,
            })
            del SESSION_HISTORY[12:]
        _save_persistent_history()
        self._send_json(HTTPStatus.OK, payload)

    def _handle_save_script(self, body: bytes) -> None:
        data = json.loads(body.decode("utf-8")) if body else {}
        doc = save_script(
            title=data.get("title", "Untitled Script"),
            body=data.get("body", ""),
            category=data.get("category", "youtube"),
            script_id=data.get("id"),
        )
        self._send_json(HTTPStatus.OK, {"script": asdict(doc)})

    def _handle_analyze_script(self, body: bytes) -> None:
        data = json.loads(body.decode("utf-8")) if body else {}
        script_body = str(data.get("body", ""))
        archetype = str(data.get("archetype", "youtube_pro") or "youtube_pro").strip()
        language = str(data.get("language", "auto") or "auto").strip()
        tw = data.get("target_wpm")
        target_wpm = int(float(tw)) if (tw is not None and str(tw).strip() != "") else None
        rep = analyze_script(script_body, archetype=archetype, target_wpm=target_wpm, language=language)
        self._send_json(HTTPStatus.OK, {"report": asdict(rep)})

    def _handle_thumbnail(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        fields, files = _parse_multipart(ctype, body)
        job_id = uuid.uuid4().hex[:8]
        bg_path: Path | None = None
        if "background" in files and files["background"][1]:
            orig, raw = files["background"]
            bg_path = WORK_DIR / f"{job_id}_bg_{_safe_filename(orig, 'bg.png')}"
            bg_path.write_bytes(raw)

        fmt = fields.get("format_type", "youtube").strip().lower()
        fx_raw = fields.get("fx_layers", "")
        fx_layers = [x.strip() for x in fx_raw.split(",") if x.strip()]
        stamp_text = fields.get("stamp_text", "").strip()
        out_name = _safe_filename(f"{job_id}_thumb_{fmt}.png")
        out_path = WORK_DIR / out_name
        try:
            res = generate_thumbnail(
                out_path,
                headline=fields.get("headline", "STUDIO VOICE SECRETS"),
                subheadline=fields.get("subheadline", ""),
                badge=fields.get("badge", "PRO GUIDE"),
                format_type=fmt,
                theme=fields.get("theme", "aurora_dark"),
                bg_media_path=bg_path,
                frame_time_sec=float(fields.get("frame_time_sec", "1.0") or 1.0),
                fx_layers=fx_layers,
                stamp_text=stamp_text,
            )
        finally:
            if bg_path:
                bg_path.unlink(missing_ok=True)
        vqc = res.visual_qc or {}
        self._send_json(
            HTTPStatus.OK,
            {
                "filename": out_path.name,
                "image_url": f"/api/files/{out_path.name}",
                "download_url": f"/api/files/{out_path.name}?download=1",
                "width": res.width,
                "height": res.height,
                "format_type": res.format_type,
                "theme": res.theme,
                "fx_layers": res.fx_layers,
                "all_qc_passed": bool(vqc.get("all_qc_passed", True)),
                "quality_score": int(vqc.get("quality_score", 95)),
                "visual_qc": vqc,
                "reasoning_trace": list(vqc.get("reasoning_trace") or []),
            },
        )

    def _handle_video_studio(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        fields, files = _parse_multipart(ctype, body)
        job_id = uuid.uuid4().hex[:8]
        ws_fn = fields.get("workspace_filename", "").strip()
        temp_files: list[Path] = []
        if "video" in files and files["video"][1]:
            orig, raw = files["video"]
            in_video = WORK_DIR / f"{job_id}_vin_{_safe_filename(orig, 'clip.mp4')}"
            in_video.write_bytes(raw)
            temp_files.append(in_video)
        elif ws_fn:
            in_video = self._resolve_workspace_file(ws_fn)
            orig = in_video.name
        else:
            raise ValueError("Please upload an MP4/MOV/MKV video file.")

        pip_path: Path | None = None
        if "pip_media" in files and files["pip_media"][1]:
            p_orig, p_raw = files["pip_media"]
            pip_path = WORK_DIR / f"{job_id}_pip_{_safe_filename(p_orig, 'pip.png')}"
            pip_path.write_bytes(p_raw)
            temp_files.append(pip_path)

        preset = get_preset(fields.get("preset", "shorts_reels"))
        reframe_mode = fields.get("reframe_mode", "blurred_916")
        burn_karaoke = fields.get("burn_karaoke", "true").lower() == "true"
        auto_jumpcut = fields.get("auto_jumpcut", "false").lower() == "true"
        vad_profile = fields.get("vad_profile", "balanced").strip() or "balanced"
        caption_style = fields.get("caption_style", "hormozi_gold")
        words_per_chunk = max(2, min(8, int(float(fields.get("words_per_chunk", "4") or 4))))
        color_grade = fields.get("color_grade", "none").strip() or "none"
        dynamic_zoom = fields.get("dynamic_zoom", "none").strip() or "none"
        progress_bar = fields.get("progress_bar", "false").lower() == "true"
        lower_third_title = fields.get("lower_third_title", "").strip()
        lower_third_subtitle = fields.get("lower_third_subtitle", "").strip()
        playback_speed = float(fields.get("playback_speed", "1.0") or 1.0)
        vignette_strength = float(fields.get("vignette_strength", "0.0") or 0.0)
        crisp_sharpen = float(fields.get("crisp_sharpen", "0.0") or 0.0)
        pip_position = fields.get("pip_position", "top_right").strip() or "top_right"
        pip_start_sec = float(fields.get("pip_start_sec", "0.5") or 0.5)
        pip_end_sec = _parse_float(fields.get("pip_end_sec"))
        waveform_overlay = fields.get("waveform_overlay", "false").lower() == "true"
        waveform_style = fields.get("waveform_style", "bars").strip() or "bars"
        language = fields.get("language", "auto")
        model_size = fields.get("model_size", "tiny")
        denoise_mode = fields.get("denoise_mode", "ai")
        ultra_studio = (_parse_bool(fields.get("ultra_studio")) is not False)

        out_name = _safe_filename(f"{job_id}_{Path(orig).stem}_{reframe_mode}.mp4")
        out_video = WORK_DIR / out_name
        try:
            res = process_video_studio(
                in_video,
                preset,
                out_video,
                reframe_mode=reframe_mode,
                burn_karaoke=burn_karaoke,
                caption_style=caption_style,
                words_per_chunk=words_per_chunk,
                auto_jumpcut=auto_jumpcut,
                vad_profile=vad_profile,
                color_grade=color_grade,
                dynamic_zoom=dynamic_zoom,
                progress_bar=progress_bar,
                lower_third_title=lower_third_title,
                lower_third_subtitle=lower_third_subtitle,
                playback_speed=playback_speed,
                vignette_strength=vignette_strength,
                crisp_sharpen=crisp_sharpen,
                pip_media_path=pip_path,
                pip_position=pip_position,
                pip_start_sec=pip_start_sec,
                pip_end_sec=pip_end_sec,
                waveform_overlay=waveform_overlay,
                waveform_style=waveform_style,
                language=language,
                model_size=model_size,
                options=ProcessingOptions(denoise_mode=denoise_mode, ultra_studio=ultra_studio),
                ultra_studio=ultra_studio,
            )
        finally:
            for tf in temp_files:
                tf.unlink(missing_ok=True)

        vs_payload = {
            "job_id": job_id,
            "preset": preset.name,
            "is_video": True,
            "filename": out_video.name,
            "output_filename": out_video.name,
            "output_path": str(out_video),
            "video_url": f"/api/files/{out_video.name}",
            "download_url": f"/api/files/{out_video.name}?download=1",
            "ass_download_url": f"/api/files/{Path(res.ass_path).name}?download=1" if res.ass_path else None,
            "reframe_mode": res.reframe_mode,
            "caption_style": res.caption_style,
            "color_grade": res.color_grade,
            "dynamic_zoom": res.dynamic_zoom,
            "playback_speed": res.playback_speed,
            "pip_applied": res.pip_applied,
            "waveform_applied": res.waveform_applied,
            "jumpcut_bypassed": res.jumpcut_bypassed,
            "word_count": res.word_count,
            "time_saved_sec": res.time_saved_sec,
            "retakes_pruned": res.retakes_pruned,
            "engine_used": res.engine_used,
            "ultra_studio": res.ultra_studio,
            "all_qc_passed": res.all_qc_passed,
            "quality_score": res.quality_score,
            "video_qc": res.video_qc,
            "reasoning_trace": res.reasoning_trace or [],
            "lufs": round(res.after_audio.integrated_lufs, 1),
            "true_peak": round(res.after_audio.true_peak_dbtp, 2),
        }
        with STATE_LOCK:
            JOB_REGISTRY[job_id] = vs_payload
            SESSION_HISTORY.insert(
                0,
                {
                    "job_id": job_id,
                    "filename": out_video.name,
                    "preset": preset.name,
                    "lufs": vs_payload["lufs"],
                    "true_peak": vs_payload["true_peak"],
                    "download_url": vs_payload["download_url"],
                    "labels_download_url": vs_payload["ass_download_url"] or vs_payload["download_url"],
                    "certificate_url": f"/api/certificate/{job_id}",
                    "is_video": True,
                },
            )
            del SESSION_HISTORY[12:]
        _save_persistent_history()
        self._send_json(HTTPStatus.OK, vs_payload)

    def _handle_montage(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        fields, files = _parse_multipart(ctype, body)
        job_id = uuid.uuid4().hex[:8]

        clip_entries = [
            (k, v) for k, v in files.items()
            if (k == "clips" or k.startswith("clips__") or k.startswith("clip_")) and v[1]
        ]
        clip_entries.sort(key=_natural_key_sort)
        if len(clip_entries) < 2:
            raise ValueError("Please upload at least 2 video clips to build a Multi-Clip Montage.")

        saved_clips: list[Path] = []
        temp_files: list[Path] = []
        for idx, (_k, (orig, raw)) in enumerate(clip_entries[:8]):
            cp = WORK_DIR / f"{job_id}_mclip{idx}_{_safe_filename(orig, f'clip{idx}.mp4')}"
            cp.write_bytes(raw)
            saved_clips.append(cp)
            temp_files.append(cp)

        music_p: Path | None = None
        if "music" in files and files["music"][1]:
            m_orig, m_raw = files["music"]
            music_p = WORK_DIR / f"{job_id}_mmusic_{_safe_filename(m_orig, 'music.mp3')}"
            music_p.write_bytes(m_raw)
            temp_files.append(music_p)
        elif fields.get("music_sfx_id"):
            music_p = _resolve_sfx_path(fields.get("music_sfx_id"))

        preset = get_preset(fields.get("preset", "shorts_reels"))
        aspect_mode = fields.get("aspect_mode", "blurred_916")
        transition = fields.get("transition", "smoothleft")
        transition_sec = float(fields.get("transition_sec", "0.45") or 0.45)
        color_grade = fields.get("color_grade", "teal_orange")
        ken_burns = fields.get("ken_burns", "true").lower() == "true"
        progress_bar = fields.get("progress_bar", "true").lower() == "true"
        lower_third_title = fields.get("lower_third_title", "").strip()
        lower_third_subtitle = fields.get("lower_third_subtitle", "").strip()
        beat_sync = fields.get("beat_sync", "false").lower() == "true"
        beat_grid = fields.get("beat_grid", "every_2_beats").strip() or "every_2_beats"
        beat_sfx = fields.get("beat_sfx", "false").lower() == "true"
        burn_karaoke = fields.get("burn_karaoke", "false").lower() == "true"
        caption_style = fields.get("caption_style", "hormozi_gold")
        model_size = fields.get("model_size", "tiny")
        language = fields.get("language", "auto")
        music_vol_db = float(fields.get("music_volume_db", "-18.0") or -18.0)
        max_clip_sec = _parse_float(fields.get("max_clip_sec"))
        ultra_studio = (_parse_bool(fields.get("ultra_studio")) is not False)

        out_name = _safe_filename(f"{job_id}_montage_{aspect_mode}.mp4")
        out_video = WORK_DIR / out_name
        try:
            res = render_video_montage(
                saved_clips,
                preset,
                out_video,
                aspect_mode=aspect_mode,
                transition=transition,
                transition_sec=transition_sec,
                color_grade=color_grade,
                ken_burns=ken_burns,
                progress_bar=progress_bar,
                lower_third_title=lower_third_title,
                lower_third_subtitle=lower_third_subtitle,
                music_path=music_p,
                music_volume_db=music_vol_db,
                beat_sync=beat_sync,
                beat_grid=beat_grid,
                beat_sfx=beat_sfx,
                burn_karaoke=burn_karaoke,
                caption_style=caption_style,
                model_size=model_size,
                language=language,
                max_clip_sec=max_clip_sec,
                ultra_studio=ultra_studio,
            )
        finally:
            for tf in temp_files:
                tf.unlink(missing_ok=True)

        mon_payload = {
            "job_id": job_id,
            "preset": preset.name,
            "is_video": True,
            "filename": out_video.name,
            "output_filename": out_video.name,
            "output_path": str(out_video),
            "video_url": f"/api/files/{out_video.name}",
            "download_url": f"/api/files/{out_video.name}?download=1",
            "ass_download_url": f"/api/files/{Path(res.ass_path).name}?download=1" if res.ass_path else None,
            "clip_count": res.clip_count,
            "total_duration_sec": res.total_duration_sec,
            "resolution": res.resolution,
            "transition": res.transition,
            "color_grade": res.color_grade,
            "beat_synced": res.beat_synced,
            "detected_bpm": res.detected_bpm,
            "beat_cut_points": res.beat_cut_points,
            "beat_sync_mode": res.beat_sync_mode,
            "word_count": res.word_count,
            "engine_used": res.engine_used,
            "ultra_studio": res.ultra_studio,
            "all_qc_passed": res.all_qc_passed,
            "quality_score": res.quality_score,
            "video_qc": res.video_qc,
            "reasoning_trace": res.reasoning_trace or [],
            "lufs": round(res.after_audio.integrated_lufs, 1),
            "true_peak": round(res.after_audio.true_peak_dbtp, 2),
        }
        with STATE_LOCK:
            JOB_REGISTRY[job_id] = mon_payload
            SESSION_HISTORY.insert(
                0,
                {
                    "job_id": job_id,
                    "filename": out_video.name,
                    "preset": preset.name,
                    "lufs": mon_payload["lufs"],
                    "true_peak": mon_payload["true_peak"],
                    "download_url": mon_payload["download_url"],
                    "labels_download_url": mon_payload["ass_download_url"] or mon_payload["download_url"],
                    "certificate_url": f"/api/certificate/{job_id}",
                    "is_video": True,
                },
            )
            del SESSION_HISTORY[12:]
        _save_persistent_history()
        self._send_json(HTTPStatus.OK, mon_payload)

    def _handle_shorts_factory(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        fields, files = _parse_multipart(ctype, body)
        job_id = uuid.uuid4().hex[:8]
        ws_fn = fields.get("workspace_filename", "").strip()
        temp_in: Path | None = None
        if "video" in files and files["video"][1]:
            orig, raw = files["video"]
            in_video = WORK_DIR / f"{job_id}_sf_{_safe_filename(orig, 'long_video.mp4')}"
            in_video.write_bytes(raw)
            temp_in = in_video
        elif ws_fn:
            in_video = self._resolve_workspace_file(ws_fn)
        else:
            raise ValueError("Please upload a video file for Auto-Viral-Shorts Factory.")

        ultra_studio = (_parse_bool(fields.get("ultra_studio")) is not False)
        try:
            res = run_shorts_factory(
                in_video,
                WORK_DIR,
                job_prefix=f"{job_id}_sf",
                max_clips=max(1, min(3, int(float(fields.get("max_clips", "3") or 3)))),
                min_clip_sec=float(fields.get("min_clip_sec", "12.0") or 12.0),
                max_clip_sec=float(fields.get("max_clip_sec", "55.0") or 55.0),
                reframe_mode=fields.get("reframe_mode", "blurred_916").strip() or "blurred_916",
                color_grade=fields.get("color_grade", "teal_orange").strip() or "teal_orange",
                dynamic_zoom=fields.get("dynamic_zoom", "punch_in_pulse").strip() or "punch_in_pulse",
                caption_style=fields.get("caption_style", "hormozi_gold").strip() or "hormozi_gold",
                burn_karaoke=fields.get("burn_karaoke", "true").lower() == "true",
                auto_jumpcut=fields.get("auto_jumpcut", "true").lower() == "true",
                progress_bar=fields.get("progress_bar", "true").lower() == "true",
                waveform_overlay=fields.get("waveform_overlay", "false").lower() == "true",
                playback_speed=float(fields.get("playback_speed", "1.0") or 1.0),
                thumb_theme=fields.get("thumb_theme", "crimson_impact").strip() or "crimson_impact",
                preset_name=fields.get("preset", "shorts_reels").strip() or "shorts_reels",
                model_size=fields.get("model_size", "tiny").strip() or "tiny",
                language=fields.get("language", "auto").strip() or "auto",
                ultra_studio=ultra_studio,
            )
        finally:
            if temp_in is not None:
                temp_in.unlink(missing_ok=True)

        sf_payload = {
            "job_id": job_id,
            "source_filename": res.source_filename,
            "language": res.language,
            "model_used": res.model_used,
            "total_render_sec": res.total_render_sec,
            "ultra_studio": res.ultra_studio,
            "all_qc_passed": res.all_qc_passed,
            "quality_score": res.quality_score,
            "reasoning_trace": res.reasoning_trace or [],
            "zip_filename": res.zip_filename,
            "output_filename": res.zip_filename,
            "zip_download_url": f"/api/files/{res.zip_filename}?download=1",
            "upload_kit_url": f"/api/files/{res.upload_kit_filename}?download=1",
            "clips": [
                {
                    "rank": c.rank,
                    "title": c.title,
                    "hook_text": c.hook_text,
                    "reason": c.reason,
                    "viral_score": c.viral_score,
                    "source_start_sec": c.source_start_sec,
                    "source_end_sec": c.source_end_sec,
                    "final_duration_sec": c.final_duration_sec,
                    "video_filename": c.video_filename,
                    "video_url": f"/api/files/{c.video_filename}",
                    "download_url": f"/api/files/{c.video_filename}?download=1",
                    "cover_filename": c.cover_filename,
                    "cover_url": f"/api/files/{c.cover_filename}",
                    "cover_download_url": f"/api/files/{c.cover_filename}?download=1",
                    "ass_download_url": f"/api/files/{c.ass_filename}?download=1" if c.ass_filename else None,
                    "lufs": c.lufs,
                    "word_count": c.word_count,
                    "time_saved_sec": c.time_saved_sec,
                    "jumpcut_bypassed": c.jumpcut_bypassed,
                    "all_qc_passed": c.all_qc_passed,
                    "quality_score": c.quality_score,
                    "video_qc": c.video_qc,
                    "cover_qc": c.cover_qc,
                }
                for c in res.clips
            ],
        }
        with STATE_LOCK:
            JOB_REGISTRY[job_id] = sf_payload
        _save_persistent_history()
        self._send_json(HTTPStatus.OK, sf_payload)

    def _handle_save_reference_profile(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        fields, files = _parse_multipart(ctype, body)
        f_item = files.get("audio") or files.get("reference")
        if not f_item or not f_item[1]:
            raise ValueError("Upload a 5-20s reference voice sample to save a Reference Tone Profile.")
        name = fields.get("name", "").strip()
        if not name:
            name = Path(f_item[0]).stem[:32] or "Custom Reference"
        notes = fields.get("notes", "").strip()
        tmp_p = WORK_DIR / f"ref_{uuid.uuid4().hex[:6]}_{_safe_filename(f_item[0], 'ref.wav')}"
        tmp_p.write_bytes(f_item[1])
        try:
            prof = extract_reference_profile(tmp_p, name, notes=notes, persist=True)
        finally:
            tmp_p.unlink(missing_ok=True)
        self._send_json(
            HTTPStatus.OK,
            {
                "profile": asdict(prof),
                "profiles": [asdict(p) for p in load_reference_profiles().values()],
            },
        )

    def _handle_tone_match(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        fields, files = _parse_multipart(ctype, body)
        raw_item = files.get("audio")
        if not raw_item or not raw_item[1]:
            raise ValueError("Upload your voice recording ('audio') to compute a Reference Tone Match.")
        strength = float(fields.get("strength", "0.85") or 0.85)
        ref_profile_name = fields.get("reference_profile", "").strip() or None

        tmp_raw = WORK_DIR / f"tm_raw_{uuid.uuid4().hex[:6]}_{_safe_filename(raw_item[0], 'raw.wav')}"
        tmp_raw.write_bytes(raw_item[1])
        tmp_ref: Path | None = None
        try:
            if "reference" in files and files["reference"][1]:
                r_orig, r_bytes = files["reference"]
                tmp_ref = WORK_DIR / f"tm_ref_{uuid.uuid4().hex[:6]}_{_safe_filename(r_orig, 'ref.wav')}"
                tmp_ref.write_bytes(r_bytes)
                res = compute_tone_match(tmp_raw, reference_audio_path=tmp_ref, strength=strength)
            else:
                res = compute_tone_match(
                    tmp_raw,
                    reference_profile_name=ref_profile_name or "studio_broadcast_u87",
                    strength=strength,
                )
        finally:
            tmp_raw.unlink(missing_ok=True)
            if tmp_ref is not None:
                tmp_ref.unlink(missing_ok=True)

        self._send_json(HTTPStatus.OK, {"tone_match": asdict(res)})

    def _handle_batch_season(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        fields, files = _parse_multipart(ctype, body)
        job_id = uuid.uuid4().hex[:8]
        entries = [
            (k, v) for k, v in files.items()
            if (k in ("files", "audio") or k.startswith(("files__", "file_", "audio__"))) and v[1]
        ]
        entries.sort(key=_natural_key_sort)
        if not entries:
            raise ValueError("Upload 1-20 audio files for Batch Season Mastering.")

        preset = get_preset(fields.get("preset", "podcast"))
        season_name = fields.get("season_name", "AURA Season Master").strip() or "AURA Season Master"
        out_fmt = fields.get("format", preset.default_format).strip().lower() or preset.default_format
        respect_user = fields.get("respect_user_engine", "false").lower() == "true"
        ultra_studio = (_parse_bool(fields.get("ultra_studio")) is not False)
        ai_mix_raw = fields.get("ai_mix", "").strip()
        ai_mix = float(ai_mix_raw) / 100.0 if ai_mix_raw else None

        opts = ProcessingOptions(
            denoise_mode=fields.get("denoise_mode", "ai").strip() or "ai",
            ai_mix=ai_mix,
            tone=fields.get("tone", "").strip() or None,
            creative_fx=fields.get("creative_fx", "none").strip() or "none",
            debreath=bool(_parse_bool(fields.get("debreath"))) if fields.get("debreath") else ultra_studio,
            deplosive=bool(_parse_bool(fields.get("deplosive"))) if fields.get("deplosive") else ultra_studio,
            dynamic_resonance_tamer=(_parse_bool(fields.get("dynamic_resonance_tamer")) is not False),
            dynamic_deess=(_parse_bool(fields.get("dynamic_deess")) is not False) if fields.get("dynamic_deess") else ultra_studio,
            serial_studio_comp=(_parse_bool(fields.get("serial_studio_comp")) is not False) if fields.get("serial_studio_comp") else ultra_studio,
            ultra_studio=ultra_studio,
            analog_sheen=fields.get("analog_sheen", "subtle").strip().lower() or "subtle",
            reference_profile=fields.get("reference_profile", "").strip() or None,
            reference_match_strength=_parse_float(fields.get("reference_match_strength")) or 0.85,
        )

        zip_name = _safe_filename(f"{job_id}_{season_name}_season_master.zip", f"{job_id}_season.zip")
        zip_path = WORK_DIR / zip_name

        with tempfile.TemporaryDirectory(prefix="aura_season_in_") as tmp_in:
            tdir = Path(tmp_in)
            staged: list[tuple[str, Path]] = []
            for idx, (_k, (orig, raw)) in enumerate(entries[:20], start=1):
                fp = tdir / f"{idx:02d}_{_safe_filename(orig, f'ep{idx}.wav')}"
                fp.write_bytes(raw)
                staged.append((orig, fp))
            res = master_season_batch(
                staged,
                preset,
                zip_path,
                season_name=season_name,
                output_format=out_fmt,
                options=opts,
                respect_user_engine=respect_user,
                ultra_studio=ultra_studio,
            )

        self._send_json(
            HTTPStatus.OK,
            {
                "job_id": job_id,
                "season_name": res.season_name,
                "preset": res.preset_name,
                "target_lufs": res.target_lufs,
                "total_files": res.total_files,
                "passed_count": res.passed_count,
                "lufs_spread_db": res.lufs_spread_db,
                "elapsed_sec": res.elapsed_sec,
                "zip_filename": zip_path.name,
                "download_url": f"/api/files/{zip_path.name}?download=1",
                "items": [asdict(it) for it in res.items],
            },
        )

    def _handle_director_plan(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        media_p: Path | None = None
        script_body = ""
        quality_tier: str | None = None
        if "multipart/form-data" in ctype:
            fields, files = _parse_multipart(ctype, body)
            brief = fields.get("brief", "")
            archetype = fields.get("archetype") or None
            language = fields.get("language", "auto")
            script_body = fields.get("script_body", "")
            quality_tier = fields.get("quality_tier", "").strip().lower() or None
            ws_fn = fields.get("workspace_filename", "").strip()
            if "media" in files and files["media"][1]:
                orig, raw = files["media"]
                media_p = WORK_DIR / f"dir_{uuid.uuid4().hex[:6]}_{_safe_filename(orig, 'clip.wav')}"
                media_p.write_bytes(raw)
            elif ws_fn:
                try:
                    media_p = self._resolve_workspace_file(ws_fn)
                except FileNotFoundError:
                    media_p = None
        else:
            data = json.loads(body.decode("utf-8")) if body else {}
            brief = str(data.get("brief", ""))
            archetype = data.get("archetype") or None
            language = str(data.get("language", "auto"))
            script_body = str(data.get("script_body", ""))
            qt = str(data.get("quality_tier", "")).strip().lower()
            quality_tier = qt or None
            ws_fn = str(data.get("workspace_filename", "")).strip()
            if ws_fn:
                try:
                    media_p = self._resolve_workspace_file(ws_fn)
                except FileNotFoundError:
                    media_p = None

        try:
            blueprint = plan_production(
                brief,
                archetype=archetype,
                language=language,
                media_path=media_p,
                script_body=script_body,
                quality_tier=quality_tier,
            )
        finally:
            if media_p and media_p.name.startswith("dir_"):
                media_p.unlink(missing_ok=True)
        self._send_json(HTTPStatus.OK, {"blueprint": blueprint})

    def _handle_analyze_beats(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        _fields, files = _parse_multipart(ctype, body)
        f_item = files.get("media") or files.get("audio")
        if not f_item or not f_item[1]:
            raise ValueError("Upload audio or video to detect BPM & beat drops.")
        tmp_p = WORK_DIR / f"beat_{uuid.uuid4().hex[:6]}_{_safe_filename(f_item[0], 'clip.wav')}"
        tmp_p.write_bytes(f_item[1])
        try:
            res = analyze_beats(tmp_p)
        finally:
            tmp_p.unlink(missing_ok=True)
        self._send_json(HTTPStatus.OK, {"beats": asdict(res)})

    def _handle_analyze_vad(self, body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        fields, files = _parse_multipart(ctype, body)
        f_item = files.get("media") or files.get("audio")
        if not f_item or not f_item[1]:
            raise ValueError("Upload audio or video to run Silero VAD v6 analysis.")
        tmp_p = WORK_DIR / f"vad_{uuid.uuid4().hex[:6]}_{_safe_filename(f_item[0], 'clip.wav')}"
        tmp_p.write_bytes(f_item[1])
        try:
            res = analyze_speech_vad(tmp_p, profile=fields.get("profile", "balanced"))
        finally:
            tmp_p.unlink(missing_ok=True)
        self._send_json(
            HTTPStatus.OK,
            {
                "vad": {
                    "speech_ranges": res.speech_ranges,
                    "silence_ranges": res.silence_ranges,
                    "duration_sec": res.duration_sec,
                    "speech_ratio": res.speech_ratio,
                    "avg_pause_sec": res.avg_pause_sec,
                    "long_pause_count": res.long_pause_count,
                    "engine": res.engine,
                    "profile": res.profile,
                }
            },
        )

    def _handle_open_audacity(self, body: bytes) -> None:
        if not AUDACITY_EXE.is_file():
            raise RuntimeError(f"Audacity executable not found at {AUDACITY_EXE}")
        data = json.loads(body.decode("utf-8")) if body else {}
        filename = data.get("filename", "")
        if filename:
            target = self._resolve_workspace_file(filename)
            subprocess.Popen([str(AUDACITY_EXE), str(target)])
        else:
            subprocess.Popen([str(AUDACITY_EXE)])
        self._send_json(HTTPStatus.OK, {"opened": True})


class AuraHTTPServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server with daemon worker threads and instant port reuse."""

    daemon_threads = True
    allow_reuse_address = True


def run_server(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = AuraHTTPServer((host, port), VoiceStudioHandler)
    print(f"AURA Content Studio v17 running at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    host = os.environ.get("AURA_HOST", "127.0.0.1")
    port = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("AURA_PORT", "8765"))
    run_server(host=host, port=port)
