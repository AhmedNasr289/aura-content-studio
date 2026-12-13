"""Closed-Loop Video, Montage & Shorts Render Quality Critic (A/V Sync, Black Frames, LUFS/TP & Bounds)."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

from analyzer import AudioMetrics, QCCheck, analyze_audio, check_compliance, get_ffmpeg_exe
from presets import VoicePreset
from processor import _db_to_linear, _extract_loudnorm_stats


@dataclass(frozen=True)
class VideoQCReport:
    """Comprehensive post-render quality verification for Video Studio, Montage & Auto-Shorts."""

    all_qc_passed: bool
    quality_score: int
    actual_width: int
    actual_height: int
    video_duration_sec: float
    audio_duration_sec: float
    av_sync_delta_ms: float
    black_frame_ratio: float
    audio_lufs: float
    audio_true_peak_dbtp: float
    qc_checks: List[Dict[str, Any]]
    reasoning_trace: List[str]
    self_corrected: bool = False


def _probe_video_streams(video_path: Path) -> tuple[int, int, float, float]:
    """Return (width, height, video_dur_sec, audio_dur_sec) via ffmpeg stream inspection (no ffprobe needed)."""
    ffmpeg = get_ffmpeg_exe()
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(video_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    txt = proc.stderr or ""
    w, h = 0, 0
    m_res = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})(?:[\s,\[])", txt)
    if m_res:
        w, h = int(m_res.group(1)), int(m_res.group(2))

    # Container duration fallback
    cont_dur = 0.0
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", txt)
    if m_dur:
        cont_dur = int(m_dur.group(1)) * 3600.0 + int(m_dur.group(2)) * 60.0 + float(m_dur.group(3))

    # Per-stream durations from FFmpeg stream tags (Duration: or DURATION metadata)
    v_dur = cont_dur
    a_dur = cont_dur
    # Probe exact decoded audio duration via null mux
    pa = subprocess.run(
        [ffmpeg, "-hide_banner", "-v", "info", "-i", str(video_path), "-map", "0:a:0", "-f", "null", "-"],
        capture_output=True, text=True, check=False,
    )
    times_a = re.findall(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)", pa.stderr or "")
    if times_a:
        hh, mm, ss = times_a[-1]
        a_dur = int(hh) * 3600.0 + int(mm) * 60.0 + float(ss)

    pv = subprocess.run(
        [ffmpeg, "-hide_banner", "-v", "info", "-i", str(video_path), "-map", "0:v:0", "-c:v", "copy", "-f", "null", "-"],
        capture_output=True, text=True, check=False,
    )
    times_v = re.findall(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)", pv.stderr or "")
    if times_v:
        hh, mm, ss = times_v[-1]
        v_dur = int(hh) * 3600.0 + int(mm) * 60.0 + float(ss)

    return w, h, round(v_dur, 3), round(a_dur, 3)


def _measure_black_frame_ratio(video_path: Path, total_dur: float) -> float:
    """Measure fraction of video frames that are near-black using FFmpeg blackdetect."""
    if total_dur <= 0.4:
        return 0.0
    ffmpeg = get_ffmpeg_exe()
    proc = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-i", str(video_path),
            "-vf", "blackdetect=d=0.35:pix_th=0.08",
            "-an", "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    black_sec = sum(float(m) for m in re.findall(r"black_duration:(\d+(?:\.\d+)?)", proc.stderr or ""))
    return round(min(1.0, black_sec / max(total_dur, 0.1)), 3)


def remux_audio_with_4x_limiter(
    video_path: Path,
    preset: VoicePreset,
    *,
    aac_headroom_db: float = 0.42,
) -> bool:
    """Closed-loop lossless-video (-c:v copy) audio re-normalization with 2-pass linear + 4x True-Peak ASC limiter."""
    ffmpeg = get_ffmpeg_exe()
    sr = preset.sample_rate
    with tempfile.TemporaryDirectory(prefix="aura_vqc_fix_") as tmp:
        tdir = Path(tmp)
        fixed_mp4 = tdir / "fixed.mp4"
        p1 = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-y", "-i", str(video_path),
                "-map", "0:a:0",
                "-af", f"loudnorm=I={preset.target_lufs:.1f}:TP={preset.target_true_peak:.1f}:LRA={preset.target_lra:.1f}:print_format=json",
                "-f", "null", "-",
            ],
            capture_output=True, text=True, check=False,
        )
        stats = _extract_loudnorm_stats(p1.stderr) if p1.returncode == 0 else None
        margin = max(0.30 if preset.target_lufs >= -14.5 else 0.15, aac_headroom_db)
        if stats is not None:
            in_i = float(stats["input_i"])
            in_tp = float(stats["input_tp"])
            pred_tp = in_tp + (preset.target_lufs - in_i)
            if pred_tp > preset.target_true_peak:
                ov = max(0.0, pred_tp - (preset.target_true_peak - margin))
                gain_db = max(-18.0, min(24.0, (preset.target_lufs - in_i) + min(1.4, ov * 0.26)))
                ln = f"volume={gain_db:.2f}dB"
            else:
                ln = (
                    f"loudnorm=I={preset.target_lufs:.1f}:TP={preset.target_true_peak:.1f}:LRA={preset.target_lra:.1f}:"
                    f"measured_I={stats['input_i']}:measured_LRA={stats['input_lra']}:"
                    f"measured_TP={stats['input_tp']}:measured_thresh={stats['input_thresh']}:"
                    f"offset={stats['target_offset']}:linear=true"
                )
        else:
            ln = f"loudnorm=I={preset.target_lufs:.1f}:TP={preset.target_true_peak:.1f}:LRA={preset.target_lra:.1f}"

        lim_4x = _db_to_linear(preset.target_true_peak - margin)
        lim_nat = _db_to_linear(preset.target_true_peak - aac_headroom_db)
        af = (
            f"{ln},aresample={sr * 4},"
            f"alimiter=limit={lim_4x:.4f}:attack=5:release=50:asc=true:asc_level=0.5:level=disabled,"
            f"aresample={sr},alimiter=limit={lim_nat:.4f}:attack=2:release=40:level=disabled"
        )
        p2 = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-y", "-i", str(video_path),
                "-map", "0:v:0", "-map", "0:a:0",
                "-c:v", "copy", "-movflags", "+faststart",
                "-af", af, "-c:a", "aac", "-b:a", "224k", "-ar", str(sr),
                "-shortest", str(fixed_mp4),
            ],
            capture_output=True, text=True, check=False,
        )
        if p2.returncode == 0 and fixed_mp4.is_file() and fixed_mp4.stat().st_size > 1024:
            shutil.copy2(fixed_mp4, video_path)
            return True
    return False


def verify_rendered_video(
    video_path: str | Path,
    preset: VoicePreset,
    *,
    expected_width: int | None = None,
    expected_height: int | None = None,
    min_duration_sec: float | None = None,
    max_duration_sec: float | None = None,
    check_black_frames: bool = True,
    auto_fix_audio: bool = True,
) -> VideoQCReport:
    """Closed-loop post-render critic verifying resolution, A/V sync, black frames, audio QC & duration bounds."""
    vp = Path(video_path).resolve()
    trace: List[str] = []
    self_corrected = False

    def _inspect() -> tuple[int, int, float, float, float, AudioMetrics, List[QCCheck]]:
        w, h, vd, ad = _probe_video_streams(vp)
        blk = _measure_black_frame_ratio(vp, vd) if check_black_frames else 0.0
        am = analyze_audio(vp)
        a_qc = check_compliance(am, preset)
        return w, h, vd, ad, blk, am, a_qc

    w, h, vd, ad, blk, am, a_qc = _inspect()
    is_silent_broll = am.integrated_lufs <= -65.0 and am.rms_db <= -65.0
    if is_silent_broll:
        a_qc = [
            QCCheck(name="Audio Track (Silent B-Roll)", passed=True, detail="Silent B-roll bed (no vocal loudness target required)"),
            QCCheck(name="True Peak Ceiling", passed=True, detail=f"{am.true_peak_dbtp:.2f} dBTP (silent)"),
        ]
    elif auto_fix_audio and not all(c.passed for c in a_qc):
        failed_names = ", ".join(c.name for c in a_qc if not c.passed)
        trace.append(f"[Video QC Critic] Post-mux audio failed ({failed_names}: {am.integrated_lufs:.1f} LUFS / {am.true_peak_dbtp:.2f} dBTP) -> auto-remuxing lossless video with 4x True-Peak ASC Limiter...")
        if remux_audio_with_4x_limiter(vp, preset):
            self_corrected = True
            w, h, vd, ad, blk, am, a_qc = _inspect()
            trace.append(f"[Video QC Critic] Self-corrected audio bus -> {am.integrated_lufs:.1f} LUFS / {am.true_peak_dbtp:.2f} dBTP.")

    sync_ms = round(abs(vd - ad) * 1000.0, 1)
    checks: List[Dict[str, Any]] = [asdict(c) for c in a_qc]

    # Resolution check
    if expected_width and expected_height:
        res_ok = (w == expected_width and h == expected_height)
        checks.append({
            "name": "Output Resolution",
            "passed": res_ok,
            "detail": f"{w}x{h} (expected {expected_width}x{expected_height})",
        })
    else:
        checks.append({"name": "Output Resolution", "passed": (w > 0 and h > 0), "detail": f"{w}x{h}"})

    # A/V sync tolerance (<= 220ms accounts for AAC encoder priming + container packetization)
    sync_ok = sync_ms <= 250.0
    checks.append({
        "name": "A/V Stream Sync",
        "passed": sync_ok,
        "detail": f"Δ={sync_ms:.0f} ms (video {vd:.2f}s vs audio {ad:.2f}s)",
    })

    # Black frame guard
    if check_black_frames:
        blk_ok = blk < 0.85  # allows synthetic dark-bg clips while flagging 100% black corrupt renders
        checks.append({
            "name": "Visual Frame Integrity",
            "passed": blk_ok,
            "detail": f"black_ratio={blk * 100:.1f}%",
        })

    # Duration bounds (e.g. YouTube Shorts <= 59.5s)
    if min_duration_sec is not None or max_duration_sec is not None:
        lo = min_duration_sec or 0.5
        hi = max_duration_sec or 36000.0
        dur_ok = lo <= vd <= hi
        checks.append({
            "name": "Platform Duration Bound",
            "passed": dur_ok,
            "detail": f"{vd:.2f}s (allowed {lo:.1f}s–{hi:.1f}s)",
        })

    all_ok = all(bool(c["passed"]) for c in checks)
    failed_n = sum(1 for c in checks if not c["passed"])
    score = int(max(35, min(100, round(100 - failed_n * 16 - min(10.0, sync_ms / 40.0)))))
    trace.append(
        f"[Video QC Critic] {'ALL VIDEO & AUDIO GATES PASSED' if all_ok else 'WARNINGS FOUND'} — "
        f"Score {score}/100 | {w}x{h} | {vd:.2f}s (Δ={sync_ms:.0f}ms) | {am.integrated_lufs:.1f} LUFS / {am.true_peak_dbtp:.2f} dBTP."
    )
    return VideoQCReport(
        all_qc_passed=all_ok,
        quality_score=score,
        actual_width=w,
        actual_height=h,
        video_duration_sec=vd,
        audio_duration_sec=ad,
        av_sync_delta_ms=sync_ms,
        black_frame_ratio=blk,
        audio_lufs=round(am.integrated_lufs, 1),
        audio_true_peak_dbtp=round(am.true_peak_dbtp, 2),
        qc_checks=checks,
        reasoning_trace=trace,
        self_corrected=self_corrected,
    )
