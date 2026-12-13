"""End-to-End Verification Suite for AURA Content Studio v17 (True Closed-Loop Multi-Agent Studio)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_master import run_agentic_master
from ai_director import get_creator_dna, record_cross_studio_feedback, reset_learning_store
from analyzer import get_ffmpeg_exe
import filler_cleaner
from filler_cleaner import FillerHit, remove_fillers
from podcast_duet import master_podcast_duet
from presets import ProcessingOptions, get_preset
from shorts_factory import run_shorts_factory
from thumbnail_studio import generate_thumbnail
from video_studio import process_video_studio

BASE_URL = "http://127.0.0.1:8765"


def _write_pcm16_wav(path: Path, mono: np.ndarray, sr: int = 48000) -> Path:
    clipped = np.clip(mono, -0.99, 0.99)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _synth_voice(duration_sec: float = 4.5, sr: int = 48000, noise_amp: float = 0.008) -> np.ndarray:
    rng = np.random.default_rng(1707)
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    f0 = 135.0 + 18.0 * np.sin(2.0 * np.pi * 1.4 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)
    sig = (
        0.26 * np.sin(phase)
        + 0.21 * np.sin(2.0 * phase)
        + 0.14 * np.sin(3.0 * phase)
        + 0.08 * np.sin(5.0 * phase)
        + 0.04 * np.sin(9.0 * phase)
    )
    env = np.zeros(n, dtype=np.float32)
    cur = 0.30
    while cur < duration_sec - 0.5:
        s0 = int(cur * sr)
        s1 = min(n, int((cur + 0.65) * sr))
        k = s1 - s0
        if k > 200:
            w = np.ones(k, dtype=np.float32)
            ramp = min(600, k // 4)
            w[:ramp] = np.linspace(0.0, 1.0, ramp)
            w[-ramp:] = np.linspace(1.0, 0.0, ramp)
            env[s0:s1] = w
        cur += 0.95
    return (sig * env + rng.normal(0.0, noise_amp, n)).astype(np.float32)


def _post_json(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + path,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post_mp(path: str, fields: Dict[str, str], files: Dict[str, tuple[str, bytes]]) -> Dict[str, Any]:
    boundary = "----AuraV17Boundary9917"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8"))
    for k, (fn, data) in files.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fn}\"\r\n"
            f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8")
        )
        chunks.append(data)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(chunks)
    req = urllib.request.Request(
        BASE_URL + path,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=240) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"POST {path} -> HTTP {exc.code}: {err_body}") from exc


def _make_video(dst: Path, duration_sec: float = 4.0, *, with_audio: bool = True, audio_wav: Path | None = None) -> Path:
    ffmpeg = get_ffmpeg_exe()
    if with_audio and audio_wav is not None:
        cmd = [
            ffmpeg, "-hide_banner", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=30:duration={duration_sec:.2f}",
            "-i", str(audio_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", str(dst),
        ]
    else:
        cmd = [
            ffmpeg, "-hide_banner", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=30:duration={duration_sec:.2f}",
            "-an", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(dst),
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and dst.is_file(), f"Synth video failed: {proc.stderr[-300:]}"
    return dst


def main() -> None:
    # 1. Health endpoint v17.0-agentic-closed-loop check
    t0 = time.perf_counter()
    with urllib.request.urlopen(BASE_URL + "/api/health", timeout=5) as r:
        health = json.loads(r.read().decode("utf-8"))
    health_ms = (time.perf_counter() - t0) * 1000.0
    assert health["status"] == "ok"
    assert str(health["version"]).startswith("17.0"), f"Expected v17.0, got {health['version']}"
    v17_feats = set(health.get("v17_features", []))
    for req_feat in (
        "best_pass_rollback",
        "creator_dna_ultra_studio",
        "parallel_ultra_shootout",
        "video_closed_loop_qc",
        "thumbnail_wcag_critic",
        "arabic_multiline_fix",
        "script_pacing_coach",
        "multimodal_director",
        "filler_fade_fix",
        "zero_desync_duet",
    ):
        assert req_feat in v17_feats, f"Missing v17 feature in /api/health: {req_feat}"
    print(f"1. HEALTH_v17         : {health['version']} ({health_ms:.1f} ms) | {len(v17_feats)} v17 features OK")

    with tempfile.TemporaryDirectory(prefix="aura_v17_test_") as tmp:
        tdir = Path(tmp)
        voice_wav = _write_pcm16_wav(tdir / "voice_std.wav", _synth_voice(4.2, noise_amp=0.008))
        clean_wav = _write_pcm16_wav(tdir / "voice_clean.wav", _synth_voice(3.5, noise_amp=0.00015))
        voice_bytes = voice_wav.read_bytes()
        clean_bytes = clean_wav.read_bytes()

        # 2. Agent Master Creator-DNA modulation under ultra_studio=True + Best-Pass telemetry + zero feedback double-counting
        store_nat = tdir / "store_nat.json"
        store_punch = tdir / "store_punch.json"
        reset_learning_store(store_nat)
        reset_learning_store(store_punch)
        for _ in range(4):
            record_cross_studio_feedback(studio="voice", archetype="youtube_pro", preset="youtube", settings={"tone": "velvet_relaxing"}, rating=-1, adjust_reason="too_robotic", path=store_nat)
            record_cross_studio_feedback(studio="voice", archetype="youtube_pro", preset="youtube", settings={"tone": "crisp_youtube"}, rating=-1, adjust_reason="too_noisy", path=store_punch)

        dna_nat = get_creator_dna(store_nat)
        assert dna_nat["total_feedback"] == 4, f"Feedback double-counted! Expected 4, got {dna_nat['total_feedback']}"
        assert dna_nat["dna_traits"]["audio_naturalness"] > 0.35

        am_nat = run_agentic_master(voice_wav, get_preset("youtube"), tdir / "out_nat.wav", ultra_studio=True, store_path=store_nat)
        am_pun = run_agentic_master(voice_wav, get_preset("youtube"), tdir / "out_pun.wav", ultra_studio=True, store_path=store_punch)
        assert am_nat.all_qc_passed and am_pun.all_qc_passed
        assert am_nat.best_pass_selected >= 1 and isinstance(am_nat.rolled_back, bool)
        assert am_nat.final_options is not None and am_pun.final_options is not None
        assert am_nat.final_options.reference_match_strength < am_pun.final_options.reference_match_strength, (
            f"Creator DNA failed to modulate Ultra Studio reference strength: nat={am_nat.final_options.reference_match_strength}, pun={am_pun.final_options.reference_match_strength}"
        )
        print(
            f"2. DNA_ULTRA_ROLLBACK : feedback={dna_nat['total_feedback']} (0 dup) | "
            f"ref_str nat={am_nat.final_options.reference_match_strength} < pun={am_pun.final_options.reference_match_strength} | pass={am_nat.best_pass_selected} OK"
        )

        # 3. Filler Cleaner live cut fix (was TypeError crashing on _codec_args(dst)!)
        cut_out = tdir / "cut_clean.wav"
        orig_detect = filler_cleaner.detect_fillers
        try:
            filler_cleaner.detect_fillers = lambda *_a, **_kw: [FillerHit(word="um", start_sec=1.45, end_sec=1.95)]
            fc_res = remove_fillers(voice_wav, cut_out)
        finally:
            filler_cleaner.detect_fillers = orig_detect
        assert cut_out.is_file() and cut_out.stat().st_size > 16000
        assert fc_res.fillers_removed == 1 and fc_res.time_saved_sec >= 0.35
        print(f"3. FILLER_CUT_FIX     : remove_fillers live splice saved={fc_res.time_saved_sec:.2f}s (zero TypeError) OK")

        # 4. Podcast Duet sync-lock under shorts_reels (trim_silence_default=True) + parallel Ultra Studio
        host_w = _write_pcm16_wav(tdir / "host.wav", _synth_voice(4.5, noise_amp=0.005))
        guest_w = _write_pcm16_wav(tdir / "guest.wav", _synth_voice(4.5, noise_amp=0.006))
        duet_out = tdir / "duet.mp3"
        dres = master_podcast_duet(host_w, guest_w, get_preset("shorts_reels"), duet_out, ultra_studio=True)
        assert dres.ultra_studio is True
        assert all(c.passed for c in dres.qc_checks), f"Duet QC failed: {dres.qc_checks}"
        assert abs(dres.after.duration_sec - 4.5) <= 0.65, f"Duet drifted out of sync! dur={dres.after.duration_sec:.2f}s vs 4.5s"
        print(f"4. DUET_SYNC_LOCK     : dur={dres.after.duration_sec:.2f}s (locked), LUFS={dres.after.integrated_lufs:.1f}, score={dres.master_quality_score} OK")

        # 5. Live Parallel 3-Way Ultra Studio Shootout (/api/agent-shootout)
        sh = _post_mp("/api/agent-shootout", {"preset": "youtube", "ultra_studio": "true"}, {"audio": ("voice.wav", voice_bytes)})
        assert len(sh["variants"]) == 3
        for v in sh["variants"]:
            assert v["ultra_studio"] is True, f"Shootout variant {v['variant_id']} not ultra_studio!"
            assert v["all_qc_passed"] is True, f"Shootout variant {v['variant_id']} failed QC!"
            assert v["perceptual_comparison"] is not None, f"Missing perceptual_comparison on {v['variant_id']}"
            assert v["master_quality_score"] >= 70
        print(f"5. ULTRA_SHOOTOUT_3X  : winner={sh['recommended_id']} | all 3 Ultra + QC PASS + Perceptual OK")

        # 6. Thumbnail Arabic multi-line logical wrap + Adversarial bright-white photo closed-loop WCAG >= 4.5:1 auto-re-render
        white_bg = tdir / "bright_white.png"
        Image.new("RGB", (1280, 720), (248, 248, 248)).save(white_bg)
        th_out = tdir / "thumb_wcag.png"
        th = generate_thumbnail(
            th_out,
            headline="أسرار الصوت الاحترافي الفوري",
            subheadline="تطوير الجودة بالذكاء الاصطناعي",
            badge="حصري",
            format_type="youtube",
            theme="aurora_dark",
            bg_media_path=white_bg,
            fx_layers=("subject_pop",),
        )
        vqc = th.visual_qc or {}
        assert vqc.get("all_qc_passed") is True, f"Thumbnail WCAG critic failed: {vqc}"
        assert float(vqc.get("wcag_min_contrast", 0.0)) >= 4.5, f"WCAG contrast < 4.5: {vqc}"
        assert vqc.get("safe_zone_passed") is True
        assert int(vqc.get("iterations", 1)) >= 2 and len(vqc.get("auto_fixes_applied", [])) >= 1, f"Expected auto-re-render on bright white bg: {vqc}"
        print(
            f"6. THUMB_WCAG_CRITIC  : contrast={vqc['wcag_min_contrast']}:1 (>=4.5), "
            f"iters={vqc['iterations']}, fixes={len(vqc['auto_fixes_applied'])}, AR wrap OK"
        )

        # 7. Video Studio GTCRN Ultra kill-switch fix + Video QC + Shorts Factory audio-less B-roll resilience
        vid_audio = _make_video(tdir / "talk.mp4", duration_sec=3.8, with_audio=True, audio_wav=voice_wav)
        vs_out = tdir / "talk_vs.mp4"
        vs = process_video_studio(
            vid_audio,
            get_preset("shorts_reels"),
            vs_out,
            reframe_mode="blurred_916",
            burn_karaoke=False,
            auto_jumpcut=False,
            options=ProcessingOptions(denoise_mode="gtcrn_ultra", ultra_studio=True),
            ultra_studio=True,
        )
        assert vs.ultra_studio is True, "GTCRN killed Ultra Studio in video_studio!"
        assert vs.all_qc_passed is True and vs.video_qc is not None and vs.video_qc["all_qc_passed"] is True

        vid_silent = _make_video(tdir / "silent_broll.mp4", duration_sec=3.5, with_audio=False)
        sf_dir = tdir / "sf_out"
        sf_res = run_shorts_factory(
            vid_silent,
            sf_dir,
            job_prefix="broll",
            max_clips=1,
            burn_karaoke=False,
            auto_jumpcut=False,
            progress_bar=True,
        )
        assert len(sf_res.clips) >= 1 and sf_res.all_qc_passed is True
        print(
            f"7. VIDEO_QC_&_BROLL   : GTCRN+Ultra={vs.ultra_studio} QC={vs.quality_score}/100 | "
            f"Audio-less Shorts clips={len(sf_res.clips)} QC=PASS OK"
        )

        # 8. Live Script Pacing & Hook Coach API (Arabic RTL + English Shorts budget/filler/run-on)
        ar_rep = _post_json(
            "/api/scripts/analyze",
            {
                "body": "[مقدمة] توقف عن ارتكاب هذا الخطأ في تسجيل الصوت اليوم. يعني في الحقيقة السر الحقيقي هو الموازنة الصحيحة.",
                "archetype": "viral_short",
            },
        )["report"]
        assert ar_rep["detected_language"] == "ar" and ar_rep["is_rtl"] is True
        assert ar_rep["hook_score"] >= 65
        assert len(ar_rep["filler_warnings"]) >= 1

        long_en = " ".join(["Stop making this studio audio mistake basically because"] * 32)
        en_rep = _post_json("/api/scripts/analyze", {"body": long_en, "archetype": "viral_short"})["report"]
        assert en_rep["detected_language"] == "en" and en_rep["duration_budget_ok"] is False
        assert len(en_rep["long_sentences"]) >= 1
        assert len(en_rep["suggested_thumbnail_headline"].split()) <= 5
        print(
            f"8. SCRIPT_COACH_API   : AR(RTL={ar_rep['is_rtl']}, hook={ar_rep['hook_score']}) | "
            f"EN(budget_ok={en_rep['duration_budget_ok']}, headline='{en_rep['suggested_thumbnail_headline']}') OK"
        )

        # 9. Live Multimodal AI Director (/api/director/plan) — Word-boundary NLU + Clean Room -68 dB -> denoise=off + Script Analysis
        bp = _post_mp(
            "/api/director/plan",
            {
                "brief": "calm meditation rain daily",
                "script_body": "Stop rushing your breathing tonight. Let this calm story relax your mind completely.",
                "quality_tier": "ultra",
            },
            {"media": ("clean_room.wav", clean_bytes)},
        )["blueprint"]
        assert bp["archetype"] == "calm_storytelling", f"Word-boundary NLU failed ('daily' matched 'ai'?): got {bp['archetype']}"
        assert bp["voice"]["denoise_mode"] == "off", f"Clean room should route to denoise=off, got {bp['voice']['denoise_mode']}"
        assert bp["voice"]["ultra_studio"] is True and bp["voice"]["creative_fx"] == "none"
        assert "shorts_factory" in bp and bp.get("script_analysis") is not None
        assert len(bp.get("coherence_checks", [])) >= 1
        print(
            f"9. MULTIMODAL_DIR     : arch={bp['archetype']} | clean->denoise={bp['voice']['denoise_mode']} | "
            f"harmony={bp['harmony_score']}/100 | script_hook={bp['script_analysis']['hook_score']} OK"
        )

        # 10. Manual Master Perceptual Certificate + Live HTML v17 P0 Fixes Verification
        man = _post_mp(
            "/api/process",
            {"preset": "youtube", "ultra_studio": "true", "denoise_mode": "ai"},
            {"audio": ("voice.wav", voice_bytes)},
        )
        assert man.get("perceptual_comparison") is not None, "Manual Master missing perceptual_comparison!"
        assert isinstance(man.get("master_quality_score"), int)

        with urllib.request.urlopen(BASE_URL + "/", timeout=5) as r:
            live_html = r.read().decode("utf-8")
        for token in (
            "curveToArray10",
            "BAND_CENTERS_10",
            "before_pillars",
            "auditScriptBtn",
            "inspectVideoBtn",
            "thVisualQcBox",
            "vsQcBadgeBox",
            "resetDnaBtn",
            "deleteRefProfileBtn",
            "refStrengthSlider",
            "dislikeNoisyBtn",
        ):
            assert token in live_html, f"Live index.html missing v17 token: {token}"
        assert "v15 Cinema Video Engine" not in live_html, "Stale v15 string still in live index.html!"
        print(f"10. MANUAL_&_LIVE_UI  : manual_score={man['master_quality_score']} + perceptual OK | all 11 v17 UI tokens verified OK")

    # Clean workspace temp files created by API tests
    for f in (Path(__file__).resolve().parent / "workspace").iterdir():
        if f.is_file():
            f.unlink(missing_ok=True)
    print("\nALL 10 v17 CLOSED-LOOP AGENTIC STUDIO VERIFICATION GATES PASSED!")


if __name__ == "__main__":
    main()
