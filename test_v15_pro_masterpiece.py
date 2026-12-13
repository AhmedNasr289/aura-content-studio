"""Comprehensive Live Verification Suite #12 for AURA Content Studio v15 Pro Masterpiece."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import wave
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from analyzer import get_ffmpeg_exe
from debreath import apply_surgical_debreath_array, debreath_audio_file
from vad_engine import pad_to_multiple

BASE_URL = "http://127.0.0.1:8765"


def _write_wav(path: Path, samples: np.ndarray, sr: int = 48000) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0
    return arr, sr


def _make_voice(duration_sec: float = 5.0, sr: int = 48000, f0: float = 135.0, bright: float = 1.0, amp: float = 0.28) -> np.ndarray:
    rng = np.random.default_rng(42)
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (
        0.55 * np.sin(2.0 * np.pi * f0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
        + 0.14 * bright * np.sin(2.0 * np.pi * 2400.0 * t)
        + 0.08 * bright * np.sin(2.0 * np.pi * 4200.0 * t)
    )
    # Syllabic cadence envelope with a clean pause in the middle
    env = (0.55 + 0.45 * np.sin(2.0 * np.pi * 2.8 * t)).astype(np.float32)
    sig = sig * env * amp + rng.normal(0.0, 0.002, size=n).astype(np.float32)
    return sig.astype(np.float32)


def _make_beat_track(duration_sec: float = 8.0, bpm: float = 120.0, sr: int = 48000) -> np.ndarray:
    n = int(round(duration_sec * sr))
    y = np.zeros(n, dtype=np.float32)
    step = 60.0 / bpm
    beat_idx = 0
    t_b = 0.0
    while t_b < duration_sec - 0.15:
        s0 = int(round(t_b * sr))
        klen = min(int(0.16 * sr), n - s0)
        kt = np.arange(klen, dtype=np.float32) / float(sr)
        freq = 125.0 * np.exp(-kt * 26.0) + 46.0
        phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
        kick = np.sin(phase) * np.exp(-kt * 16.0) * (0.85 if beat_idx % 4 == 0 else 0.58)
        y[s0 : s0 + klen] += kick
        t_b += step
        beat_idx += 1
    return np.clip(y, -0.95, 0.95)


def _make_video(mp4_path: Path, wav_path: Path, color: str = "0x1d4ed8", dur: float = 3.0) -> None:
    cmd = [
        get_ffmpeg_exe(), "-hide_banner", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c={color}:s=640x360:r=30:d={dur:.2f}",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", str(mp4_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Video synthesis failed: {proc.stderr[-400:]}"


def _post_multipart(path: str, fields: dict[str, str], files: dict[str, tuple[str, bytes]]) -> dict:
    boundary = "----AuraV15TestBoundary987654"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    for k, (fname, data) in files.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fname}\"\r\n"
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


def main() -> None:
    # 1. Fast /api/health + v15 metadata check
    t0 = time.perf_counter()
    with urllib.request.urlopen(BASE_URL + "/api/health", timeout=5) as r:
        health = json.loads(r.read().decode("utf-8"))
    health_ms = (time.perf_counter() - t0) * 1000.0
    assert health["status"] == "ok"
    assert int(str(health["version"]).split(".")[0]) >= 15, f"Expected v15+, got {health['version']}"
    assert health["silero_vad_available"] is True
    assert "auto_shorts_factory" in health.get("v15_features", [])
    assert health_ms < 500.0, f"Health endpoint too slow: {health_ms:.1f} ms"
    print(f"1. HEALTH_v15      : {health['version']} in {health_ms:.1f} ms | silero_vad=True OK")

    # 2. HTTP 206 Partial Content byte-range streaming + 416 + HEAD
    req_head = urllib.request.Request(BASE_URL + "/api/sfx/sfx_whoosh.wav", method="HEAD")
    with urllib.request.urlopen(req_head, timeout=10) as rh:
        assert rh.status == 200
        assert rh.headers.get("Accept-Ranges") == "bytes"
        full_len = int(rh.headers.get("Content-Length", "0"))
        assert full_len > 2048
        assert len(rh.read()) == 0

    req_206 = urllib.request.Request(BASE_URL + "/api/sfx/sfx_whoosh.wav", headers={"Range": "bytes=0-1023"})
    with urllib.request.urlopen(req_206, timeout=10) as rp:
        assert rp.status == 206, f"Expected 206, got {rp.status}"
        assert rp.headers.get("Content-Range") == f"bytes 0-1023/{full_len}"
        chunk = rp.read()
        assert len(chunk) == 1024

    try:
        req_416 = urllib.request.Request(BASE_URL + "/api/sfx/sfx_whoosh.wav", headers={"Range": f"bytes={full_len + 50}-"})
        urllib.request.urlopen(req_416, timeout=10)
        raise AssertionError("Expected HTTP 416 for unsatisfiable range")
    except urllib.error.HTTPError as exc:
        assert exc.code == 416, f"Expected 416, got {exc.code}"
    print(f"2. HTTP_206_HEAD   : HEAD=200 ({full_len}B) | Range=206 (1024B) | BadRange=416 OK")

    # 3. Silero VAD v6 mod-512 padding check (non-512-multiple odd sample length)
    odd_audio = np.zeros(16000 + 137, dtype=np.float32)
    padded = pad_to_multiple(odd_audio, 512)
    assert len(padded) % 512 == 0 and len(padded) >= len(odd_audio)
    from faster_whisper.vad import get_vad_model

    probs = np.asarray(get_vad_model()(padded), dtype=np.float32).reshape(-1)
    assert len(probs) == len(padded) // 512
    print(f"3. SILERO_PAD_512  : odd len {len(odd_audio)} -> {len(padded)} | {len(probs)} ONNX frames OK")

    with tempfile.TemporaryDirectory(prefix="aura_v15_test_") as tmp:
        tdir = Path(tmp)
        voice_wav = tdir / "raw_voice.wav"
        ref_wav = tdir / "ref_voice.wav"
        _write_wav(voice_wav, _make_voice(5.0, f0=130.0, bright=0.35, amp=0.22))
        _write_wav(ref_wav, _make_voice(5.0, f0=145.0, bright=1.60, amp=0.30))

        # 4. Teleprompter audio-only .webm mastering with remux_video=true (C3 fix!)
        tp_webm = tdir / "teleprompter_take_12345.webm"
        subprocess.run(
            [get_ffmpeg_exe(), "-hide_banner", "-y", "-loglevel", "error", "-i", str(voice_wav), "-c:a", "libopus", str(tp_webm)],
            check=True,
        )
        tp_res = _post_multipart(
            "/api/agent-master",
            {"preset": "youtube", "remux_video": "true"},
            {"audio": ("teleprompter_take_12345.webm", tp_webm.read_bytes())},
        )
        assert tp_res["is_video"] is False, "Audio-only .webm must NOT attempt video remux!"
        assert tp_res["all_qc_passed"] is True
        print(f"4. TELEPROMPTER_C3 : audio-only .webm mastered cleanly -> {tp_res['after']['integrated_lufs']:.1f} LUFS OK")

        # 5. Reference Voice Tone Matcher (save -> preview match -> delete)
        save_r = _post_multipart(
            "/api/reference-profiles",
            {"name": "v15_test_ref_profile", "notes": "Automated v15 verification"},
            {"audio": ("ref_voice.wav", ref_wav.read_bytes())},
        )
        assert save_r["profile"]["name"] == "v15_test_ref_profile"
        tm = _post_multipart(
            "/api/tone-match",
            {"reference_profile": "v15_test_ref_profile", "strength": "0.85"},
            {"audio": ("raw_voice.wav", voice_wav.read_bytes())},
        )["tone_match"]
        assert tm["similarity_predicted_pct"] >= tm["similarity_before_pct"]
        assert all(abs(g) <= 5.01 for g in tm["eq_gains_db"].values())
        del_req = urllib.request.Request(BASE_URL + "/api/reference-profiles/v15_test_ref_profile", method="DELETE")
        with urllib.request.urlopen(del_req, timeout=10) as dr:
            assert json.loads(dr.read().decode("utf-8"))["deleted"] is True
        print(
            f"5. TONE_MATCHER    : similarity {tm['similarity_before_pct']}% -> {tm['similarity_predicted_pct']}% "
            f"| {len(tm['ffmpeg_filters'])} EQ bands (±5 dB clamped) OK"
        )

        # 6. Surgical Natural De-Breath (breaths attenuated, speech & quiet room untouched!)
        sr = 48000
        rng = np.random.default_rng(7)
        sig_db = rng.normal(0.0, 0.0008, size=sr * 5).astype(np.float32)  # quiet room floor everywhere
        # Speech burst 0.3s - 1.5s and 3.1s - 4.4s (periodic harmonic voice)
        for s_start, s_end in ((0.3, 1.5), (3.1, 4.4)):
            i0, i1 = int(s_start * sr), int(s_end * sr)
            tt = np.arange(i1 - i0, dtype=np.float32) / sr
            sig_db[i0:i1] += 0.25 * (np.sin(2 * np.pi * 150 * tt) + 0.5 * np.sin(2 * np.pi * 300 * tt) + 0.25 * np.sin(2 * np.pi * 450 * tt))
        # Realistic breath inhale at 2.0s - 2.45s (smoothly filtered 650-4800 Hz airflow noise)
        b0, b1 = int(2.0 * sr), int(2.45 * sr)
        raw_noise = rng.normal(0.0, 1.0, size=b1 - b0).astype(np.float32)
        sp_n = np.fft.rfft(raw_noise)
        fr_n = np.fft.rfftfreq(len(raw_noise), d=1.0 / sr)
        bp = np.exp(-0.5 * ((np.log2(np.maximum(fr_n, 50.0) / 1900.0)) / 0.85) ** 2).astype(np.float32)
        bp[fr_n < 400.0] *= 0.08
        breath = np.fft.irfft(sp_n * bp, n=len(raw_noise)).astype(np.float32)
        breath = breath / (np.sqrt(np.mean(breath * breath)) + 1e-9) * 0.048 * np.hanning(len(breath))
        sig_db[b0:b1] += breath.astype(np.float32)

        db_in = tdir / "breath_in.wav"
        db_out = tdir / "breath_out.wav"
        _write_wav(db_in, sig_db, sr=sr)
        out_arr, b_events, _floor = apply_surgical_debreath_array(sig_db, sr=sr, min_atten_db=7.0, max_atten_db=10.0)
        db_res = debreath_audio_file(db_in, db_out)
        assert db_out.is_file() and db_out.stat().st_size > 10000
        speech_delta = 20.0 * np.log10((np.sqrt(np.mean(out_arr[int(0.5*sr):int(1.3*sr)]**2)) + 1e-9) / (np.sqrt(np.mean(sig_db[int(0.5*sr):int(1.3*sr)]**2)) + 1e-9))
        breath_delta = 20.0 * np.log10((np.sqrt(np.mean(out_arr[int(2.1*sr):int(2.35*sr)]**2)) + 1e-9) / (np.sqrt(np.mean(sig_db[int(2.1*sr):int(2.35*sr)]**2)) + 1e-9))
        room_delta = 20.0 * np.log10((np.sqrt(np.mean(out_arr[int(4.55*sr):int(4.9*sr)]**2)) + 1e-9) / (np.sqrt(np.mean(sig_db[int(4.55*sr):int(4.9*sr)]**2)) + 1e-9))
        assert db_res.breaths_detected >= 1 and len(b_events) >= 1, f"Expected breath detected, got {db_res}"
        assert breath_delta <= -4.5, f"Expected breath attenuated <=-4.5 dB, got {breath_delta:.2f} dB"
        assert abs(speech_delta) < 0.35, f"Speech must stay untouched (~0 dB), got {speech_delta:.2f} dB"
        assert abs(room_delta) < 0.35, f"Room tone must stay untouched (~0 dB), got {room_delta:.2f} dB"
        print(f"6. SURGICAL_DEBRTH : breaths={db_res.breaths_detected} | breath={breath_delta:.1f}dB | speech={speech_delta:+.2f}dB | room={room_delta:+.2f}dB OK")

        # 7. Full v15 Agentic Master (De-Breath + Dynamic Resonance + Analog Sheen + Reference Match + Perceptual Scorecard!)
        am = _post_multipart(
            "/api/agent-master",
            {
                "preset": "podcast",
                "debreath": "true",
                "dynamic_resonance_tamer": "true",
                "analog_sheen": "warm",
                "reference_profile": "studio_broadcast_u87",
            },
            {"audio": ("raw_voice.wav", voice_wav.read_bytes())},
        )
        pc = am.get("perceptual_comparison")
        assert pc is not None, "Expected perceptual_comparison scorecard in /api/agent-master response"
        assert 0 <= pc["after_score"] <= 100 and pc["naturalness_pct"] >= 50
        assert am["all_qc_passed"] is True
        print(
            f"7. PRO_MASTER_v15  : LUFS={am['after']['integrated_lufs']:.1f} | "
            f"Perceptual {pc['before_score']}->{pc['after_score']} ({pc['net_improvement']:+.1f}, {pc['verdict']}) | Nat={pc['naturalness_pct']}% OK"
        )

        # 8. One-Click Batch Season Mastering ZIP (3 episodes -> uniform LUFS + HTML QC Certificate)
        ep1, ep2, ep3 = tdir / "ep1.wav", tdir / "ep2.wav", tdir / "ep3.wav"
        _write_wav(ep1, _make_voice(3.5, amp=0.14))
        _write_wav(ep2, _make_voice(3.5, amp=0.35))
        _write_wav(ep3, _make_voice(3.5, amp=0.22))
        bs = _post_multipart(
            "/api/batch-season",
            {"preset": "podcast", "season_name": "Season1_v15", "format": "mp3"},
            {
                "file_0": ("ep1.wav", ep1.read_bytes()),
                "file_1": ("ep2.wav", ep2.read_bytes()),
                "file_2": ("ep3.wav", ep3.read_bytes()),
            },
        )
        assert bs["total_files"] == 3 and bs["passed_count"] == 3
        assert bs["lufs_spread_db"] <= 1.5, f"Season LUFS spread too wide: {bs['lufs_spread_db']}"
        with urllib.request.urlopen(BASE_URL + bs["download_url"], timeout=30) as zr:
            zpath = tdir / "season.zip"
            zpath.write_bytes(zr.read())
        with zipfile.ZipFile(zpath) as zf:
            names = zf.namelist()
            assert "SEASON_QC_REPORT.html" in names and "season_qc_summary.json" in names
            assert len([n for n in names if n.startswith("mastered/")]) == 3
        print(f"8. BATCH_SEASON    : {bs['passed_count']}/{bs['total_files']} PASS | spread={bs['lufs_spread_db']} dB | ZIP={len(names)} files OK")

        # 9. True Beat-Synced Auto-Montage (3 clips + 120 BPM drum loop + beat_sfx=true)
        beat_wav = tdir / "beat_120.wav"
        _write_wav(beat_wav, _make_beat_track(8.0, bpm=120.0))
        c1, c2, c3 = tdir / "c1.mp4", tdir / "c2.mp4", tdir / "c3.mp4"
        _make_video(c1, ep1, color="0x0ea5e9", dur=3.5)
        _make_video(c2, ep2, color="0x8b5cf6", dur=3.5)
        _make_video(c3, ep3, color="0xf97316", dur=3.5)
        mon = _post_multipart(
            "/api/montage",
            {
                "aspect_mode": "blurred_916",
                "transition": "random_pro",
                "color_grade": "teal_orange",
                "beat_sync": "true",
                "beat_grid": "every_2_beats",
                "beat_sfx": "true",
                "ken_burns": "false",
                "burn_karaoke": "false",
            },
            {
                "clip_0": ("c1.mp4", c1.read_bytes()),
                "clip_1": ("c2.mp4", c2.read_bytes()),
                "clip_2": ("c3.mp4", c3.read_bytes()),
                "music": ("beat_120.wav", beat_wav.read_bytes()),
            },
        )
        assert mon["beat_synced"] is True
        assert 114.0 <= float(mon["detected_bpm"]) <= 126.0, f"Unexpected BPM: {mon['detected_bpm']}"
        assert len(mon["beat_cut_points"]) == 2
        print(f"9. BEAT_MONTAGE    : BPM={mon['detected_bpm']} | cuts={mon['beat_cut_points']} | mode={mon['beat_sync_mode']} | {mon['lufs']} LUFS OK")

        # 10. Video Studio Rounded-Corner PiP Cutaway + Frosted Reactive Waveform Bar
        pip_png = tdir / "pip_broll.png"
        Image.new("RGB", (400, 400), (244, 63, 94)).save(pip_png)
        vs = _post_multipart(
            "/api/video-studio",
            {
                "reframe_mode": "blurred_916",
                "color_grade": "clean_studio",
                "burn_karaoke": "false",
                "auto_jumpcut": "false",
                "progress_bar": "true",
                "pip_position": "top_right",
                "pip_start_sec": "0.2",
                "waveform_overlay": "true",
                "waveform_style": "bars",
            },
            {
                "video": ("c1.mp4", c1.read_bytes()),
                "pip_media": ("pip_broll.png", pip_png.read_bytes()),
            },
        )
        assert vs["pip_applied"] is True and vs["waveform_applied"] is True
        # Pixel-verify PiP rendered visibly in top-right (non-blue rose pixels present!)
        vs_local = tdir / "vs_out.mp4"
        with urllib.request.urlopen(BASE_URL + vs["download_url"], timeout=30) as vr:
            vs_local.write_bytes(vr.read())
        frame_chk = tdir / "frame_chk.png"
        subprocess.run(
            [get_ffmpeg_exe(), "-hide_banner", "-y", "-loglevel", "error", "-ss", "1.0", "-i", str(vs_local), "-frames:v", "1", str(frame_chk)],
            check=True,
        )
        with Image.open(frame_chk) as fim:
            arr = np.asarray(fim.convert("RGB"))
        assert arr.shape[0] == 1920 and arr.shape[1] == 1080
        # Top-right PiP zone should contain strong red channel (>180) from our rose PiP image!
        tr_zone = arr[40:560, 620:1040, :]
        assert float(np.percentile(tr_zone[:, :, 0], 95)) > 170.0, "PiP cutaway was not visibly rendered!"
        print(f"10. PIP_WAVEFORM   : 1080x1920 pixel-verified PiP + Reactive Waveform | {vs['lufs']} LUFS OK")

        # 11. 1-Click Auto-Viral-Shorts Factory (1 video -> vertical Short + 1080x1920 Cover + ZIP Pack)
        long_wav = tdir / "long_voice.wav"
        _write_wav(long_wav, _make_voice(8.0, amp=0.25))
        long_mp4 = tdir / "long_ep.mp4"
        _make_video(long_mp4, long_wav, color="0x0f172a", dur=8.0)
        sf = _post_multipart(
            "/api/shorts-factory",
            {
                "max_clips": "2",
                "min_clip_sec": "3.0",
                "reframe_mode": "blurred_916",
                "color_grade": "teal_orange",
                "burn_karaoke": "true",
                "auto_jumpcut": "true",
                "thumb_theme": "crimson_impact",
            },
            {"video": ("long_ep.mp4", long_mp4.read_bytes())},
        )
        assert len(sf["clips"]) >= 1
        c0 = sf["clips"][0]
        # Verify 1080x1920 Cover PNG dimensions & ZIP pack integrity!
        with urllib.request.urlopen(BASE_URL + c0["cover_download_url"], timeout=20) as cr:
            cov_p = tdir / "cov0.png"
            cov_p.write_bytes(cr.read())
        with Image.open(cov_p) as cim:
            assert cim.size == (1080, 1920), f"Expected 1080x1920 cover, got {cim.size}"
        with urllib.request.urlopen(BASE_URL + sf["zip_download_url"], timeout=30) as szr:
            sz_p = tdir / "shorts_pack.zip"
            sz_p.write_bytes(szr.read())
        with zipfile.ZipFile(sz_p) as szf:
            snames = szf.namelist()
            assert "shorts_upload_kit.md" in snames
            assert any(n.startswith("shorts/") and n.endswith(".mp4") for n in snames)
            assert any(n.startswith("covers/") and n.endswith(".png") for n in snames)
        print(
            f"11. SHORTS_FACTORY : {len(sf['clips'])} Short(s) + 1080x1920 Cover + ZIP ({len(snames)} files) "
            f"in {sf['total_render_sec']}s OK"
        )

    print("\nALL 11 v15 PRO MASTERPIECE GATES PASSED 100%!")


if __name__ == "__main__":
    main()
