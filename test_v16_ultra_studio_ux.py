"""Comprehensive Live Verification Suite #13 for AURA Content Studio v16 Ultra Recording Studio & Flagship Console."""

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

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyzer import get_ffmpeg_exe
from deplosive import apply_deplosive_array
from spectral_ai import calibrate_dynamic_sibilance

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


def _band_rms_db(x: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> float:
    n = len(x)
    spec = np.fft.rfft(x * np.hanning(n))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    mask = (freqs >= lo_hz) & (freqs <= hi_hz)
    power = float(np.mean(np.abs(spec[mask]) ** 2)) + 1e-18
    return 10.0 * float(np.log10(power))


def _make_speech(
    duration_sec: float = 5.0,
    sr: int = 48000,
    f0: float = 128.0,
    amp: float = 0.24,
    noise_std: float = 0.0003,
    hum_50_amp: float = 0.0,
    add_plosives: bool = False,
) -> np.ndarray:
    rng = np.random.default_rng(1601)
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Realistic vocal harmonic series + formant rolloff + gentle air
    sig = (
        0.52 * np.sin(2.0 * np.pi * f0 * t)
        + 0.38 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        + 0.28 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 5.0 * f0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 1250.0 * t)
        + 0.11 * np.sin(2.0 * np.pi * 2450.0 * t)
        + 0.06 * np.sin(2.0 * np.pi * 4200.0 * t)
        + 0.03 * np.sin(2.0 * np.pi * 9200.0 * t)
    )
    # Natural phrase envelope with real silent gaps so noise floor reads accurately
    env = np.zeros(n, dtype=np.float32)
    phrases = [(0.35, 1.55), (2.10, 3.30), (3.80, 4.75)]
    for s0, s1 in phrases:
        i0 = int(s0 * sr)
        i1 = min(n, int(s1 * sr))
        if i1 <= i0:
            continue
        pt = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        syll = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.4 * pt)
        fade = min(int(0.03 * sr), (i1 - i0) // 4)
        win = np.ones(i1 - i0, dtype=np.float32)
        win[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        win[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        env[i0:i1] = syll * win

    y = (sig * env * amp).astype(np.float32)
    if add_plosives:
        for t_pop in (0.36, 2.11):
            p0 = int(t_pop * sr)
            plen = int(0.058 * sr)
            if p0 + plen < n:
                pt = np.arange(plen, dtype=np.float32) / float(sr)
                burst_env = np.sin(np.pi * pt / (plen / float(sr))) ** 1.6
                pop = (0.72 * np.sin(2.0 * np.pi * 62.0 * pt) + 0.35 * np.sin(2.0 * np.pi * 88.0 * pt)) * burst_env
                y[p0 : p0 + plen] += pop.astype(np.float32)

    if noise_std > 0.0:
        y = y + rng.normal(0.0, noise_std, size=n).astype(np.float32)
    if hum_50_amp > 0.0:
        y = y + (hum_50_amp * np.sin(2.0 * np.pi * 50.0 * t) + 0.4 * hum_50_amp * np.sin(2.0 * np.pi * 100.0 * t)).astype(np.float32)
    return np.clip(y, -0.96, 0.96).astype(np.float32)


def _post_multipart(path: str, fields: dict[str, str], files: dict[str, tuple[str, bytes]]) -> dict:
    boundary = "----AuraV16UltraBoundary123456"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8")
        )
    for k, (fname, data) in files.items():
        chunks.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; filename="{fname}"\r\n'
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
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"POST {path} -> HTTP {exc.code}: {err_body}") from exc


def main() -> None:
    sr = 48000

    # 1. Health endpoint v16.0-ultra-studio-console check
    t0 = time.perf_counter()
    with urllib.request.urlopen(BASE_URL + "/api/health", timeout=5) as r:
        health = json.loads(r.read().decode("utf-8"))
    health_ms = (time.perf_counter() - t0) * 1000.0
    assert health["status"] == "ok"
    assert int(str(health["version"]).split(".")[0]) >= 16, f"Expected v16+, got {health['version']}"
    v16_feats = set(health.get("v16_features", []))
    for req_feat in (
        "ultra_recording_studio",
        "deplosive_transient_shield",
        "dynamic_sibilance_soothe",
        "serial_1176_la2a_comp",
        "oversampled_4x_true_peak_limiter",
        "eq_curve_10band",
        "flagship_console_ui",
        "command_palette",
    ):
        assert req_feat in v16_feats, f"Missing v16 feature in /api/health: {req_feat}"
    assert health_ms < 1500.0, f"Health endpoint too slow: {health_ms:.1f} ms"
    print(f"1. HEALTH_v16        : {health['version']} in {health_ms:.1f} ms | {len(v16_feats)} v16 features OK")

    # 2. De-Plosive Transient Shield empirical gate (cuts P/B pop >=9 dB, baritone vowel <=0.25 dB)
    n = int(3.0 * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    x_dp = np.zeros(n, dtype=np.float32)
    # 2 aerodynamic P/B pops at 0.45s and 1.45s (55 ms each, 65 Hz dominant)
    for t_pop in (0.45, 1.45):
        p0 = int(t_pop * sr)
        plen = int(0.055 * sr)
        pt = np.arange(plen, dtype=np.float32) / float(sr)
        w = np.sin(np.pi * pt / (plen / float(sr))) ** 1.5
        x_dp[p0 : p0 + plen] += (0.78 * np.sin(2.0 * np.pi * 65.0 * pt) * w).astype(np.float32)
    # Clean deep baritone sustained vowel at 2.00s..2.50s (f0=115 Hz + rich harmonics)
    v0, v1 = int(2.00 * sr), int(2.50 * sr)
    vt = np.arange(v1 - v0, dtype=np.float32) / float(sr)
    vw = np.ones(v1 - v0, dtype=np.float32)
    vw[:800] = np.linspace(0.0, 1.0, 800)
    vw[-800:] = np.linspace(1.0, 0.0, 800)
    x_dp[v0:v1] = (
        (0.28 * np.sin(2.0 * np.pi * 115.0 * vt) + 0.24 * np.sin(2.0 * np.pi * 230.0 * vt) + 0.16 * np.sin(2.0 * np.pi * 460.0 * vt))
        * vw
    ).astype(np.float32)

    y_dp, dp_events = apply_deplosive_array(x_dp, sr=sr)
    assert len(dp_events) >= 2, f"Expected >=2 plosive events, got {len(dp_events)}"
    p0, p1 = int(0.45 * sr), int(0.505 * sr)
    pop_drop_db = _band_rms_db(x_dp[p0:p1], sr, 30.0, 130.0) - _band_rms_db(y_dp[p0:p1], sr, 30.0, 130.0)
    vowel_rms_before = float(np.sqrt(np.mean(x_dp[v0:v1] ** 2))) + 1e-12
    vowel_rms_after = float(np.sqrt(np.mean(y_dp[v0:v1] ** 2))) + 1e-12
    vowel_delta_db = 20.0 * float(np.log10(vowel_rms_after / vowel_rms_before))
    assert pop_drop_db >= 9.0, f"Plosive drop too weak: {pop_drop_db:.2f} dB"
    assert abs(vowel_delta_db) <= 0.25, f"Baritone vowel altered: {vowel_delta_db:+.2f} dB"
    print(f"2. DEPLOSIVE_GATE    : {len(dp_events)} pops tamed (-{pop_drop_db:.1f} dB LF) | baritone vowel {vowel_delta_db:+.3f} dB OK")

    # 3. Calibrated Dynamic Sibilance Soothe gate (cuts harsh 7 kHz 'S', leaves vowel untouched)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        rng = np.random.default_rng(77)
        x_sib = _make_speech(duration_sec=4.0, sr=sr, amp=0.22, noise_std=0.0002)
        # Inject 2 harsh 7.1 kHz sibilant 'S' bursts at 0.85s and 2.55s
        for ts in (0.85, 2.55):
            i0, i1 = int(ts * sr), int((ts + 0.14) * sr)
            st = np.arange(i1 - i0, dtype=np.float32) / float(sr)
            sw = np.maximum(0.0, np.sin(np.pi * st / 0.14)) ** 1.2
            s_burst = (0.36 * np.sin(2.0 * np.pi * 7050.0 * st) + 0.22 * np.sin(2.0 * np.pi * 7450.0 * st)) * sw
            x_sib[i0:i1] += s_burst.astype(np.float32)
        sib_in = tmp / "sib_in.wav"
        sib_out = tmp / "sib_out.wav"
        _write_wav(sib_in, x_sib, sr=sr)
        plan = calibrate_dynamic_sibilance(x_sib, sr=sr)
        assert plan.sibilant_detected is True and "adynamicequalizer" in plan.ffmpeg_filter and "mode=cutabove" in plan.ffmpeg_filter
        proc = subprocess.run(
            [get_ffmpeg_exe(), "-hide_banner", "-y", "-loglevel", "error", "-i", str(sib_in), "-af", plan.ffmpeg_filter, str(sib_out)],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"Dynamic sibilance filter failed: {proc.stderr}"
        y_sib, _ = _read_wav(sib_out)
        s0, s1 = int(0.86 * sr), int(0.98 * sr)
        sib_drop_db = _band_rms_db(x_sib[s0:s1], sr, 6000.0, 8400.0) - _band_rms_db(y_sib[s0:s1], sr, 6000.0, 8400.0)
        vw0, vw1 = int(1.15 * sr), int(1.45 * sr)
        vw_delta = 20.0 * float(np.log10((float(np.sqrt(np.mean(y_sib[vw0:vw1] ** 2))) + 1e-12) / (float(np.sqrt(np.mean(x_sib[vw0:vw1] ** 2))) + 1e-12)))
        assert sib_drop_db >= 2.5, f"Dynamic sibilance cut too weak: {sib_drop_db:.2f} dB"
        assert abs(vw_delta) <= 0.45, f"Non-sibilant vowel shifted: {vw_delta:+.2f} dB"
        print(f"3. DYN_SIB_GATE      : harsh 'S' cut -{sib_drop_db:.1f} dB @ {plan.fc_hz:.0f} Hz | vowel {vw_delta:+.2f} dB OK")

        # 4. Clean Treated Studio (-66 dB floor) Ultra Auto-Master -> off denoise (100% air preserved) + 10-band curves
        clean_wav = tmp / "clean_studio.wav"
        _write_wav(clean_wav, _make_speech(duration_sec=5.0, sr=sr, amp=0.22, noise_std=0.00025), sr=sr)
        t_clean = time.perf_counter()
        res_clean = _post_multipart(
            "/api/agent-master",
            {"preset": "youtube", "ultra_studio": "true"},
            {"audio": ("clean_studio.wav", clean_wav.read_bytes())},
        )
        dt_clean = time.perf_counter() - t_clean
        assert res_clean["all_qc_passed"] is True, f"Clean Ultra QC failed: {res_clean['qc']}"
        assert res_clean["ultra_studio"] is True
        assert res_clean["final_options"]["denoise_mode"] == "off", f"Expected off denoise on clean booth, got {res_clean['final_options']['denoise_mode']}"
        assert abs(res_clean["after"]["integrated_lufs"] - (-14.0)) <= 1.0
        assert res_clean["after"]["true_peak_dbtp"] <= -1.0
        pc_clean = res_clean["perceptual_comparison"]
        assert pc_clean is not None
        assert len(pc_clean["before_curve_10"]) == 10 and len(pc_clean["after_curve_10"]) == 10
        assert len(pc_clean["target_curve_10"]) == 10 and len(pc_clean["band_centers_hz"]) == 10
        assert pc_clean["naturalness_pct"] >= 80
        print(
            f"4. CLEAN_ULTRA_OK    : {dt_clean:.1f}s | denoise=off (air safe) | {res_clean['after']['integrated_lufs']:.1f} LUFS / {res_clean['after']['true_peak_dbtp']:.2f} dBTP | "
            f"perceptual {pc_clean['before_score']}->{pc_clean['after_score']} ({pc_clean['net_improvement']:+.1f}) | 10-band OK"
        )

        # 5. Noisy Room (-44 dB hiss + 50 Hz hum + mic pops) Ultra Auto-Master -> gtcrn_ensemble + plosives tamed + QC PASS
        noisy_wav = tmp / "noisy_podcast.wav"
        _write_wav(
            noisy_wav,
            _make_speech(duration_sec=5.0, sr=sr, amp=0.20, noise_std=0.006, hum_50_amp=0.014, add_plosives=True),
            sr=sr,
        )
        t_noisy = time.perf_counter()
        res_noisy = _post_multipart(
            "/api/agent-master",
            {"preset": "podcast", "ultra_studio": "true"},
            {"audio": ("noisy_podcast.wav", noisy_wav.read_bytes())},
        )
        dt_noisy = time.perf_counter() - t_noisy
        assert res_noisy["all_qc_passed"] is True, f"Noisy Ultra QC failed: {res_noisy['qc']}"
        assert res_noisy["ultra_studio"] is True
        assert res_noisy["final_options"]["denoise_mode"] in ("gtcrn_ensemble", "gtcrn_ultra"), (
            f"Expected neural hybrid/ultra on noisy room, got {res_noisy['final_options']['denoise_mode']}"
        )
        assert res_noisy["plosives_tamed"] >= 1, f"Expected plosives_tamed>=1, got {res_noisy['plosives_tamed']}"
        assert abs(res_noisy["after"]["integrated_lufs"] - (-16.0)) <= 1.0
        assert res_noisy["after"]["true_peak_dbtp"] <= -1.0
        pc_noisy = res_noisy["perceptual_comparison"]
        assert pc_noisy["net_improvement"] > 0, f"Expected positive perceptual improvement, got {pc_noisy}"
        print(
            f"5. NOISY_ULTRA_OK    : {dt_noisy:.1f}s | {res_noisy['final_options']['denoise_mode']} | plosives={res_noisy['plosives_tamed']} | "
            f"{res_noisy['after']['integrated_lufs']:.1f} LUFS / {res_noisy['after']['true_peak_dbtp']:.2f} dBTP | +{pc_noisy['net_improvement']:.1f} pts OK"
        )

        # 6. Level Invariance Gate (Quiet -28 LUFS vs Hot -10 LUFS on Shorts -13 LUFS hot target)
        quiet_wav = tmp / "quiet_in.wav"
        hot_wav = tmp / "hot_in.wav"
        _write_wav(quiet_wav, _make_speech(duration_sec=4.5, sr=sr, amp=0.055, noise_std=0.00015), sr=sr)
        _write_wav(hot_wav, _make_speech(duration_sec=4.5, sr=sr, amp=0.42, noise_std=0.0003), sr=sr)
        res_q = _post_multipart(
            "/api/agent-master",
            {"preset": "shorts_reels", "ultra_studio": "true"},
            {"audio": ("quiet_in.wav", quiet_wav.read_bytes())},
        )
        res_h = _post_multipart(
            "/api/agent-master",
            {"preset": "shorts_reels", "ultra_studio": "true"},
            {"audio": ("hot_in.wav", hot_wav.read_bytes())},
        )
        assert res_q["all_qc_passed"] is True and res_h["all_qc_passed"] is True
        lufs_q = res_q["after"]["integrated_lufs"]
        lufs_h = res_h["after"]["integrated_lufs"]
        spread = abs(lufs_q - lufs_h)
        assert abs(lufs_q - (-13.0)) <= 1.0 and abs(lufs_h - (-13.0)) <= 1.0
        assert res_q["after"]["true_peak_dbtp"] <= -1.0 and res_h["after"]["true_peak_dbtp"] <= -1.0
        assert spread <= 0.8, f"Level invariance spread too large: quiet={lufs_q:.2f}, hot={lufs_h:.2f}"
        print(
            f"6. LEVEL_INVAR_OK    : Quiet({res_q['before']['integrated_lufs']:.1f}->{lufs_q:.1f}) vs "
            f"Hot({res_h['before']['integrated_lufs']:.1f}->{lufs_h:.1f}) | spread={spread:.2f} dB | QC PASS OK"
        )

    # 7. Flagship Mastering Console UI/UX DOM & CSS Gate
    with urllib.request.urlopen(BASE_URL + "/", timeout=10) as resp_html:
        html = resp_html.read().decode("utf-8")
    for token in (
        'id="masterCertificateCard"',
        'id="eqCurveCanvas"',
        'id="cmdPaletteModal"',
        'id="masteringProgressConsole"',
        'id="qualityTierBar"',
        'id="rackTone"',
        'id="rackDenoise"',
        'id="rackProfiles"',
        'id="rackProduction"',
        'id="rackVideoFx"',
        'id="vuClipLed"',
        'id="vuPeakHold"',
        'id="vuDbReadout"',
        'id="wavePlayheadA"',
        'id="wavePlayheadB"',
        'id="thAspectBadge"',
        'class="prompter-eyeline"',
        "Plus Jakarta Sans",
        ".presets { display: grid; grid-template-columns: repeat(3, 1fr);",
        "grid-template-columns: repeat(3, 1fr); gap: 5px;",
        "function renderMasterCertificate(",
        "function renderEqCurveCanvas(",
        "function openCmdPalette(",
    ):
        assert token in html, f"Missing v16 Console UX token in served HTML: {token}"
    print("7. CONSOLE_UX_GATE   : All 23 v16 Flagship Console DOM, CSS & JS tokens verified live OK")

    # Clean workspace
    for f in (Path(__file__).resolve().parent / "workspace").iterdir():
        if f.is_file():
            f.unlink(missing_ok=True)
    print("\nALL 7 AURA v16 ULTRA RECORDING STUDIO & FLAGSHIP CONSOLE CHECKS PASSED!")


if __name__ == "__main__":
    main()
