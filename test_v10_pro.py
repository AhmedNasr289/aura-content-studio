"""Live verification for AURA Voice Studio v10 (Pro Studio Release)."""

from __future__ import annotations

import json
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_voice_studio import _make_synthetic_music, _make_synthetic_voice, _write_wav
from test_v6_live import post_json, post_mp

BASE = "http://127.0.0.1:8765"


def main() -> None:
    # 1. Health v10
    h = json.loads(urllib.request.urlopen(BASE + "/api/health").read())
    assert h["status"] == "ok" and h["gtcrn_onnx_available"] is True
    print("HEALTH v10      :", h["brand"], h["version"], "OK")

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        voice = tdir / "voice.wav"
        intro = tdir / "intro.wav"
        outro = tdir / "outro.wav"
        music = tdir / "music.wav"
        _write_wav(voice, _make_synthetic_voice(duration_sec=5.0))
        _write_wav(intro, _make_synthetic_music(duration_sec=2.0))
        _write_wav(outro, _make_synthetic_music(duration_sec=2.0))
        _write_wav(music, _make_synthetic_music(duration_sec=3.0))

        # 2. GTCRN Speech-Gated 48 kHz Air + Fast Trim (1.0s to 3.5s)
        g_trim = post_mp(
            "/api/process",
            {"preset": "youtube", "denoise_mode": "gtcrn_ultra", "ai_mix": "90", "trim_start": "1.0", "trim_end": "3.5"},
            {"audio": ("voice.wav", voice.read_bytes())},
        )
        assert 2.1 <= g_trim["after"]["duration_sec"] <= 2.9, f"Unexpected GTCRN trim dur: {g_trim['after']['duration_sec']}"
        assert "Gated 48kHz Air" in g_trim["engine_used"]
        print(f"GTCRN_GATED_TRIM: dur={g_trim['after']['duration_sec']:.2f}s | {g_trim['engine_used']} OK")

        # 3. Client Broadcast QC Certificate HTML download
        cert_url = BASE + g_trim["certificate_url"]
        cert_html = urllib.request.urlopen(cert_url).read().decode("utf-8")
        assert "Broadcast QC Certificate" in cert_html and g_trim["output_filename"] in cert_html
        print("QC_CERTIFICATE  : HTML report verified OK")

        # 4. Transcribe returns clickable segments list
        tr = post_json("/api/transcribe", {"filename": g_trim["output_filename"], "language": "auto"})
        assert "segments" in tr and isinstance(tr["segments"], list)
        print(f"CLICKABLE_CUES  : segments list returned ({len(tr['segments'])} cues) OK")

        # 5. Episode Intro + Mastered Voice + Music + Outro Stitcher
        st = post_mp(
            "/api/stitch-episode",
            {"preset": "podcast", "crossfade_sec": "0.5"},
            {
                "audio": ("voice.wav", voice.read_bytes()),
                "intro": ("intro.wav", intro.read_bytes()),
                "outro": ("outro.wav", outro.read_bytes()),
                "music": ("music.wav", music.read_bytes()),
            },
        )
        assert st["after"]["duration_sec"] > 6.5
        print(f"EPISODE_STITCH  : dur={st['after']['duration_sec']:.2f}s | LUFS={st['after']['integrated_lufs']:.1f} | stages={len(st['stages_applied'])} OK")

    # 6. Workspace Stats & Cleanup API
    ws_before = json.loads(urllib.request.urlopen(BASE + "/api/workspace/stats").read())
    assert ws_before["file_count"] >= 2
    cleaned = post_json("/api/workspace/cleanup", {})
    ws_after = json.loads(urllib.request.urlopen(BASE + "/api/workspace/stats").read())
    assert cleaned["removed_files"] >= 2 and ws_after["file_count"] == 0
    print(f"WORKSPACE_CLEAN : removed {cleaned['removed_files']} files ({cleaned['freed_mb']} MB freed) -> 0 left OK")

    print("\nALL AURA VOICE STUDIO v10 PRO STUDIO TESTS PASSED!")


if __name__ == "__main__":
    main()
