"""Exhaustive cross-feature combinatorial verification for AURA Voice Studio."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyzer import get_ffmpeg_exe
from test_voice_studio import _make_synthetic_music, _make_synthetic_voice, _write_wav
from test_v6_live import post_mp

BASE = "http://127.0.0.1:8765"


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="aura_combos_") as tmp:
        tdir = Path(tmp)
        wav = tdir / "voice.wav"
        mus = tdir / "music.wav"
        mp4 = tdir / "video.mp4"
        _write_wav(wav, _make_synthetic_voice(duration_sec=4.5))
        _write_wav(mus, _make_synthetic_music(duration_sec=3.0))
        subprocess.run(
            [
                get_ffmpeg_exe(), "-hide_banner", "-y",
                "-f", "lavfi", "-i", "color=c=0x111622:s=320x180:d=4",
                "-i", str(wav), "-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(mp4),
            ],
            capture_output=True, check=True,
        )
        wb = wav.read_bytes()
        mb = mus.read_bytes()
        vb = mp4.read_bytes()

        # 1. All 6 Noise Engines x Rotating Tones & Targets
        engine_combos = [
            ("gtcrn_ultra", "velvet_relaxing", "relaxing_story"),
            ("ai", "natural", "audiobook"),
            ("ai_extreme", "crisp_youtube", "voicememo"),
            ("nlm", "warm_radio", "podcast"),
            ("fft", "crisp_youtube", "shorts_reels"),
            ("off", "natural", "course_tutorial"),
        ]
        for mode, tone, preset in engine_combos:
            r = post_mp(
                "/api/process",
                {"preset": preset, "denoise_mode": mode, "tone": tone, "ai_mix": "75"},
                {"audio": ("voice.wav", wb)},
            )
            assert r["after"]["integrated_lufs"] > -30.0
            print(f"COMBO {mode:11s} + {tone:15s} + {preset:15s}: LUFS={r['after']['integrated_lufs']:5.1f} OK")

        # 2. All 8 Creative FX
        for fx in ("none", "velvet_studio", "meditation_calm", "cinematic_trailer", "radio_host", "asmr_intimate", "vintage_vinyl", "walkie_talkie"):
            r = post_mp(
                "/api/process",
                {"preset": "youtube", "denoise_mode": "ai", "creative_fx": fx},
                {"audio": ("voice.wav", wb)},
            )
            assert r["after"]["integrated_lufs"] > -30.0
        print("COMBO ALL_8_FX    : 8/8 creative FX passed OK")

        # 3. GTCRN + Background Music Auto-Ducking (regression test for combo fix!)
        r_mix = post_mp(
            "/api/process",
            {"preset": "podcast", "denoise_mode": "gtcrn_ultra", "tone": "velvet_relaxing", "ai_mix": "80"},
            {"audio": ("voice.wav", wb), "music": ("music.wav", mb)},
        )
        assert "gtcrn_deep_onnx" in r_mix["engine_used"] and r_mix["after"]["channels"] == 2
        print(f"COMBO GTCRN+MUSIC : {r_mix['engine_used']} | 2 ch | LUFS={r_mix['after']['integrated_lufs']:.1f} OK")

        # 4. GTCRN + Stereo Calm FX + Pitch + Speed + Trim + Export Formats
        for fmt in ("wav", "mp3", "flac", "m4a"):
            r_all = post_mp(
                "/api/process",
                {
                    "preset": "relaxing_story",
                    "denoise_mode": "gtcrn_ultra",
                    "tone": "velvet_relaxing",
                    "creative_fx": "meditation_calm",
                    "pitch_semitones": "-1.0",
                    "speed": "0.95",
                    "trim_start": "0.5",
                    "trim_end": "3.5",
                    "format": fmt,
                },
                {"audio": ("voice.wav", wb)},
            )
            assert r_all["after"]["channels"] == 2 and r_all["output_filename"].endswith(f".{fmt}")
        print("COMBO GTCRN+FX+PS+TRIM x 4 FORMATS: wav/mp3/flac/m4a passed OK")

        # 5. GTCRN + Lossless MP4 Video Remux
        r_vid = post_mp(
            "/api/process",
            {"preset": "youtube", "denoise_mode": "gtcrn_ultra", "tone": "velvet_relaxing", "remux_video": "true"},
            {"audio": ("video.mp4", vb)},
        )
        assert r_vid["is_video"] is True and "gtcrn_deep_onnx" in r_vid["engine_used"]
        print(f"COMBO GTCRN+VIDEO : {r_vid['engine_used']} | LUFS={r_vid['after']['integrated_lufs']:.1f} OK")

        # 6. Agentic Auto-Master + Creative FX + History Job Reload (/api/job/<id>)
        r_ag = post_mp(
            "/api/agent-master",
            {"preset": "relaxing_story", "creative_fx": "velvet_studio"},
            {"audio": ("voice.wav", wb)},
        )
        reloaded = json.loads(urllib.request.urlopen(f"{BASE}/api/job/{r_ag['job_id']}").read())
        assert reloaded["job_id"] == r_ag["job_id"] and reloaded["output_filename"] == r_ag["output_filename"]
        print(f"COMBO AGENTIC+JOB : job {r_ag['job_id']} mastered & reloaded OK")

    for f in (Path(__file__).resolve().parent / "workspace").iterdir():
        if f.is_file():
            f.unlink(missing_ok=True)
    print("\nALL CROSS-FEATURE COMBINATION TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
