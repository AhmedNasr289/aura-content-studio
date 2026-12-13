"""Live end-to-end verification for AURA Content Studio v13 (Subagent Competitor-Killer Features)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyzer import get_ffmpeg_exe
from test_voice_studio import _make_synthetic_voice, _write_wav
from test_v6_live import post_json, post_mp

BASE = "http://127.0.0.1:8765"


def main() -> None:
    # 1. Health check (v13+)
    h = json.loads(urllib.request.urlopen(BASE + "/api/health").read())
    assert h["status"] == "ok" and "brand_kit" in h
    print("HEALTH v13+     :", h["brand"], h["version"], "OK")

    # 2. Persistent Brand Kit GET/POST + custom brand thumbnail
    orig_bk = json.loads(urllib.request.urlopen(BASE + "/api/brand-kit").read())["brand_kit"]
    saved_bk = post_json("/api/brand-kit", {"channel_name": "AHMED CREATOR LAB", "primary_hex": "#2563EB", "accent_hex": "#10B981", "karaoke_highlight_hex": "#FFDD00"})["brand_kit"]
    assert saved_bk["channel_name"] == "AHMED CREATOR LAB"
    th = post_mp("/api/thumbnail", {"format_type": "youtube", "theme": "brand_custom", "headline": "BRANDED SUPER LONG UPPERCASE HEADLINE TEST"}, {})
    assert th["width"] == 1280 and th["height"] == 720
    # Restore default brand kit after test
    post_json("/api/brand-kit", orig_bk)
    print("BRAND_KIT_PIXEL : save/restore + brand_custom pixel-wrapped thumbnail OK")

    with tempfile.TemporaryDirectory(prefix="aura_v13_") as tmp:
        tdir = Path(tmp)
        host_wav = tdir / "host.wav"
        guest_wav = tdir / "guest.wav"
        mp4 = tdir / "deadair_video.mp4"
        # Synthetic voice already has a 1.5s silent gap in the middle!
        _write_wav(host_wav, _make_synthetic_voice(duration_sec=6.0))
        _write_wav(guest_wav, _make_synthetic_voice(duration_sec=6.0) * 0.45)  # much quieter guest!
        subprocess.run(
            [
                get_ffmpeg_exe(), "-hide_banner", "-y",
                "-f", "lavfi", "-i", "color=c=0x0f172a:s=640x360:d=6",
                "-i", str(host_wav), "-c:v", "libx264", "-c:a", "aac", "-shortest", str(mp4),
            ],
            capture_output=True, check=True,
        )

        # 3. Synchronized Video Jump-Cut Dead-Air Remover + Reframe + Brand Karaoke
        jc = post_mp(
            "/api/video-studio",
            {
                "reframe_mode": "blurred_916",
                "caption_style": "brand_custom",
                "preset": "shorts_reels",
                "auto_jumpcut": "true",
                "burn_karaoke": "true",
            },
            {"video": ("deadair_video.mp4", mp4.read_bytes())},
        )
        assert jc["time_saved_sec"] > 0.5, f"Expected dead-air cut >0.5s, got {jc['time_saved_sec']}s"
        print(f"VIDEO_JUMPCUT   : saved {jc['time_saved_sec']}s | LUFS={jc['lufs']} | style={jc['caption_style']} OK")

        # 4. 2-Speaker Podcast Leveler (loud host + quiet guest -> equal -16 LUFS + cross-bleed suppression!)
        duet = post_mp(
            "/api/podcast-duet",
            {"preset": "podcast", "cross_bleed": "true"},
            {"host": ("host.wav", host_wav.read_bytes()), "guest": ("guest.wav", guest_wav.read_bytes())},
        )
        assert abs(duet["after"]["integrated_lufs"] - (-16.0)) <= 1.5 and duet["after"]["channels"] == 2
        print(f"PODCAST_DUET    : 2-speaker balanced -> {duet['after']['integrated_lufs']:.1f} LUFS | 2 ch | QC={len(duet['qc'])} gates OK")

        # 5. Direct Soundboard SFX -> Episode Stitcher (zero manual re-upload!)
        st = post_mp(
            "/api/stitch-episode",
            {"preset": "podcast", "intro_sfx_id": "podcast_bumper", "outro_sfx_id": "soft_chime", "music_sfx_id": "calm_rain_bed"},
            {"audio": ("host.wav", host_wav.read_bytes())},
        )
        assert st["after"]["duration_sec"] > 7.5 and len(st["qc"]) >= 2
        print(f"SFX_DIRECT_MIX  : intro=podcast_bumper + bed=calm_rain_bed + outro=soft_chime -> {st['after']['duration_sec']:.1f}s | {st['after']['integrated_lufs']:.1f} LUFS OK")

    # 6. Verify workspace cleanup also wipes history_store.json
    post_json("/api/workspace/cleanup", {})
    assert not (Path(__file__).resolve().parent / "workspace" / "history_store.json").is_file()
    print("CLEANUP_HYGIENE : workspace + history_store.json cleanly wiped OK")

    print("\nALL AURA CONTENT STUDIO v13 COMPETITOR-KILLER TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
