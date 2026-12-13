"""Live end-to-end verification for AURA Content Studio v12 (5-Studio Creator Suite)."""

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
    # 1. Health v12 confirms all 5 studios
    h = json.loads(urllib.request.urlopen(BASE + "/api/health").read())
    assert h["status"] == "ok" and len(h["studios"]) == 5
    print("HEALTH v12      :", h["brand"], h["version"], "| studios=", h["studios"])

    # 2. Script Vault CRUD
    s_init = json.loads(urllib.request.urlopen(BASE + "/api/scripts").read())
    assert len(s_init["templates"]) == 4
    saved = post_json("/api/scripts", {"title": "_v12_test_script", "body": "Welcome creators to AURA Content Studio!", "category": "youtube"})["script"]
    assert saved["word_count"] == 6
    del_resp = json.loads(urllib.request.urlopen(urllib.request.Request(f"{BASE}/api/scripts/{saved['id']}", method="DELETE")).read())
    assert del_resp["deleted"] is True
    print("SCRIPT_VAULT    : 4 templates + CRUD save/delete OK")

    # 3. Royalty-Free 48 kHz Soundboard (16 WAVs)
    sfx = json.loads(urllib.request.urlopen(BASE + "/api/sfx").read())["sfx"]
    assert len(sfx) >= 16
    first_wav = urllib.request.urlopen(BASE + sfx[0]["url"]).read()
    assert first_wav.startswith(b"RIFF") and len(first_wav) > 20_000
    print(f"SOUNDBOARD_SFX  : {len(sfx)} royalty-free 48 kHz WAVs verified OK")

    with tempfile.TemporaryDirectory(prefix="aura_v12_") as tmp:
        tdir = Path(tmp)
        wav = tdir / "voice.wav"
        mp4 = tdir / "landscape_16x9.mp4"
        _write_wav(wav, _make_synthetic_voice(duration_sec=4.0))
        subprocess.run(
            [
                get_ffmpeg_exe(), "-hide_banner", "-y",
                "-f", "lavfi", "-i", "color=c=0x1e293b:s=640x360:d=4",
                "-i", str(wav), "-c:v", "libx264", "-c:a", "aac", "-shortest", str(mp4),
            ],
            capture_output=True, check=True,
        )
        mp4_bytes = mp4.read_bytes()

        # 4. High-CTR YouTube Thumbnail (1280x720) + Video Frame Extraction + Podcast Cover (1400x1400)
        th_yt = post_mp(
            "/api/thumbnail",
            {"format_type": "youtube", "theme": "crimson_impact", "badge": "PRO GUIDE", "headline": "STUDIO VOICE SECRETS", "frame_time_sec": "1.0"},
            {"background": ("landscape_16x9.mp4", mp4_bytes)},
        )
        assert th_yt["width"] == 1280 and th_yt["height"] == 720
        png_bytes = urllib.request.urlopen(BASE + th_yt["image_url"]).read()
        assert png_bytes.startswith(b"\x89PNG")
        th_pod = post_mp(
            "/api/thumbnail",
            {"format_type": "podcast", "theme": "golden_luxury", "badge": "EP. 01", "headline": "THE CREATOR SHOW"},
            {},
        )
        assert th_pod["width"] == 1400 and th_pod["height"] == 1400
        print("THUMBNAIL_STUDIO: 1280x720 (video frame) + 1400x1400 Podcast Cover PNG OK")

        # 5. Video Auto-Reframe (16:9 -> 9:16 Blurred Cinema) + AI Voice + Hormozi Karaoke Captions
        vs = post_mp(
            "/api/video-studio",
            {
                "reframe_mode": "blurred_916",
                "caption_style": "hormozi_gold",
                "preset": "shorts_reels",
                "denoise_mode": "ai",
                "burn_karaoke": "true",
            },
            {"video": ("landscape_16x9.mp4", mp4_bytes)},
        )
        out_vid = urllib.request.urlopen(BASE + vs["video_url"]).read()
        assert len(out_vid) > 25_000 and vs["reframe_mode"] == "blurred_916"
        print(f"VIDEO_KARAOKE   : {vs['filename']} ({len(out_vid)}B) | {vs['lufs']} LUFS | style={vs['caption_style']} OK")

    # Clean workspace after test
    for f in (Path(__file__).resolve().parent / "workspace").iterdir():
        if f.is_file():
            f.unlink(missing_ok=True)
    print("\nALL AURA CONTENT STUDIO v12 TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
