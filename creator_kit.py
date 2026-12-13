"""1-Click Creator Content Pack Generator (YouTube, Podcast, Reels/Shorts copy)."""

from __future__ import annotations

import re
from typing import Any, Dict, List


def _extract_hooks(transcript: str, max_hooks: int = 3) -> List[str]:
    cleaned = re.sub(r"\s+", " ", transcript).strip()
    if not cleaned:
        return [
            "Studio-mastered voice clip ready for publication.",
            "Crystal-clear AI denoised audio mastered to broadcast standards.",
        ]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?؟])\s+", cleaned) if len(s.strip()) >= 18]
    if not sentences:
        return [cleaned[:140]]
    # Pick punchy medium-length sentences as hooks
    ranked = sorted(sentences, key=lambda s: abs(len(s) - 90))
    return [s[:160] for s in ranked[:max_hooks]]


def build_creator_pack(
    *,
    title: str,
    preset: str,
    transcript: str,
    chapters: str,
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """Generate ready-to-paste YouTube description, Podcast show notes, and Social Hooks."""
    clean_title = title.strip() or "New Episode"
    hooks = _extract_hooks(transcript)
    summary = (transcript.strip()[:320] + ("..." if len(transcript.strip()) > 320 else "")) if transcript.strip() else (
        f"Mastered with AURA Voice Studio ({preset.upper()} broadcast profile)."
    )

    lufs = float(metrics.get("integrated_lufs", -14.0))
    tp = float(metrics.get("true_peak_dbtp", -1.0))
    dur = float(metrics.get("duration_sec", 0.0))

    youtube_description = (
        f"{clean_title}\n\n"
        f"{summary}\n\n"
        f"Timestamps:\n{chapters.strip() or '00:00 Intro'}\n\n"
        f"#voiceover #{preset} #audio #creator"
    )

    podcast_notes = (
        f"### {clean_title}\n\n"
        f"**Episode Summary:**\n{summary}\n\n"
        f"**Key Highlights:**\n"
        + "\n".join(f"- \"{h}\"" for h in hooks)
        + f"\n\n**Audio Specs:** {lufs:.1f} LUFS · {tp:.2f} dBTP · {dur:.1f}s\n"
    )

    social_post = (
        f"🎙️ {clean_title}\n\n"
        f"\"{hooks[0]}\"\n\n"
        f"Listen to the full clip 👇\n"
        f"#podcast #shorts #voiceover #storytelling"
    )

    return {
        "title": clean_title,
        "hooks": hooks,
        "youtube_description": youtube_description,
        "podcast_show_notes": podcast_notes,
        "social_caption": social_post,
    }
