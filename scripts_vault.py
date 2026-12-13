"""Persistent Script Vault & Creator Script Templates for the Teleprompter Studio."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

SCRIPTS_FILE = Path(__file__).resolve().parent / "scripts_store.json"
_SCRIPTS_LOCK = threading.Lock()


@dataclass(frozen=True)
class ScriptDoc:
    """A saved creator script document."""

    id: str
    title: str
    category: str
    body: str
    word_count: int
    est_seconds: int
    updated_ts: int


SCRIPT_TEMPLATES: Dict[str, Dict[str, str]] = {
    "youtube_hook": {
        "title": "YouTube Video — Hook / Value / CTA",
        "category": "youtube",
        "body": (
            "[HOOK - 0:00]\n"
            "Most people get this completely wrong — and fixing this ONE detail changed everything for me.\n\n"
            "[CONTEXT - 0:15]\n"
            "Let me show you the exact step-by-step system you can copy today in under 5 minutes.\n\n"
            "[STEP 1 - 0:45]\n"
            "First, focus on the foundation...\n\n"
            "[STEP 2 - 2:00]\n"
            "Second, here is the secret most tutorials skip...\n\n"
            "[OUTRO & CTA]\n"
            "Try this on your very next project, and tell me in the comments which part helped you most!"
        ),
    },
    "viral_short": {
        "title": "60-Second Viral Short / Reel / TikTok",
        "category": "shorts_reels",
        "body": (
            "[0-3s SCROLL-STOPPER]\n"
            "Stop scrolling — here is a 30-second trick nobody talks about.\n\n"
            "[3-25s REVEAL]\n"
            "Whenever you record your voice in a noisy room, do these two things before you hit record...\n\n"
            "[25-45s PROOF]\n"
            "Listen to the before and after difference right now.\n\n"
            "[45-55s LOOP / CTA]\n"
            "Save this for your next recording and follow for part two!"
        ),
    },
    "podcast_intro": {
        "title": "Podcast Episode Outline & Cold Open",
        "category": "podcast",
        "body": (
            "[COLD OPEN - 15s]\n"
            "Welcome back to the show — today we are unpacking a story that will completely shift how you think about creativity.\n\n"
            "[INTRO & TOPIC]\n"
            "Grab your coffee, settle in, and let's dive into three lessons you can apply this week.\n\n"
            "[KEY POINT 1]\n"
            "...\n\n"
            "[CLOSING REFLECTION]\n"
            "Thank you for listening — if today's episode brought you value, share it with one friend who needs to hear it."
        ),
    },
    "calm_story": {
        "title": "Relaxing / Calm Narration Script",
        "category": "relaxing_story",
        "body": (
            "[BREATHE - SLOW PACE 110 WPM]\n"
            "Take a slow, gentle breath in... and let your shoulders drop.\n\n"
            "[OPENING SCENE]\n"
            "Imagine a quiet evening after gentle rain, where every sound slows down and the room feels warm and peaceful.\n\n"
            "[STORY FLOW]\n"
            "There is no rush here. Just let each word settle softly..."
        ),
    },
}


def _stats(body: str, wpm: int = 140) -> tuple[int, int]:
    words = [w for w in body.split() if w.strip()]
    wc = len(words)
    est = max(1, int(round((wc / max(60, wpm)) * 60))) if wc else 0
    return wc, est


def load_scripts(path: Path = SCRIPTS_FILE) -> List[ScriptDoc]:
    """Load all saved creator scripts ordered newest-first."""
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        docs = [ScriptDoc(**item) for item in raw if isinstance(item, dict)]
        docs.sort(key=lambda d: d.updated_ts, reverse=True)
        return docs
    except (OSError, json.JSONDecodeError, TypeError):
        return []


def save_script(
    *,
    title: str,
    body: str,
    category: str = "youtube",
    script_id: str | None = None,
    path: Path = SCRIPTS_FILE,
) -> ScriptDoc:
    """Create or update a script atomically in the persistent Script Vault."""
    clean_title = title.strip() or "Untitled Script"
    wc, est = _stats(body)
    sid = (script_id or "").strip() or uuid.uuid4().hex[:8]
    doc = ScriptDoc(
        id=sid,
        title=clean_title,
        category=category.strip() or "youtube",
        body=body,
        word_count=wc,
        est_seconds=est,
        updated_ts=int(time.time()),
    )
    with _SCRIPTS_LOCK:
        existing = [d for d in load_scripts(path) if d.id != sid]
        existing.insert(0, doc)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(d) for d in existing[:50]], indent=2), encoding="utf-8")
        os.replace(tmp, path)
    return doc


def delete_script(script_id: str, path: Path = SCRIPTS_FILE) -> bool:
    """Delete a saved script by ID atomically."""
    with _SCRIPTS_LOCK:
        existing = load_scripts(path)
        kept = [d for d in existing if d.id != script_id]
        if len(kept) == len(existing):
            return False
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(d) for d in kept], indent=2), encoding="utf-8")
        os.replace(tmp, path)
    return True
