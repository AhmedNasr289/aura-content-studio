"""Agentic Script, Hook & Teleprompter Pacing Coach (Arabic + English, WPM Calibration & Headline Distiller)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List

_AR_RANGE = re.compile(r"[\u0600-\u06FF]")
_STAGE_CUE_RE = re.compile(r"\[[^\]]*\]")

_EN_HOOK_WORDS = {
    "secret", "mistake", "mistakes", "never", "stop", "why", "how", "truth",
    "nobody", "fastest", "best", "worst", "free", "proven", "shocking",
    "warning", "instant", "studio", "ai", "finally", "hack", "blueprint",
}
_AR_HOOK_WORDS = {
    "سر", "اسرار", "غلطه", "خطا", "اخطاء", "توقف", "ليه", "لماذا", "ازاي",
    "كيف", "الحقيقه", "محدش", "اسرع", "افضل", "اهم", "مجانا", "فورا",
    "استوديو", "ذكاء", "مفاجاه", "تحذير", "طريقه", "الحل",
}
_EN_FILLERS = {"basically", "actually", "literally", "honestly", "like", "um", "uh", "you know", "sort of", "kind of"}
_AR_FILLERS = {"يعني", "بصراحه", "حرفيا", "اه", "امم", "المهم", "زي"}

_ARCHETYPE_BUDGETS: Dict[str, tuple[int, int, int]] = {
    # archetype: (recommended_wpm_en, recommended_wpm_ar, max_duration_sec)
    "viral_short": (165, 138, 58),
    "hype_montage": (165, 138, 60),
    "youtube_pro": (145, 125, 900),
    "podcast_interview": (138, 120, 3600),
    "calm_storytelling": (112, 102, 1800),
    "documentary_cinema": (132, 118, 1800),
    "course_tutorial": (140, 122, 1200),
    "gaming_cyber": (162, 136, 300),
}


def _norm_arabic(s: str) -> str:
    return (
        s.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
    )


@dataclass(frozen=True)
class ScriptCoachReport:
    """Autonomous script pacing, hook quality, filler & teleprompter readiness analysis."""

    detected_language: str
    is_rtl: bool
    spoken_word_count: int
    stage_cue_count: int
    recommended_wpm: int
    est_duration_sec: float
    duration_budget_ok: bool
    duration_budget_note: str
    hook_score: int
    hook_feedback: str
    suggested_thumbnail_headline: str
    long_sentences: List[Dict[str, Any]]
    filler_warnings: List[Dict[str, Any]]
    annotated_teleprompter_script: str
    reasoning_trace: List[str]


def analyze_script(
    body: str,
    *,
    archetype: str = "youtube_pro",
    target_wpm: int | None = None,
    language: str = "auto",
) -> ScriptCoachReport:
    """Critique a narration script for hook strength, pacing, run-on breath risks, fillers & Shorts budget."""
    raw = (body or "").strip()
    cues = _STAGE_CUE_RE.findall(raw)
    spoken = _STAGE_CUE_RE.sub(" ", raw)
    spoken_clean = re.sub(r"\s+", " ", spoken).strip()

    ar_chars = len(_AR_RANGE.findall(spoken_clean))
    latin_chars = len(re.findall(r"[A-Za-z]", spoken_clean))
    if language in ("ar", "en"):
        det_lang = language
    else:
        det_lang = "ar" if ar_chars >= max(3, latin_chars * 0.45) else "en"
    is_rtl = det_lang == "ar"

    words = [w for w in re.findall(r"[\w\u0600-\u06FF'-]+", spoken_clean) if w]
    word_count = len(words)

    wpm_en, wpm_ar, max_budget_sec = _ARCHETYPE_BUDGETS.get(archetype, (145, 125, 900))
    rec_wpm = wpm_ar if is_rtl else wpm_en
    eff_wpm = max(70, min(240, int(target_wpm))) if target_wpm else rec_wpm
    est_sec = round((word_count / max(eff_wpm, 1)) * 60.0, 1)

    budget_ok = est_sec <= float(max_budget_sec)
    if not budget_ok:
        budget_note = f"Estimated {est_sec:.0f}s exceeds {archetype} budget ({max_budget_sec}s) — tighten ~{int(round((est_sec - max_budget_sec) * eff_wpm / 60))} words!"
    elif word_count < 12:
        budget_note = f"Very short draft ({word_count} spoken words, ~{est_sec:.0f}s) — add value & CTA beats."
    else:
        budget_note = f"Fits {archetype} target cleanly (~{est_sec:.0f}s @ {eff_wpm} WPM)."

    # Sentences & Hook Critique
    sentences = [s.strip() for s in re.split(r"[.!?\n؟]+", spoken) if s.strip()]
    first_sent = sentences[0] if sentences else spoken_clean
    first_words = [w for w in re.findall(r"[\w\u0600-\u06FF'-]+", first_sent) if w]
    first_norm = {_norm_arabic(w.lower()) for w in first_words}
    hook_hits = (first_norm & _AR_HOOK_WORDS) if is_rtl else (first_norm & _EN_HOOK_WORDS)

    hook_score = 48
    hook_reasons: List[str] = []
    if "?" in first_sent or "؟" in first_sent:
        hook_score += 18
        hook_reasons.append("curiosity question")
    if re.search(r"\d+", first_sent):
        hook_score += 14
        hook_reasons.append("concrete number/stat")
    if hook_hits:
        hook_score += min(22, 12 + len(hook_hits) * 5)
        hook_reasons.append(f"power trigger ({', '.join(sorted(hook_hits)[:2])})")
    if 5 <= len(first_words) <= 18:
        hook_score += 10
        hook_reasons.append("punchy <5s opening length")
    elif len(first_words) > 24:
        hook_score -= 12
        hook_reasons.append("opening sentence too long (>24w)")
    hook_score = max(20, min(100, hook_score))

    if hook_score >= 75:
        hook_fb = f"Strong scroll-stopping hook ({hook_score}/100): {', '.join(hook_reasons)}."
    elif hook_score >= 58:
        hook_fb = f"Solid opening ({hook_score}/100) — boost retention by leading with a concrete number or bold question."
    else:
        hook_fb = f"Soft opener ({hook_score}/100) — rewrite line 1 under 14 words with a curiosity gap, number, or problem!"

    # Run-on breathing risk (>24 words without punctuation)
    long_sents: List[Dict[str, Any]] = []
    for idx, s in enumerate(sentences, 1):
        sw = re.findall(r"[\w\u0600-\u06FF'-]+", s)
        if len(sw) > 24:
            long_sents.append({"index": idx, "words": len(sw), "preview": s[:75] + ("…" if len(s) > 75 else "")})

    # Draft verbal filler detection (Arabic normalized + English)
    filler_counts: Dict[str, int] = {}
    low_spoken = _norm_arabic(spoken_clean.lower())
    check_set = _AR_FILLERS if is_rtl else _EN_FILLERS
    for fw in check_set:
        pat = rf"(?<![\w\u0600-\u06FF]){re.escape(fw)}(?![\w\u0600-\u06FF])"
        hits = len(re.findall(pat, low_spoken))
        if hits > 0:
            filler_counts[fw] = hits
    filler_warnings = [{"word": k, "count": v} for k, v in sorted(filler_counts.items(), key=lambda kv: -kv[1])]

    # Distill crisp 2-4 word Thumbnail Headline from first hook sentence
    stop_en = {"the", "a", "an", "to", "of", "in", "on", "for", "and", "or", "is", "are", "you", "your", "this", "that", "with", "it"}
    stop_ar = {"في", "من", "على", "عن", "الى", "ان", "هو", "هي", "هذا", "هذه", "و", "او", "ما", "لا"}
    stops = stop_ar if is_rtl else stop_en
    key_tokens = [w for w in first_words if _norm_arabic(w.lower()) not in stops]
    thumb_tokens = (key_tokens[:4] if len(key_tokens) >= 2 else first_words[:4]) or ["STUDIO", "SECRET"]
    suggested_headline = " ".join(thumb_tokens) if is_rtl else " ".join(thumb_tokens).upper()

    # Build breath-paced annotated teleprompter script
    ann_lines: List[str] = []
    for idx, s in enumerate(sentences):
        sw = s.split()
        if len(sw) > 22:
            mid = len(sw) // 2
            s = " ".join(sw[:mid]) + "  [BREATH]  " + " ".join(sw[mid:])
        prefix = "[HOOK · EYE CONTACT] " if idx == 0 else ""
        ann_lines.append(f"{prefix}{s}.")
    annotated = "\n\n".join(ann_lines) if ann_lines else raw

    trace = [
        f"[Script Coach] Detected {det_lang.upper()} ({word_count} spoken words, {len(cues)} stage cues stripped) -> {est_sec:.0f}s @ {eff_wpm} WPM.",
        f"[Script Coach] Hook Score {hook_score}/100 | Run-on sentences: {len(long_sents)} | Draft fillers: {sum(filler_counts.values())}.",
        f"[Script Coach] Auto-distilled High-CTR Cover Headline: \"{suggested_headline}\".",
    ]
    return ScriptCoachReport(
        detected_language=det_lang,
        is_rtl=is_rtl,
        spoken_word_count=word_count,
        stage_cue_count=len(cues),
        recommended_wpm=rec_wpm,
        est_duration_sec=est_sec,
        duration_budget_ok=budget_ok,
        duration_budget_note=budget_note,
        hook_score=hook_score,
        hook_feedback=hook_fb,
        suggested_thumbnail_headline=suggested_headline,
        long_sentences=long_sents,
        filler_warnings=filler_warnings,
        annotated_teleprompter_script=annotated,
        reasoning_trace=trace,
    )
