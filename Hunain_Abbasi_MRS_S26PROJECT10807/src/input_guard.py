"""Input limits and basic abuse protection for free-text symptom messages."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .config import MAX_MESSAGE_CHARS

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_REPEAT = re.compile(r"(.)\1{9,}")


@dataclass(frozen=True)
class GuardResult:
    ok: bool
    text: str
    reason: str | None = None


def clean_text(text: object) -> str:
    """Normalise unicode, drop control characters, collapse whitespace."""
    value = unicodedata.normalize("NFKC", str(text or ""))
    value = _CONTROL.sub(" ", value)
    return " ".join(value.split())


def validate_message(text: object, max_chars: int = MAX_MESSAGE_CHARS) -> GuardResult:
    """Reject empty, oversized or noise input before any NLP or ranking runs."""
    cleaned = clean_text(text)
    if not cleaned:
        return GuardResult(False, "", "Please describe your symptoms in a few words.")
    if len(cleaned) > max_chars:
        return GuardResult(
            False, cleaned[:max_chars],
            f"That message is {len(cleaned)} characters; the limit is {max_chars}. Please shorten it to the main symptoms.",
        )
    letters = sum(ch.isalpha() for ch in cleaned)
    if letters < 2 or letters / len(cleaned) < 0.4:
        return GuardResult(False, cleaned, "That does not look like a symptom description. Please use words, for example “fever and sore throat”.")
    if _REPEAT.search(cleaned):
        return GuardResult(False, cleaned, "That message looks like repeated characters. Please describe your symptoms in words.")
    words = re.findall(r"[A-Za-z]{2,}", cleaned)
    if len(cleaned) > 40 and words and len(set(w.lower() for w in words)) / len(words) < 0.2:
        return GuardResult(False, cleaned, "That message repeats the same words. Please describe your symptoms once, in your own words.")
    return GuardResult(True, cleaned, None)
