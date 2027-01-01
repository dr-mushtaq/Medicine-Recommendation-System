"""Conservative, explainable safety and privacy policies for the demo."""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from .conversation import EMERGENCY_PHRASES, EMERGENCY_FEATURES, CRISIS_PHRASES
from .data_pipeline import normalize_key


class TriageLevel(str, Enum):
    EMERGENCY = "Emergency"
    SAME_DAY = "Same-day assessment"
    ROUTINE = "Routine clinician appointment"
    MONITOR = "Monitor and seek care if worsening"


@dataclass(frozen=True)
class TriageResult:
    level: TriageLevel
    reasons: tuple[str, ...]
    message: str


_NEGATION_TERMS = {
    "no", "not", "never", "without", "denies", "denied", "absence", "absent",
    "doesnt", "doesn t", "dont", "don t", "didnt", "didn t", "isnt", "isn t",
    "wasnt", "wasn t", "haven t", "havent", "hasnt", "hasn t",
}


def _phrase_present(text: str, phrase: str) -> bool:
    """Match a normalized phrase as whole words, not arbitrary substrings."""
    normalized_text = normalize_key(text)
    normalized_phrase = normalize_key(phrase)
    return bool(normalized_phrase and re.search(r"(?:^| )" + re.escape(normalized_phrase) + r"(?:$| )", normalized_text))


# A negation only reaches as far as its own clause. "I don't have chest pain, but my
# left arm feels weird" negates chest pain and nothing after the comma/"but".
_CLAUSE_SPLIT = re.compile(r"[.;:!?\n,]|\b(?:but|however|although|though|yet|except|while|whereas)\b", re.IGNORECASE)
_CONTRACTED_NEGATIONS = ("don t", "doesn t", "didn t", "isn t", "wasn t", "haven t", "hasn t", "can t", "won t")


def _clause_negated(clause: str, phrase: str, window: int) -> bool | None:
    """True/False if the phrase occurs in this clause (negated or not); None if absent."""
    normalized_clause = normalize_key(clause)
    match = re.search(r"(?:^| )" + re.escape(phrase) + r"(?:$| )", normalized_clause)
    if not match:
        return None
    preceding = normalized_clause[:match.start()].strip().split()[-window:]
    preceding_text = " ".join(preceding)
    return (
        any(token in _NEGATION_TERMS for token in preceding)
        or any(term in preceding_text for term in _CONTRACTED_NEGATIONS)
        or "no longer" in preceding_text
        or "ruled out" in normalized_clause[match.end():][:12]
    )


def _phrase_negated(text: str, phrase: str, window: int = 4) -> bool:
    """Conservative, clause-local negation check.

    Returns True only if the phrase occurs and *every* occurrence is negated
    within its own clause. Any un-negated occurrence keeps the phrase active,
    which is the safe direction for an emergency screen.
    """
    normalized_phrase = normalize_key(phrase)
    if not normalized_phrase:
        return False
    outcomes = [
        result
        for clause in _CLAUSE_SPLIT.split(str(text or ""))
        if (result := _clause_negated(clause, normalized_phrase, window)) is not None
    ]
    return bool(outcomes) and all(outcomes)


# Compound patterns that no single keyword catches, e.g. "my left arm feels weird".
_SENSATION = r"(?:pain|painful|ache|aching|hurts|hurting|numb|numbness|heavy|tight|tightness|tingling|weird|strange|odd|discomfort|pressure)"
_COMPOUND_RULES: tuple[tuple[str, str], ...] = (
    ("left-arm symptoms that may reflect a cardiac emergency",
     r"\bleft arm(?: [a-z]+){0,3} " + _SENSATION + r"\b|\b" + _SENSATION + r"(?: [a-z]+){0,3} (?:in|of) (?:my )?left arm\b"),
    ("jaw discomfort that may reflect a cardiac emergency",
     r"\bjaw(?: [a-z]+){0,2} " + _SENSATION + r"\b"),
    ("fear of imminent death",
     r"\b(?:feel|feels|feeling|felt)(?: like)? (?:i m|i am|im|i will|i ll)(?: going to)? (?:die|dying)\b"),
    ("fear of imminent death",
     r"\b(?:going to die|about to die|impending doom|sense of doom)\b"),
)


def _compound_emergency_reasons(text: str) -> list[str]:
    reasons: list[str] = []
    for clause in _CLAUSE_SPLIT.split(str(text or "")):
        normalized_clause = normalize_key(clause)
        for reason, pattern in _COMPOUND_RULES:
            match = re.search(pattern, normalized_clause)
            if not match:
                continue
            preceding = normalized_clause[:match.start()].strip().split()[-4:]
            preceding_text = " ".join(preceding)
            negated = any(t in _NEGATION_TERMS for t in preceding) or any(c in preceding_text for c in _CONTRACTED_NEGATIONS)
            if not negated:
                reasons.append(reason)
    return list(dict.fromkeys(reasons))


def triage_message(text: str, symptoms: set[str] | None = None, context: dict[str, str] | None = None) -> TriageResult:
    """Rule-based safety screen. It is not a diagnostic or validated triage system.

    Raw text and extracted emergency symptom labels are checked with basic local
    negation handling. This is a conservative keyword screen, not a validated
    clinical triage instrument.
    """
    raw_text = str(text or "")
    context = context or {}

    crisis_hits = [phrase for phrase in CRISIS_PHRASES if _phrase_present(raw_text, phrase)]
    active_crisis = [phrase for phrase in crisis_hits if not _phrase_negated(raw_text, phrase)]
    if active_crisis:
        return TriageResult(
            TriageLevel.EMERGENCY,
            ("possible immediate self-harm risk",),
            "If you may act on thoughts of harming yourself, or cannot stay safe, contact local emergency services or go to the nearest emergency department now. If available, contact a crisis line in your country and stay with a trusted person. This app cannot provide crisis care.",
        )

    emergency_reasons = [
        phrase for phrase in EMERGENCY_PHRASES
        if _phrase_present(raw_text, phrase) and not _phrase_negated(raw_text, phrase)
    ]
    # Use recognized emergency features too, while respecting explicit local negation.
    for item in symptoms or set():
        display = normalize_key(item)
        if display in EMERGENCY_FEATURES and not _phrase_negated(raw_text, display):
            emergency_reasons.append(display)
    for feature in EMERGENCY_FEATURES:
        display = feature.replace("_", " ")
        if _phrase_present(raw_text, display) and not _phrase_negated(raw_text, display):
            emergency_reasons.append(display)

    emergency_reasons.extend(_compound_emergency_reasons(raw_text))

    if emergency_reasons:
        return TriageResult(
            TriageLevel.EMERGENCY,
            tuple(dict.fromkeys(emergency_reasons)),
            "Seek urgent local medical care now. Do not rely on this application to assess or rule out an emergency.",
        )

    normalized = normalize_key(raw_text)
    same_day_terms = ("high fever", "severe pain", "dehydrated", "persistent vomiting", "blood in", "pregnant")
    reasons = tuple(term for term in same_day_terms if _phrase_present(normalized, term) and not _phrase_negated(normalized, term))
    severity = str(context.get("severity", "")).strip().lower()
    if reasons or severity in {"severe", "very severe"}:
        return TriageResult(TriageLevel.SAME_DAY, reasons, "Arrange same-day professional medical assessment, especially if symptoms continue or worsen.")
    if context.get("worsening") in {True, "true", "True", "worsening"}:
        return TriageResult(TriageLevel.ROUTINE, ("worsening symptoms",), "Arrange a clinician appointment and seek earlier care if symptoms become severe.")
    return TriageResult(TriageLevel.MONITOR, (), "Monitor symptoms and seek professional care if they persist, worsen, or concern you.")

# ---------------------------------------------------------------------------
# Structured red-flag checklist
# ---------------------------------------------------------------------------
# Shown when a message is not an automatic emergency but contains higher-risk
# cues. Ranking is withheld until the user answers it; any "yes" escalates.
RED_FLAG_QUESTIONS: tuple[tuple[str, str], ...] = (
    ("breathing", "Are you struggling to breathe, or too breathless to speak a full sentence?"),
    ("chest", "Do you have chest pain, pressure or tightness now, or pain spreading to your arm, jaw or back?"),
    ("neuro", "Have you had sudden weakness or numbness on one side, a drooping face, trouble speaking, or sudden confusion?"),
    ("consciousness", "Have you fainted or had a seizure, or are you very hard to wake?"),
    ("bleeding", "Are you bleeding heavily, vomiting blood, coughing up blood, or passing black tarry stools?"),
    ("onset", "Did this start suddenly and severely, the worst you have ever felt?"),
    ("meningism", "Do you have a fever together with a stiff neck, or a rash that does not fade when pressed?"),
    ("pregnancy", "Are you pregnant (or possibly pregnant) with severe belly pain or bleeding?"),
)

# Symptom features that warrant the checklist before any ranking is shown.
HIGH_RISK_FEATURES = frozenset(
    normalize_key(item)
    for item in (
        "high fever", "abdominal pain", "severe headache", "stiff neck", "blood in stool", "bloody stool",
        "blood in urine", "palpitations", "fast heart rate", "chest tightness", "confusion", "dizziness",
        "neck pain", "vomiting", "dark urine",
    )
)


def needs_red_flag_check(text: str, symptoms: set[str] | None = None, context: Mapping[str, object] | None = None) -> bool:
    """True when higher-risk cues are present but no emergency phrase fired."""
    result = triage_message(text, symptoms, {k: str(v) for k, v in (context or {}).items()})
    if result.level is TriageLevel.EMERGENCY:
        return False  # the emergency lock handles this; the checklist would be redundant
    if result.level is TriageLevel.SAME_DAY:
        return True
    return bool({normalize_key(item) for item in (symptoms or set())} & HIGH_RISK_FEATURES)


def validate_red_flag_answers(answers: Mapping[str, bool]) -> tuple[list[str], list[str]]:
    """Return missing and unknown IDs; callers must not treat an incomplete form as clear."""
    required = {key for key, _ in RED_FLAG_QUESTIONS}
    supplied = set(answers)
    return sorted(required - supplied), sorted(supplied - required)


def evaluate_red_flags(answers: Mapping[str, bool]) -> TriageResult | None:
    """Return Emergency for any yes; reject incomplete or unknown checklists."""
    missing, unknown = validate_red_flag_answers(answers)
    if missing or unknown:
        raise ValueError("Red-flag checklist is incomplete or contains unknown question IDs")
    known = dict(RED_FLAG_QUESTIONS)
    positives = tuple(known[key] for key, value in answers.items() if bool(value))
    if not positives:
        return None
    return TriageResult(
        TriageLevel.EMERGENCY,
        ("red-flag checklist answered yes",),
        "Seek urgent local medical care now. Your answers describe warning signs that this educational tool cannot assess.",
    )


def scrub_pii(text: str) -> str:
    """Best-effort removal of direct identifiers from free text. Not a guarantee."""
    patterns = (
        (r"\b\d{3}-\d{2}-\d{4}\b", "[id removed]"),
        (r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b", "[email removed]"),
        (r"\b(?:mrn|medical record(?: number)?|patient id|nhs number|ssn)[:#\s]*[\w-]{4,}\b", "[record id removed]"),
        (r"\b(?:\+?\d[\d\s().-]{7,}\d)\b", "[phone removed]"),
        (r"\b\d{1,5}\s+(?:[A-Za-z]+\s){1,3}(?:street|st|road|rd|avenue|ave|lane|ln|drive|dr|boulevard|blvd|court|ct)\b\.?", "[address removed]"),
        (r"\b(?:dob|date of birth|born on)[:\s]+[\w/ ,.-]{6,20}", "[birth date removed]"),
        (r"\b(?i:my name is|i am called|i\u2019m called|i'm called)\s+[A-Z][a-z]+(?:\s[A-Z][a-z]+)?", "[name removed]"),
        (r"\b(?i:mr|mrs|ms|dr)\.?\s+[A-Z][a-z]+\b", "[name removed]"),
    )
    cleaned = text
    for pattern, replacement in patterns:
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE if "name" not in replacement else 0)
    return cleaned


def privacy_export(chats: list[dict]) -> list[dict]:
    exported: list[dict] = []
    for chat in chats:
        clean_chat = {
            **chat,
            "messages": [
                {**message, "content": scrub_pii(message.get("content", ""))}
                for message in chat.get("messages", [])
            ],
        }
        if isinstance(clean_chat.get("symptoms"), set):
            clean_chat["symptoms"] = sorted(clean_chat["symptoms"])
        exported.append(clean_chat)
    return exported
