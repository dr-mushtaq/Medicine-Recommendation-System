"""Evidence tiers and qualitative language for ranked patterns.

Numeric scores in this project are uncalibrated overlap scores (ECE ~0.24 on
held-out *synthetic* data). They must never be shown as percentages that look
like probabilities. This module is the single place that converts a raw score
into restrained, qualitative wording and decides how much evidence stands
behind a label.
"""
from __future__ import annotations

from typing import Mapping

from .clinical_filters import NONSPECIFIC_LABEL
from .config import LOW_EVIDENCE_LABEL, MIN_TRAINING_EXAMPLES_PER_CLASS
from .data_pipeline import normalize_key

TIER_MODEL_SUPPORTED = "model_supported"
TIER_LOW_EVIDENCE = "kb_low_evidence"
TIER_NONSPECIFIC = "nonspecific"


def evidence_tier(label: str | None, class_support: Mapping[str, int] | None, forced_nonspecific: bool = False) -> str:
    """Return the evidence tier of a ranked label.

    ``class_support`` maps normalised label -> number of training rows in the
    active corpus. The bundled rows are synthetic and are not clinical evidence;
    the supported tier describes model-dataset coverage only.
    """
    if forced_nonspecific or not label or label == NONSPECIFIC_LABEL:
        return TIER_NONSPECIFIC
    support = {normalize_key(k): int(v) for k, v in (class_support or {}).items()}
    if support.get(normalize_key(label), 0) >= MIN_TRAINING_EXAMPLES_PER_CLASS:
        return TIER_MODEL_SUPPORTED
    return TIER_LOW_EVIDENCE


def tier_heading(tier: str) -> str:
    return {
        TIER_MODEL_SUPPORTED: "Educational pattern match",
        TIER_LOW_EVIDENCE: LOW_EVIDENCE_LABEL,
        TIER_NONSPECIFIC: "Insufficient specificity",
    }.get(tier, "Educational pattern match")


def tier_explanation(tier: str) -> str:
    if tier == TIER_LOW_EVIDENCE:
        return (
            "This condition has too little training support for model ranking. It comes from a hand-built "
            "knowledge-base profile that has not been clinically validated. Treat it as a prompt for a "
            "conversation with a clinician, nothing more."
        )
    if tier == TIER_NONSPECIFIC:
        return "The symptoms you listed are too common across too many conditions to single out a pattern."
    return (
        "This label has enough training rows for model ranking, but those rows are synthetic and the model "
        "has not been validated on real patients."
    )


def strength_label(score: float | int | None) -> str:
    """Qualitative wording for a relative overlap score (never a probability)."""
    if not isinstance(score, (int, float)):
        return "Pattern ranking complete"
    if score >= 0.70:
        return "Stronger overlap with your symptoms"
    if score >= 0.45:
        return "Moderate overlap with your symptoms"
    return "Weak overlap with your symptoms"


def relative_phrase(rank: int) -> str:
    """Words for an alternative's position without printing a number."""
    return ("most consistent with", "also consistent with", "less typical for", "less typical for", "less typical for")[min(rank, 4)]


def friendly_route(route: str | None) -> str:
    text = (route or "").lower()
    if "tensorflow" in text:
        return "neural model (experimental)"
    if "random-forest" in text or "random forest" in text:
        return "random-forest model"
    if "profile" in text:
        return "dataset symptom-profile match"
    if "knowledge" in text:
        return "knowledge-base profile"
    return route or "unknown route"
