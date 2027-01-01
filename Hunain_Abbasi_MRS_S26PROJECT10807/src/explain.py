"""Explainability helpers: why a pattern ranked where it did, in plain terms."""
from __future__ import annotations

from dataclasses import dataclass

from .data_pipeline import DataBundle, display_symptom, normalize_key


@dataclass(frozen=True)
class PatternExplanation:
    condition: str
    matched: tuple[tuple[str, float], ...]      # (symptom, contribution weight)
    unreported: tuple[tuple[str, float], ...]   # typical features the user did not report
    available: bool = True


def _profile_row(data: DataBundle, condition: str):
    canonical = data.canonical_disease(condition) or condition
    wanted = {normalize_key(condition), normalize_key(canonical)}
    for idx in data.disease_profiles.index:
        if normalize_key(idx) in wanted:
            return data.disease_profiles.loc[idx]
    return None


def explain_condition(data: DataBundle, condition: str, symptoms: set[str], top_n: int = 6) -> PatternExplanation:
    """Matched features (with weights) and the most typical features the user did not report."""
    row = _profile_row(data, condition)
    canonical = data.canonical_disease(condition) or condition
    if row is None:
        return PatternExplanation(canonical, (), (), available=False)
    reported = {normalize_key(s) for s in symptoms}
    matched: list[tuple[str, float]] = []
    unreported: list[tuple[str, float]] = []
    for feature, prevalence in row.items():
        prevalence = float(prevalence)
        if prevalence <= 0:
            continue
        weight = float(data.symptom_weights.get(feature, 1.0))
        score = prevalence * weight
        if normalize_key(feature) in reported:
            matched.append((display_symptom(feature), round(score, 2)))
        else:
            unreported.append((display_symptom(feature), round(score, 2)))
    matched.sort(key=lambda item: -item[1])
    unreported.sort(key=lambda item: -item[1])
    return PatternExplanation(canonical, tuple(matched[:top_n]), tuple(unreported[:top_n]))


def why_ranked_lower(top: PatternExplanation, other: PatternExplanation, n_symptoms: int) -> str:
    """One plain sentence contrasting an alternative with the leading pattern."""
    if not other.available:
        return "No symptom profile is stored for this label, so the comparison is not available."
    matched_other = len(other.matched)
    matched_top = len(top.matched)
    parts = []
    if top.available and matched_other < matched_top:
        parts.append(f"it overlaps with {matched_other} of your {n_symptoms} reported symptoms versus {matched_top} for {top.condition}")
    elif matched_other:
        parts.append(f"it overlaps with {matched_other} of your {n_symptoms} reported symptoms")
    else:
        parts.append("none of your reported symptoms appear in its stored profile")
    if other.unreported:
        names = ", ".join(name for name, _ in other.unreported[:3])
        parts.append(f"it typically also involves {names}, which you have not reported")
    return "Listed lower because " + "; ".join(parts) + "."
