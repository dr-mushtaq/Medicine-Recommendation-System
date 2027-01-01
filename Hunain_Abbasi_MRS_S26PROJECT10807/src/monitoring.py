"""Privacy-preserving runtime counters for local sessions."""
from __future__ import annotations

from collections import Counter
from time import perf_counter
from collections.abc import Mapping
import math

_EVENTS = Counter()
_LATENCIES: list[float] = []


def record_prediction(route: str, latency_ms: float | None) -> None:
    _EVENTS[f"route:{route}"] += 1
    if latency_ms is not None:
        _LATENCIES.append(float(latency_ms))


def snapshot() -> dict:
    values = sorted(_LATENCIES)
    def percentile(q: float) -> float | None:
        if not values:
            return None
        index = min(len(values) - 1, max(0, int(round((len(values) - 1) * q))))
        return round(values[index], 2)
    return {
        "predictions": sum(_EVENTS.values()),
        "routes": dict(_EVENTS),
        "latency_ms": {
            "average": round(sum(values) / len(values), 2) if values else None,
            "p95": percentile(0.95),
            "p99": percentile(0.99),
        },
    }


def feature_prevalence_drift(
    reference: Mapping[str, float],
    current: Mapping[str, float],
    *,
    current_sample_size: int,
    minimum_sample_size: int = 100,
    epsilon: float = 1e-6,
) -> dict:
    """Compare aggregate binary-feature prevalence without retaining patient rows.

    PSI is used here as an operational drift signal only. The 0.10/0.25 bands
    are conventional monitoring heuristics, not clinical safety thresholds.
    Callers should supply aggregate rates from governed, consented data only.
    """
    if current_sample_size < minimum_sample_size:
        return {
            "status": "insufficient_data",
            "sample_size": int(current_sample_size),
            "minimum_sample_size": int(minimum_sample_size),
            "features": [],
        }

    results = []
    for feature in sorted(set(reference) | set(current)):
        expected = min(1.0 - epsilon, max(epsilon, float(reference.get(feature, 0.0))))
        observed = min(1.0 - epsilon, max(epsilon, float(current.get(feature, 0.0))))
        if not math.isfinite(expected) or not math.isfinite(observed):
            continue
        absent_expected, absent_observed = 1.0 - expected, 1.0 - observed
        psi = (observed - expected) * math.log(observed / expected)
        psi += (absent_observed - absent_expected) * math.log(absent_observed / absent_expected)
        band = "stable" if psi < 0.10 else "moderate" if psi < 0.25 else "significant"
        results.append({
            "feature": str(feature),
            "reference_prevalence": expected,
            "current_prevalence": observed,
            "psi": float(psi),
            "band": band,
        })
    results.sort(key=lambda item: item["psi"], reverse=True)
    return {
        "status": "evaluated",
        "sample_size": int(current_sample_size),
        "features_evaluated": len(results),
        "significant_features": sum(item["band"] == "significant" for item in results),
        "moderate_features": sum(item["band"] == "moderate" for item in results),
        "features": results[:50],
        "interpretation": "Operational distribution-shift signal only; review data quality and population changes before considering model updates.",
    }
