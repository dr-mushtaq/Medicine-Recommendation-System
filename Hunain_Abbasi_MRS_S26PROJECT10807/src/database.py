"""Optional aggregate telemetry. Never stores symptoms, conditions or free text.

Disabled unless ``MEDIGUIDE_ANALYTICS=1``. The Streamlit entry point sets that by default and
can be opted out with ``MEDIGUIDE_ANALYTICS=0``; standalone API use remains opt-in. Rows hold
only a model route, a coarse strength word, an evidence tier and latency, and are purged after
``MEDIGUIDE_ANALYTICS_RETENTION_DAYS`` days (default 30). Timestamps are truncated to the hour.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from math import ceil
from typing import Any

from . import config
from .config import ANALYTICS_DB_PATH

_ALLOWED_STRENGTH = {"stronger", "moderate", "weak", "none"}
_ALLOWED_TIER = {"model_supported", "kb_low_evidence", "nonspecific", "unknown"}


def analytics_enabled() -> bool:
    return bool(config.ANALYTICS_ENABLED)


def _connect() -> sqlite3.Connection:
    ANALYTICS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(ANALYTICS_DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS predictions_v2 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            hour TEXT DEFAULT (strftime('%Y-%m-%dT%H:00', 'now')),
            route TEXT NOT NULL,
            strength TEXT NOT NULL,
            tier TEXT NOT NULL,
            latency_ms REAL
        )"""
    )
    conn.execute(
        "DELETE FROM predictions_v2 WHERE hour < strftime('%Y-%m-%dT%H:00', 'now', ?)",
        (f"-{int(config.ANALYTICS_RETENTION_DAYS)} days",),
    )
    conn.commit()
    return conn


def _bucket(confidence: float | None) -> str:
    if confidence is None:
        return "none"
    return "stronger" if confidence >= 0.70 else "moderate" if confidence >= 0.45 else "weak"


def record_prediction(route: str, confidence: float | None, latency_ms: float | None, tier: str | None = None) -> None:
    """Persist coarse, non-identifying telemetry (no-op unless analytics are enabled)."""
    if not analytics_enabled():
        return
    strength = _bucket(confidence)
    tier = tier if tier in _ALLOWED_TIER else "unknown"
    with _connect() as conn:
        conn.execute(
            "INSERT INTO predictions_v2(route,strength,tier,latency_ms) VALUES (?,?,?,?)",
            (str(route)[:48], strength, tier, None if latency_ms is None else float(latency_ms)),
        )


def analytics_snapshot() -> dict[str, Any]:
    if not analytics_enabled():
        return {"enabled": False}
    with _connect() as conn:
        total = conn.execute("SELECT COUNT(*) FROM predictions_v2").fetchone()[0]
        routes = conn.execute("SELECT route, COUNT(*) FROM predictions_v2 GROUP BY route").fetchall()
        tiers = conn.execute("SELECT tier, COUNT(*) FROM predictions_v2 GROUP BY tier").fetchall()
        avg_latency = conn.execute("SELECT AVG(latency_ms) FROM predictions_v2 WHERE latency_ms IS NOT NULL").fetchone()[0]
        latency_values = [float(row[0]) for row in conn.execute("SELECT latency_ms FROM predictions_v2 WHERE latency_ms IS NOT NULL ORDER BY latency_ms").fetchall()]
        strength_rows = conn.execute("SELECT strength, COUNT(*) FROM predictions_v2 GROUP BY strength").fetchall()
        today = datetime.now(timezone.utc).date()
        start_day = today - timedelta(days=13)
        daily_rows = conn.execute(
            "SELECT substr(hour,1,10), COUNT(*) FROM predictions_v2 WHERE hour >= ? GROUP BY substr(hour,1,10)",
            (start_day.isoformat() + "T00:00",),
        ).fetchall()
    daily_counts = {str(day): int(count) for day, count in daily_rows}
    daily = [
        {"day": (start_day + timedelta(days=offset)).isoformat(), "assessments": daily_counts.get((start_day + timedelta(days=offset)).isoformat(), 0)}
        for offset in range(14)
    ]
    p95_latency = latency_values[min(len(latency_values) - 1, max(0, ceil(len(latency_values) * 0.95) - 1))] if latency_values else None
    return {
        "enabled": True,
        "retention_days": int(config.ANALYTICS_RETENTION_DAYS),
        "persisted_predictions": int(total),
        "routes": {str(k): int(v) for k, v in routes},
        "tiers": {str(k): int(v) for k, v in tiers},
        "strengths": {str(k): int(v) for k, v in strength_rows},
        "daily_counts": daily,
        "average_latency_ms": round(float(avg_latency), 2) if avg_latency is not None else None,
        "p95_latency_ms": round(float(p95_latency), 2) if p95_latency is not None else None,
    }
