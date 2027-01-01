"""Non-identifying operational diagnostics, structured logging and exports."""
from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import APP_VERSION, KB_VERSION, MODEL_SCHEMA_VERSION, TF_METADATA_PATH
from .rf_predictor import RF_MODEL_PATH
from .evidence import friendly_route, strength_label, tier_heading

LOGGER = logging.getLogger("medguide")

# ---------------------------------------------------------------------------
# Structured logging with request IDs
# ---------------------------------------------------------------------------
request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

# Only these keys may ever reach a log line. Anything that could carry user content
# (text, message, symptoms, medications, conditions, free-form strings) is dropped.
_ALLOWED_FIELDS = frozenset({
    "route", "seconds", "latency_ms", "status", "status_code", "method", "path", "error_type", "tier",
    "triage_level", "emergency", "n_symptoms", "model_version", "kb_version", "outcome", "strength", "event_count",
})
_MAX_STR = 64


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


def set_request_id(value: str | None = None) -> str:
    request_id = value or new_request_id()
    request_id_var.set(request_id)
    return request_id


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_var.get(),
            "msg": record.getMessage(),
        }
        extra = getattr(record, "fields", None)
        if extra:
            payload.update(extra)
        return json.dumps(payload, default=str, separators=(",", ":"))


def configure_logging(level: int = logging.INFO) -> None:
    """Idempotently route the ``medguide`` logger to stdout as one JSON object per line."""
    if any(getattr(h, "_medguide_json", False) for h in LOGGER.handlers):
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler._medguide_json = True  # type: ignore[attr-defined]
    LOGGER.addHandler(handler)
    LOGGER.setLevel(level)
    LOGGER.propagate = False


def _safe_fields(fields: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in fields.items():
        if key not in _ALLOWED_FIELDS:
            continue
        if isinstance(value, bool) or isinstance(value, (int, float)) or value is None:
            safe[key] = value
        elif isinstance(value, str) and len(value) <= _MAX_STR:
            safe[key] = value
    return safe


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def version_info() -> dict[str, Any]:
    """Release identity shown in the UI, the API and every export."""
    return {"app_version": APP_VERSION, "kb_version": KB_VERSION, "model_schema_version": MODEL_SCHEMA_VERSION}


def runtime_health() -> dict[str, Any]:
    tf_metadata = {}
    if TF_METADATA_PATH.exists():
        try:
            tf_metadata = json.loads(TF_METADATA_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            tf_metadata = {"status": "invalid metadata"}
    return {
        **version_info(),
        "classical_artifact": RF_MODEL_PATH.exists(),
        "classical_sha256": sha256_file(RF_MODEL_PATH) if RF_MODEL_PATH.exists() else None,
        "tensorflow_artifact": tf_metadata,
    }


def track_event(event: str, **fields: Any) -> None:
    """Log counts and timings only; free-form or user-derived fields are dropped."""
    LOGGER.info(event, extra={"fields": {"event": event, "app_version": APP_VERSION, **_safe_fields(fields)}})


def timed_event(event: str):
    started = time.perf_counter()

    def finish(**fields: Any) -> float:
        elapsed = time.perf_counter() - started
        track_event(event, seconds=round(elapsed, 4), **fields)
        return elapsed

    return finish


# ---------------------------------------------------------------------------
# Exports (created on the user's device; nothing is stored server-side)
# ---------------------------------------------------------------------------
def export_markdown(chats: list[dict]) -> str:
    lines = ["# MediGuide conversation export", "", "Educational use only — not medical advice.", ""]
    for chat in chats:
        lines.extend([f"## {chat.get('title', 'Conversation')}", ""])
        for message in chat.get("messages", []):
            lines.extend([f"**{message.get('role', 'unknown').title()}**", "", message.get("content", ""), ""])
    return "\n".join(lines)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _pattern_lines(chat: dict) -> list[str]:
    pred = chat.get("last_prediction")
    if not pred:
        return []
    tier = pred.get("evidence_tier")
    lines = ["", "### Educational Pattern Consideration"]
    if pred.get("forced_nonspecific"):
        lines.append("- No specific pattern was singled out: the symptoms were too nonspecific.")
    else:
        heading = tier_heading(tier) if tier else "Educational pattern match"
        lines.append(f"- **Pattern noted:** {pred.get('disease', 'None')} ({heading})")
        if tier != "kb_low_evidence":
            lines.append(f"- **Overlap:** {strength_label(pred.get('confidence'))} (relative ranking only, not a likelihood)")
        if pred.get("route"):
            lines.append(f"- **Method:** {friendly_route(pred.get('route'))}")
        others = [name for name, _ in (pred.get("alternatives") or [])[1:4] if name != pred.get("disease")]
        if others:
            lines.append("- **Also consistent with:** " + ", ".join(str(n) for n in others))
    lines.append("- *Educational matching only; does not replace assessment by a clinician.*")
    return lines


def export_doctor_summary(chat: dict, include_transcript: bool = False) -> str:
    """Structured summary a person can bring to a clinician. No medicine suggestions.

    Built on the user's device from confirmed symptoms; the transcript is excluded unless asked for.
    """
    ver = version_info()
    lines = [
        "# 🩺 Doctor's Visit Summary — MediGuide",
        "",
        f"*Generated {_utc_now()} · MediGuide {ver['app_version']} · knowledge base {ver['kb_version']}*",
        "",
        "> **Notice:** This summary was prepared from symptoms entered and confirmed by the user, for educational "
        "and appointment-preparation purposes. It is **not** a clinical assessment.",
        "",
        "### Patient Context & Timeline",
    ]
    ctx = chat.get("context") or {}
    age = ctx.get("age") or "Not specified"
    sex = ctx.get("sex") or "Not specified"
    pregnancy = ctx.get("pregnancy") or "Not specified"
    duration = f"{ctx.get('duration')} days" if ctx.get("duration") else "Not specified"
    severity = ctx.get("severity") or "Not specified"
    worsening = "Yes (getting worse)" if ctx.get("worsening") else "No / stable"
    lines.extend([
        f"- **Age Group:** {age}",
        f"- **Sex:** {sex}",
        f"- **Pregnancy Status:** {pregnancy}",
        f"- **Duration:** {duration}",
        f"- **Reported Severity:** {severity}",
        f"- **Worsening Trend:** {worsening}",
        "",
        "### Confirmed Symptoms",
    ])
    symptoms = chat.get("symptoms") or []
    if symptoms:
        for s in sorted(symptoms):
            lines.append(f"- [x] {str(s).replace('_', ' ').title()}")
    else:
        lines.append("- *No discrete symptoms confirmed.*")

    triage_lvl = chat.get("triage_level")
    triage_msg = chat.get("triage_message")
    if triage_lvl:
        lines.extend([
            "",
            "### Triage & Urgency Level",
            f"- **Level:** `{str(triage_lvl).upper()}` (keyword screen, not a validated triage tool)",
            f"- **Guidance:** {triage_msg or 'Consult a healthcare professional for in-person evaluation.'}",
        ])
    lines.extend(_pattern_lines(chat))

    follow_up_entries = chat.get("follow_up_entries") or []
    if follow_up_entries:
        lines.extend(["", "### Follow-up Progress Timeline"])
        for entry in follow_up_entries:
            entry_date = str(entry.get("date", "Not dated"))
            entry_note = str(entry.get("note", "")).strip()
            lines.append(f"- **{entry_date}:** {entry_note or 'No note provided.'}")

    lines.extend([
        "",
        "### Suggested Questions for Your Clinician",
        "1. What is the most likely cause of these symptoms given my timeline?",
        "2. Are there warning signs that would need urgent or emergency evaluation?",
        "3. Are any tests (blood tests, imaging, swabs) indicated?",
        "4. What treatment options are appropriate for me, and what should I avoid?",
        "5. When should I follow up if my symptoms do not improve?",
    ])
    if include_transcript:
        lines.extend(["", "---", "### Conversation Transcript", ""])
        for msg in chat.get("messages", []):
            role = str(msg.get("role", "unknown")).title()
            lines.extend([f"**{role}:** {msg.get('content', '')}", ""])
    return "\n".join(lines)


def export_reasoning_json(chat: dict[str, Any], audit_events: list[dict[str, Any]] | None = None) -> str:
    """Export structured reasoning state without raw user conversation text or transcript."""
    pred = chat.get("last_prediction") or {}
    ctx = chat.get("context") or {}
    clean_ctx = {k: v for k, v in ctx.items() if v not in (None, "", "Not provided", 0, False)}
    payload = {
        "educational_use_only": True,
        "versions": version_info(),
        "symptoms": sorted(chat.get("symptoms") or []),
        "context": clean_ctx,
        "triage_level": chat.get("triage_level"),
        "triage_message": chat.get("triage_message"),
        "prediction": {
            "disease": pred.get("disease"),
            "route": pred.get("route"),
            "evidence_tier": pred.get("evidence_tier"),
            "alternatives": [
                {"condition": name, "evidence_tier": friendly_route(name)}
                for name, _ in (pred.get("alternatives") or [])[:5]
            ],
            "uncertainty_reasons": pred.get("uncertainty_reasons", []),
        },
        "audit_events": [
            {k: v for k, v in ev.items() if k not in ("message", "text", "symptoms")}
            for ev in (audit_events or [])
        ],
    }
    return json.dumps(payload, indent=2)



