"""FastAPI interface for MediGuide educational symptom-pattern ranking and safety prompts.

EDUCATIONAL USE ONLY. This API is not a medical device, does not diagnose, and its safety prompts are
keyword rules, not a validated triage system. Do not use it for clinical decisions.
"""
from __future__ import annotations

import os
import secrets
import threading
import time
from collections import defaultdict, deque

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("KMP_WARNINGS", "0")

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from src.config import APP_VERSION, ENABLE_TENSORFLOW, FULL_MEDICAL_DISCLAIMER, KB_VERSION, LIMITATIONS_SUMMARY
from src.data_pipeline import load_data_bundle
from src.evidence import TIER_LOW_EVIDENCE, evidence_tier, strength_label, tier_heading
from src.input_guard import validate_message
from src.kb_predictor import KnowledgeBasePredictor
from src.nlp import SymptomMapper
from src.ops import configure_logging, set_request_id, track_event, version_info
from src.profile_predictor import DatasetProfilePredictor
from src.safety import evaluate_red_flags, needs_red_flag_check, triage_message, RED_FLAG_QUESTIONS, validate_red_flag_answers

try:
    from fastapi import FastAPI, Header, HTTPException, Request
    from fastapi.responses import JSONResponse
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Install the API extras with: pip install fastapi uvicorn") from exc

configure_logging()

DESCRIPTION = (
    "**EDUCATIONAL USE ONLY — NOT A MEDICAL DEVICE.** Experimental symptom-pattern API with conservative "
    "keyword safety prompts. It does not diagnose, does not provide treatment advice, and must not be used "
    "for clinical decisions or emergency triage. Scores are never probabilities; results are qualitative "
    "and carry an evidence tier. Conversation content is processed in memory and never stored."
)

app = FastAPI(
    title="MediGuide Educational API",
    version=APP_VERSION,
    description=DESCRIPTION,
    openapi_tags=[
        {"name": "assessment", "description": "Educational pattern ranking (v1). Requires X-API-Key."},
        {"name": "operations", "description": "Liveness and readiness probes."},
    ],
)


class RequestBodyLimitMiddleware:
    """Enforce the request cap even when Content-Length is absent (chunked uploads)."""

    def __init__(self, app, max_body_bytes: int):
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        chunks = []
        total = 0
        more_body = True
        while more_body:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            total += len(chunk)
            if total > self.max_body_bytes:
                body = b'{"detail":"Request body exceeds the 8 KB limit."}'
                await send({"type": "http.response.start", "status": 413, "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
                await send({"type": "http.response.body", "body": body})
                return
            chunks.append(chunk)
            more_body = message.get("more_body", False)

        body = b"".join(chunks)
        delivered = False

        async def replay_receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


data = load_data_bundle()
kb = KnowledgeBasePredictor()
class_support = {str(k): int(v) for k, v in data.targets.value_counts().to_dict().items()}

rf = None
rf_error: str | None = None
try:
    from src.rf_predictor import RandomForestPredictor
    rf = RandomForestPredictor.load()
    rf.validate_compatibility(data)  # fails closed on a stale or mismatched artifact
except Exception as exc:
    rf = None
    rf_error = type(exc).__name__

# TensorFlow is opt-in (MEDIGUIDE_ENABLE_TENSORFLOW=1): no independent validation, heavy cold start.
tf_model = None
if ENABLE_TENSORFLOW:
    try:
        from src.tensorflow_predictor import TensorFlowDiseasePredictor
        tf_model = TensorFlowDiseasePredictor.load(data)
    except Exception:
        tf_model = None

from src.ensemble import EnsemblePredictor

profile = DatasetProfilePredictor(data)
ensemble = EnsemblePredictor(rf=rf, tensorflow=tf_model, kb=kb, profile=profile, class_support=class_support)
ensemble.validate_compatibility(data)
mapper = SymptomMapper(data.feature_names)

# Assessment endpoints are closed until an operator configures a secret API key. The in-process limiter is
# defence in depth only; public deployments must also rate-limit at the gateway.
API_KEY = os.getenv("MEDIGUIDE_API_KEY", "").strip()  # legacy single-key setting

def _configured_api_keys() -> tuple[str, ...]:
    rotated = [item.strip() for item in os.getenv("MEDIGUIDE_API_KEYS", "").split(",") if item.strip()]
    if API_KEY:
        rotated.append(API_KEY)
    return tuple(dict.fromkeys(rotated))

_RATE_WINDOW_SECONDS = 60
_RATE_LIMIT = 30
_MAX_BODY_BYTES = 8_192
app.add_middleware(RequestBodyLimitMiddleware, max_body_bytes=_MAX_BODY_BYTES)
_request_times: dict[str, deque[float]] = defaultdict(deque)
_rate_lock = threading.Lock()


def _enforce_api_access(request: Request, supplied_key: str | None) -> None:
    valid_keys = _configured_api_keys()
    if not valid_keys:
        raise HTTPException(status_code=503, detail="Assessment API is not configured. The operator must set an API key.")
    if not supplied_key or not any(secrets.compare_digest(supplied_key, candidate) for candidate in valid_keys):
        raise HTTPException(status_code=401, detail="A valid X-API-Key header is required.")
    client = request.client.host if request.client else "unknown"
    now = time.monotonic()
    with _rate_lock:
        events = _request_times[client]
        while events and now - events[0] > _RATE_WINDOW_SECONDS:
            events.popleft()
        if len(events) >= _RATE_LIMIT:
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again later.")
        events.append(now)
        if len(_request_times) > 10_000:
            for address in list(_request_times):
                bucket = _request_times[address]
                while bucket and now - bucket[0] > _RATE_WINDOW_SECONDS:
                    bucket.popleft()
                if not bucket:
                    _request_times.pop(address, None)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Request ID, body-size limit and one structured log line per request (never the body)."""
    request_id = set_request_id(request.headers.get("x-request-id", "")[:32] or None)
    started = time.perf_counter()
    length = request.headers.get("content-length")
    try:
        if length and int(length) > _MAX_BODY_BYTES:
            response = JSONResponse(status_code=413, content={"detail": "Request body exceeds the 8 KB limit."})
        else:
            response = await call_next(request)
    except ValueError:
        response = JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Educational-Use-Only"] = "true"
    track_event(
        "http_request", method=request.method, path=request.url.path, status_code=response.status_code,
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
    )
    return response


SymptomText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]


class AssessmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symptoms: list[SymptomText] = Field(
        ..., min_length=1, max_length=20,
        description="Up to 20 free-text or recognised symptom strings; each limited to 160 characters.",
    )
    age_group: Literal["Child", "Adult", "Older adult"] | None = None
    sex: Literal["Male", "Female"] | None = None
    pregnancy: Literal["Yes", "No", "Possibly"] | None = None
    duration_days: int | None = Field(default=None, ge=0, le=365, description="Duration in days")
    severity: Literal["Mild", "Moderate", "Severe", "Very severe"] | None = None
    worsening: bool = Field(default=False, description="Whether symptoms are actively worsening")
    confirmed_symptoms: bool = Field(
        default=False,
        description="The caller attests that a person reviewed and confirmed the recognised symptoms. Ranking is withheld otherwise.",
    )
    red_flag_answers: dict[str, bool] | None = Field(
        default=None,
        description="Answers to the red-flag checklist (see /v1/red-flag-questions). Required when the response asks for it.",
    )


def _triage_block(triage) -> dict[str, Any]:
    return {"level": triage.level.value, "reasons": list(triage.reasons), "message": triage.message, "basis": "keyword rules, not validated triage"}


def _envelope(status: str, **extra: Any) -> dict[str, Any]:
    return {"status": status, "educational_only": True, "versions": version_info(), **extra}


@app.get("/health", tags=["operations"])
def health() -> dict[str, Any]:
    """Liveness: the process is up."""
    return {"status": "ok", **version_info()}


@app.get("/ready", tags=["operations"])
def ready() -> JSONResponse:
    """Readiness: data and at least one ranking path loaded; stale model artifacts fail closed."""
    checks = {
        "data_loaded": data is not None and data.class_count > 0,
        "random_forest_compatible": rf is not None,
        "profile_fallback": profile is not None and profile.metadata["class_count"] > 0,
        "knowledge_base": kb is not None,
        "api_key_configured": bool(_configured_api_keys()),
    }
    ranking_ready = checks["data_loaded"] and (checks["random_forest_compatible"] or checks["profile_fallback"])
    body = {
        "status": "ready" if ranking_ready else "not_ready",
        "checks": checks,
        "model": ensemble.model_name,
        "rf_load_error": rf_error,
        "catalogue_labels": data.class_count,
        "labels_with_model_support": profile.metadata["class_count"],
        "labels_limited_evidence": profile.metadata["excluded_low_support_count"],
        "minimum_training_examples_per_class": profile.metadata["minimum_training_examples_per_class"],
        "symptom_vocabulary": len(data.feature_names),
        **version_info(),
    }
    return JSONResponse(status_code=200 if ranking_ready else 503, content=body)


@app.get("/v1/red-flag-questions", tags=["assessment"])
def red_flag_questions() -> dict[str, Any]:
    """The checklist a client must present when an assessment returns ``needs_red_flag_check``."""
    return {"questions": [{"id": key, "text": text} for key, text in RED_FLAG_QUESTIONS], "educational_only": True}


@app.post("/v1/assess", tags=["assessment"])
def assess(
    request: AssessmentRequest,
    http_request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> dict[str, Any]:
    """Educational pattern ranking. Emergency cues, unconfirmed symptoms and unanswered red-flag
    checklists all withhold ranking."""
    _enforce_api_access(http_request, x_api_key)
    guard = validate_message("; ".join(request.symptoms))
    if not guard.ok:
        raise HTTPException(status_code=422, detail=guard.reason)
    raw_text = guard.text
    mapped, _ = mapper.map_text(raw_text)

    context: dict[str, str] = {}
    if request.age_group:
        context["age_group"] = request.age_group
    if request.sex:
        context["sex"] = request.sex
    if request.pregnancy:
        context["pregnancy"] = request.pregnancy
    if request.severity:
        context["severity"] = request.severity
    if request.worsening:
        context["worsening"] = "worsening"

    triage = triage_message(raw_text, mapped, context)
    # A checklist is an all-or-nothing contract. A partial or unknown-key payload
    # must never be interpreted as a set of negative answers.
    supplied_answers = request.red_flag_answers
    if supplied_answers is not None:
        missing_ids, unknown_ids = validate_red_flag_answers(supplied_answers)
        if missing_ids or unknown_ids:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "The red-flag checklist must contain every required question exactly once.",
                    "missing_question_ids": missing_ids,
                    "unknown_question_ids": unknown_ids,
                },
            )

    checklist_required = needs_red_flag_check(raw_text, mapped, context)
    if checklist_required and supplied_answers is None:
        return _envelope(
            "needs_red_flag_check",
            message="Higher-risk cues were found. Complete every red-flag question before continuing.",
            symptoms_recognized=sorted(mapped), triage=_triage_block(triage), prediction_withheld=True,
            red_flag_questions=[{"id": k, "text": t} for k, t in RED_FLAG_QUESTIONS],
        )

    if supplied_answers is not None:
        escalated = evaluate_red_flags(supplied_answers)
        if escalated is not None:
            triage = escalated

    # Emergency guidance takes precedence over all automated ranking.
    if triage.level.value == "Emergency":
        track_event("assessment", outcome="emergency", emergency=True, n_symptoms=len(mapped))
        return _envelope(
            "emergency_guidance", message=triage.message, symptoms_recognized=sorted(mapped),
            triage=_triage_block(triage), prediction_withheld=True, disclaimer=FULL_MEDICAL_DISCLAIMER,
        )

    if len(mapped) < 2:
        return _envelope(
            "needs_more_information",
            message=f"Identified {len(mapped)} supported symptom(s). At least two supported symptoms are required for pattern ranking.",
            symptoms_recognized=sorted(mapped), triage=_triage_block(triage), prediction_withheld=True,
        )

    if not request.confirmed_symptoms:
        return _envelope(
            "needs_confirmation",
            message="Ranking is withheld until a person has reviewed the recognised symptoms. Resend with confirmed_symptoms=true.",
            symptoms_recognized=sorted(mapped), triage=_triage_block(triage), prediction_withheld=True,
        )

    prediction = ensemble.predict(
        mapped, age_group=request.age_group, sex=request.sex, pregnancy=request.pregnancy,
        duration_days=request.duration_days, severity=request.severity, worsening=request.worsening,
        apply_clinical=True,
    )
    forced = bool(getattr(prediction, "forced_nonspecific", False))
    tier = evidence_tier(prediction.disease, class_support, forced)
    track_event("assessment", outcome="completed", route=str(getattr(prediction, "route", "ensemble"))[:48], tier=tier, n_symptoms=len(mapped))

    patterns = []
    if not forced:
        for rank, (name, _score) in enumerate(prediction.alternatives):
            alt_tier = evidence_tier(name, class_support)
            patterns.append({
                "rank": rank + 1,
                "condition": data.canonical_disease(name),
                "evidence_tier": alt_tier,
                "evidence_label": tier_heading(alt_tier),
                "overlap": None if alt_tier == TIER_LOW_EVIDENCE else strength_label(_score),
            })
    return _envelope(
        "completed",
        result_label=tier_heading(tier),
        condition=None if forced else data.canonical_disease(prediction.disease),
        evidence_tier=tier,
        overlap=None if forced or tier == TIER_LOW_EVIDENCE else strength_label(prediction.confidence),
        interpretation=(
            "Too nonspecific to rank any condition pattern." if forced else
            "Qualitative overlap with typical symptom lists. Not a probability, not a diagnosis."
        ),
        patterns=patterns,
        route=getattr(prediction, "route", "ensemble"),
        symptoms_used=sorted(mapped),
        triage=_triage_block(triage),
        limitations=LIMITATIONS_SUMMARY,
        knowledge_base_version=KB_VERSION,
    )
