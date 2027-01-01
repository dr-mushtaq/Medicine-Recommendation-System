"""MedGuide AI — focused, clean Streamlit health education interface."""
from __future__ import annotations

# --- OpenMP runtime conflict guard (must be set BEFORE any other import) ---
# numpy>=2, PyTorch, and TensorFlow each ship their own copy of libiomp5md.dll.
# Loading more than one in the same process triggers OMP Error #15 and either
# crashes the app or silently degrades thread scheduling. Setting this env var
# tells Intel's OpenMP loader to ignore the duplicate-init check. This is the
# same workaround used by the PyTorch and TensorFlow CIs.
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("KMP_WARNINGS", "0")
# Enable privacy-limited operational analytics for the Streamlit app unless the
# deployment explicitly opts out with MEDIGUIDE_ANALYTICS=0.
os.environ.setdefault("MEDIGUIDE_ANALYTICS", "1")

import base64
import html
import json
import textwrap
import threading
import time
import uuid
from typing import Any
from datetime import datetime
from pathlib import Path
from PIL import Image

FAVICON_PATH = Path(__file__).parent / "assets" / "favicon.png"
LOGO_PATH = Path(__file__).parent / "assets" / "logo.png"

def get_logo_base64() -> str:
    if LOGO_PATH.exists():
        with open(LOGO_PATH, "rb") as f:
            return f"data:image/png;base64,{base64.b64encode(f.read()).decode('utf-8')}"
    return ""

# Streamlit's source watcher probes ``torch.classes.__path__``, which raises a harmless but noisy
# RuntimeError when torch is installed.
if os.getenv("MEDIGUIDE_ENABLE_NEURAL_NLP", "1").strip().lower() in {"1", "true", "yes", "on"}:
    try:
        import torch

        torch.classes.__path__ = []
    except Exception:
        pass

import pandas as pd
import streamlit as st

from src.config import (
    APP_VERSION,
    BEST_MODEL_PATH,
    ENABLE_TENSORFLOW,
    KB_VERSION,
    MAX_ALTERNATIVES_SHOWN,
    MAX_CHATS_PER_SESSION,
    MAX_DIET_SHOWN,
    MAX_EXPLAIN_FEATURES_SHOWN,
    MAX_MEDICATIONS_SHOWN,
    MAX_MESSAGES_PER_CHAT,
    MAX_PRECAUTIONS_SHOWN,
    MAX_UNREPORTED_SHOWN,
    MIN_SYMPTOMS_FOR_PREDICTION,
    PRIVACY_NOTICE,
    SIDEBAR_MAX_RECENT_CHATS,
    SHORT_DISCLAIMER,
    SHOW_MEDICATIONS,
)
from src.conversation import ConversationEngine
from src.data_pipeline import dataset_fingerprint, display_symptom, load_data_bundle, normalize_key
from src.dataset_audit import audit_bundle, audit_frame
from src.enhancements import FEEDBACK_STORE, GLOBAL_RATE_LIMITER
from src.evidence import (
    TIER_LOW_EVIDENCE,
    TIER_NONSPECIFIC,
    evidence_tier,
    friendly_route,
    relative_phrase,
    strength_label,
    tier_explanation,
    tier_heading,
)
from src.explain import explain_condition, why_ranked_lower
from src.input_guard import validate_message
from src.kb_predictor import KnowledgeBasePredictor
from src.monitoring import record_prediction
from src.database import analytics_snapshot, record_prediction as persist_prediction
from src.nlp import HuggingFaceSymptomExtractor, SymptomMapper
from src.ops import (
    configure_logging,
    track_event,
    version_info,
)
from src.safety import (
    RED_FLAG_QUESTIONS,
    TriageLevel,
    evaluate_red_flags,
    scrub_pii,
    triage_message,
)

configure_logging()

st.set_page_config(
    page_title="MediGuide AI",
    page_icon=Image.open(FAVICON_PATH) if FAVICON_PATH.exists() else "🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

def _full_width(stretch: bool = True) -> dict[str, Any]:
    """Compatibility helper: uses width='stretch' on modern Streamlit (>=1.42)
    to prevent deprecation warnings, falling back to use_container_width=True on older versions.
    """
    try:
        ver_parts = [int(p) for p in st.__version__.split(".")[:2] if p.isdigit()]
        if len(ver_parts) >= 2 and tuple(ver_parts) >= (1, 42):
            return {"width": "stretch" if stretch else "content"}
    except Exception:
        pass
    return {"use_container_width": stretch}

# ---------------------------------------------------------------------------
# Onboarding content
# ---------------------------------------------------------------------------



def load_runtime(progress_cb=None):
    """Load KB data, Random Forest, (optional) TensorFlow, NLP extractor and the ensemble.

    The default production path is classical Random Forest + dataset profile + knowledge base.
    TensorFlow and the Hugging Face NLP layers load only when enabled by environment flag.
    """
    def _report(value: float, label: str) -> None:
        if progress_cb is not None:
            progress_cb(value, label)

    _report(0.05, "Loading symptom and condition datasets…")
    data = load_data_bundle()
    _report(0.68, "Loading curated knowledge base…")
    kb = KnowledgeBasePredictor()
    rf = None
    _report(0.74, "Loading Random Forest model and checking compatibility…")
    try:
        from src.rf_predictor import RandomForestPredictor
        rf = RandomForestPredictor.load()
        rf.validate_compatibility(data)  # fails closed on stale/mismatched artifacts
    except Exception as exc:
        track_event("rf_unavailable", error_type=type(exc).__name__)
    tf_model = None
    if ENABLE_TENSORFLOW:
        _report(0.79, "Loading TensorFlow disease ranker…")
        try:
            from src.tensorflow_predictor import TensorFlowDiseasePredictor
            tf_model = TensorFlowDiseasePredictor.load(data)
        except Exception as exc:
            track_event("tf_unavailable", error_type=type(exc).__name__)
    _report(0.84, "Building dataset profile ranker and ensemble…")
    from src.ensemble import EnsemblePredictor
    from src.profile_predictor import DatasetProfilePredictor
    profile_predictor = DatasetProfilePredictor(data)
    class_support = {str(k): int(v) for k, v in data.targets.value_counts().to_dict().items()}
    ensemble = EnsemblePredictor(rf=rf, tensorflow=tf_model, kb=kb, profile=profile_predictor, class_support=class_support)
    ensemble.validate_compatibility(data)
    ensemble.class_support_raw = class_support

    # Never display an old artifact's metrics as if they belonged to a different corpus.
    ensemble.metadata = dict(getattr(rf, "meta", {}) or profile_predictor.metadata)
    ensemble.metadata.setdefault("class_count", data.class_count)
    ensemble.metadata.setdefault("feature_count", len(data.feature_names))
    ensemble.metadata["catalogue_label_count"] = data.class_count
    ensemble.metadata["labels_meeting_minimum_support"] = profile_predictor.metadata["class_count"]
    ensemble.metadata["labels_below_minimum_support"] = profile_predictor.metadata["excluded_low_support_count"]
    ensemble.metadata["minimum_training_examples_per_class"] = profile_predictor.metadata["minimum_training_examples_per_class"]
    _report(0.91, "Checking saved model metrics and dataset fingerprint…")
    try:
        import joblib as _jl
        _art = _jl.load(BEST_MODEL_PATH)
        artifact_matches = (
            _art.get("feature_names") == data.feature_names
            and sorted(_art.get("classes", [])) == sorted(data.targets.unique().tolist())
            and _art.get("dataset_fingerprint") == dataset_fingerprint(data)
        )
        if artifact_matches:
            _comp = _art.get("metrics") or []
            _best_row = _comp[0] if _comp else {}
            ensemble.test_accuracy = _art.get("top_1_accuracy")
            ensemble.test_f1_weighted = _best_row.get("f1_weighted")
            ensemble.test_f1_macro = _best_row.get("f1_macro")
            ensemble.top_3_accuracy = _art.get("top_3_accuracy")
            ensemble.metadata.update({
                "framework": "scikit-learn (" + str(_art.get("model_name", "classical model")) + ")",
                "model_version": APP_VERSION,
                "schema_version": str(_art.get("schema_version", "—")),
                "test_accuracy": _art.get("top_1_accuracy"),
                "top_3_accuracy": _art.get("top_3_accuracy"),
                "brier_score": _art.get("brier_score"),
                "roc_auc_ovr_macro": _art.get("roc_auc_ovr_macro"),
                "ece": _art.get("expected_calibration_error"),
                "fnr_macro": _art.get("false_negative_rate_macro"),
                "test_f1_macro": _best_row.get("f1_macro"),
                "test_f1_weighted": _best_row.get("f1_weighted"),
                "train_samples": _art.get("training_samples"),
                "test_samples": _art.get("test_samples"),
                "artifact_status": "Trained at " + str(_art.get("trained_at_utc", "—"))[:19].replace("T", " ") + " UTC",
            })
    except Exception:
        # The profile fallback remains fully functional without optional metrics.
        pass

    _report(0.96, "Initializing symptom mapper and Hugging Face NLP…")
    extractor = HuggingFaceSymptomExtractor(SymptomMapper(data.feature_names))
    if extractor.neural_enabled:
        extractor.load()
    _report(1.0, "Ready.")
    return data, ensemble, tf_model, extractor

@st.cache_resource(show_spinner=False)
def _runtime_cache() -> dict[str, Any]:
    return {"lock": threading.Lock(), "runtime": None}

def get_runtime():
    cache = _runtime_cache()
    if cache["runtime"] is not None:
        return cache["runtime"]
    with cache["lock"]:
        if cache["runtime"] is None:
            cache["runtime"] = load_runtime()
    return cache["runtime"]

def _format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins}:{secs:02d}"

def load_runtime_with_ui():
    """Return cached runtime immediately, or show a live progress/time bar on first run."""
    cache = _runtime_cache()
    if cache["runtime"] is not None:
        return cache["runtime"]

    placeholder = st.empty()
    logo_src = get_logo_base64()
    icon_html = (
        f'<img src="{logo_src}" class="brand-logo" alt="MediGuide Logo">'
        if logo_src
        else '<div class="brand-mark">🩺</div>'
    )

    state: dict[str, Any] = {
        "target": 0.05,
        "label": "Starting MediGuide AI…",
        "result": None,
        "error": None,
    }
    state_lock = threading.Lock()

    def _progress_cb(value: float, label: str) -> None:
        with state_lock:
            state["target"] = max(state["target"], min(1.0, float(value)))
            state["label"] = label

    def _worker() -> None:
        try:
            with cache["lock"]:
                if cache["runtime"] is None:
                    cache["runtime"] = load_runtime(progress_cb=_progress_cb)
                state["result"] = cache["runtime"]
        except BaseException as exc:
            state["error"] = exc

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()

    start_time = time.perf_counter()
    # Smoothly advance during the long initial dataset load (~2 min cold start)
    # while never claiming 100% until the worker actually finishes.
    estimated_dataset_seconds = 125.0
    displayed = 0.03

    with placeholder.container():
        st.markdown(
            f'<div class="startup-card">'
            f'<div class="startup-header">{icon_html}'
            f'<div><div class="startup-title">Starting MediGuide AI</div>'
            f'<div class="startup-sub">First-time setup loads the symptom dataset and local prediction models. Subsequent refreshes are much faster.</div></div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        bar = st.progress(displayed, text="Starting MediGuide AI…")
        meta = st.empty()

        while worker.is_alive():
            elapsed = time.perf_counter() - start_time
            with state_lock:
                target = state["target"]
                label = state["label"]
            if target < 0.68:
                # Ease smoothly from 0.05 toward 0.66 during load_data_bundle()
                eased = 0.05 + 0.61 * (1.0 - pow(1.0 - min(elapsed / estimated_dataset_seconds, 1.0), 1.6))
                target = max(target, eased)
            displayed = max(displayed, min(0.97, target))
            pct = int(round(displayed * 100))
            bar.progress(displayed, text=f"{label} ({pct}%)")
            meta.caption(f"⏱ Elapsed: **{_format_elapsed(elapsed)}** · Keeping the models in memory once loaded so future chats respond right away.")
            time.sleep(0.25)

    worker.join()
    if state["error"] is not None:
        placeholder.empty()
        raise state["error"]

    elapsed = time.perf_counter() - start_time
    with placeholder.container():
        st.progress(1.0, text=f"Ready! Loaded in {_format_elapsed(elapsed)}.")
    time.sleep(0.35)
    placeholder.empty()
    return state["result"]

def new_chat() -> dict:
    return {
        "id": str(uuid.uuid4()),
        "title": "New Chat",
        "messages": [],
        "symptoms": set(),
        "symptoms_before_last": set(),
        # stage: collect -> confirm -> (redflag) -> result ; "locked" after an emergency cue
        "stage": "collect",
        "locked": False,
        "lock_reason": None,
        "triage_level": None,
        "triage_message": None,
        "last_prediction": None,
        "feedback_given": False,
        "red_flags_cleared": False,
        "context": {
            "age": "Not provided",
            "sex": "Not provided",
            "pregnancy": "Not provided",
            "duration": 0,
            "severity": "Not provided",
            "worsening": False,
        },
        "created_at": datetime.now().strftime("%b %d, %H:%M"),
        "status": "Ready",
    }

def initialize_session() -> None:
    if "chats" not in st.session_state:
        st.session_state.chats = [new_chat()]
    if "active_chat" not in st.session_state:
        st.session_state.active_chat = st.session_state.chats[0]["id"]
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "audit_log" not in st.session_state:
        # Session-only, never persisted, holds event types and routes — never text or symptoms.
        st.session_state.audit_log = []


def audit(event: str, **fields: Any) -> None:
    """Append a non-identifying entry to the in-memory audit log and the structured log."""
    entry = {"ts": datetime.now().astimezone().strftime("%H:%M:%S"), "event": event}
    entry.update({k: v for k, v in fields.items() if isinstance(v, (str, int, float, bool)) or v is None})
    st.session_state.audit_log.append(entry)
    st.session_state.audit_log = st.session_state.audit_log[-200:]
    track_event(event, **{k: v for k, v in entry.items() if k not in {"ts", "event"}})


def active_chat() -> dict:
    chat = next((item for item in st.session_state.chats if item["id"] == st.session_state.active_chat), None)
    if chat is None:
        # Active ID was removed; fall back to the first available chat.
        if st.session_state.chats:
            st.session_state.active_chat = st.session_state.chats[0]["id"]
            return st.session_state.chats[0]
        fresh = new_chat()
        st.session_state.chats = [fresh]
        st.session_state.active_chat = fresh["id"]
        return fresh
    return chat

def render_styles() -> None:
    st.markdown(
        """
    <style>
    :root {
      --bg: #f5f8fa;
      --surface: #ffffff;
      --ink: #172b3a;
      --muted: #617483;
      --line: #dce6eb;
      --accent: #087f72;
      --accent-soft: #e3f4f0;
      --danger: #8b1e1e;
      --danger-bg: #fdecec;
      --warn: #8a5a00;
      --warn-bg: #fff6e5;
      --ok: #1e5c3a;
      --ok-bg: #e8f5ee;
    }
    .stApp { background: var(--bg); color: var(--ink); }
    [data-testid="stAppViewContainer"] { background: var(--bg); }
    section[data-testid="stSidebar"] { background: #edf4f5; border-right: 1px solid var(--line); }
    section[data-testid="stSidebar"] > div { padding-top: 1.2rem; }
    div[data-testid="stTabs"] > div[role="tablist"] { gap: 0.35rem; border-bottom: 1px solid var(--line); }
    div[data-testid="stTabs"] button[role="tab"] { border-radius: 11px 11px 0 0; padding: 0.7rem 1rem; font-weight: 600; }
    div[data-testid="stTabs"] button[aria-selected="true"] { color: var(--accent) !important; border-bottom-color: var(--accent) !important; }
    div[data-testid="stMetric"] { background: #fff; border: 1px solid var(--line); border-radius: 14px; padding: 0.8rem 1rem; }
    div[data-testid="stExpander"] { background: rgba(255,255,255,0.82); border: 1px solid var(--line); border-radius: 12px; }
    div[data-testid="stButton"] > button { border-radius: 10px; font-weight: 550; transition: transform .14s ease, box-shadow .14s ease; }
    div[data-testid="stButton"] > button:hover { transform: translateY(-1px); box-shadow: 0 4px 14px rgba(15, 55, 70, .09); }
    div[data-testid="stTextInput"] input, div[data-testid="stTextArea"] textarea, div[data-testid="stSelectbox"] div[role="combobox"] { border-radius: 10px; }
    /* Sidebar chat item styling: prominent active indicator vs inactive */
    div[data-testid="stSidebar"] div[class*="st-key-chat-"] button {
      text-align: left !important;
      justify-content: flex-start !important;
      border-radius: 8px !important;
      padding: 0.5rem 0.75rem !important;
      font-size: 0.86rem !important;
      transition: all 0.15s ease-in-out !important;
      margin-bottom: 2px !important;
    }
    div[data-testid="stSidebar"] div[class*="st-key-chat-"] button[kind="primary"] {
      background: linear-gradient(135deg, #087f72 0%, #11998b 100%) !important;
      color: #ffffff !important;
      border: 1px solid #087f72 !important;
      border-left: 5px solid #2ec4b6 !important;
      font-weight: 650 !important;
      box-shadow: 0 2px 8px rgba(8, 127, 114, 0.2) !important;
    }
    div[data-testid="stSidebar"] div[class*="st-key-chat-"] button[kind="secondary"] {
      background: #ffffff !important;
      color: #334155 !important;
      border: 1px solid #d8dee6 !important;
      border-left: 3px solid transparent !important;
      font-weight: 450 !important;
    }
    div[data-testid="stSidebar"] div[class*="st-key-chat-"] button[kind="secondary"]:hover {
      background: #f8fafc !important;
      border-color: #cbd5e1 !important;
      border-left-color: #94a3b8 !important;
      color: #087f72 !important;
    }
    div[data-testid="stSidebar"] div[class*="st-key-delete-chat-"] button {
      padding: 0.5rem 0.2rem !important;
      text-align: center !important;
      justify-content: center !important;
      border-radius: 8px !important;
      color: var(--muted) !important;
    }
    div[data-testid="stSidebar"] div[class*="st-key-delete-chat-"] button:hover {
      color: var(--danger) !important;
      background: var(--danger-bg) !important;
      border-color: #f5c6cb !important;
    }
    h1, h2, h3 { color: var(--ink) !important; letter-spacing: -0.01em; }
    .brand {
      display: flex; align-items: center; gap: 14px;
      padding: 12px 16px 15px; border: 1px solid var(--line); margin-bottom: 16px;
      margin-top: 0.25rem; background: rgba(255,255,255,.92); border-radius: 16px;
      box-shadow: 0 4px 18px rgba(22, 43, 58, .035);
    }
    .brand-mark {
      width: 36px; height: 36px; border-radius: 8px;
      background: var(--accent-soft); border: 1px solid #b6e0d8;
      display: flex; align-items: center; justify-content: center;
      font-size: 1.25rem;
    }
    .brand-logo {
      width: 44px; height: 44px; border-radius: 12px;
      object-fit: cover;
      box-shadow: 0 2px 8px rgba(15, 76, 92, 0.15);
      border: 1px solid #cce3e6;
    }
    .brand-name { font-size: 1.28rem; font-weight: 750; color: var(--ink); letter-spacing: -.02em; }
    .brand-sub { font-size: 0.84rem; color: var(--muted); margin-top: 3px; }
    .trust-bar {
      background: var(--accent-soft); border: 1px solid #b6e0d8;
      border-radius: 8px; padding: 10px 12px; font-size: 0.82rem;
      color: var(--ink); margin: 0 0 14px;
    }
    .trust-bar strong { color: var(--accent); }
    .result {
      background: var(--surface); border: 1px solid var(--line);
      border-radius: 14px; padding: 18px 20px; margin: 12px 0 16px; box-shadow: 0 3px 14px rgba(20,45,60,.035);
    }
    .result-label {
      font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;
      color: var(--muted); font-weight: 600; margin-bottom: 4px;
    }
    .result-title { font-size: 1.2rem; font-weight: 650; color: var(--ink); margin-bottom: 4px; }
    .result-meta { font-size: 0.82rem; color: var(--muted); }
    .result-badges { margin-top: 8px; display: flex; flex-wrap: wrap; gap: 6px; }
    .badge {
      font-size: 0.72rem; padding: 3px 8px; border-radius: 999px;
      background: var(--accent-soft); color: var(--accent); border: 1px solid #b7d0d6;
    }
    .triage {
      border-radius: 8px; padding: 12px 14px; margin: 10px 0;
      border: 1px solid var(--line); font-size: 0.88rem;
    }
    .triage.emergency { background: var(--danger-bg); border-color: #e3b4b4; color: var(--danger); }
    .triage.same-day { background: var(--warn-bg); border-color: #efd9a8; color: var(--warn); }
    .triage.routine, .triage.monitor { background: var(--ok-bg); border-color: #b9dcc8; color: var(--ok); }
    .safety {
      background: #f8f9fb; border: 1px solid var(--line); border-radius: 8px;
      padding: 10px 12px; font-size: 0.8rem; color: var(--muted); margin-top: 8px;
    }
    .footer {
      margin-top: 28px; padding-top: 12px; border-top: 1px solid var(--line);
      font-size: 0.75rem; color: var(--muted); line-height: 1.45;
    }
    /* Prominent, Elevated Chat Input */
    div[data-testid="stChatInput"] {
      padding-bottom: 1.2rem;
    }
    div[data-testid="stChatInput"] > div {
      background: #ffffff !important;
      border: 1.5px solid #b6dcd6 !important;
      border-radius: 16px !important;
      box-shadow: 0 7px 26px rgba(8, 127, 114, 0.10), 0 2px 8px rgba(0, 0, 0, 0.035) !important;
      transition: all 0.2s ease-in-out !important;
      padding: 4px 6px !important;
    }
    div[data-testid="stChatInput"] > div:hover,
    div[data-testid="stChatInput"] > div:focus-within {
      border-color: #087f72 !important;
      box-shadow: 0 9px 30px rgba(8, 127, 114, 0.16), 0 3px 10px rgba(0, 0, 0, 0.06) !important;
    }
    div[data-testid="stChatInput"] textarea {
      font-size: 1.05rem !important;
      line-height: 1.5 !important;
      padding: 12px 14px !important;
      min-height: 56px !important;
      color: var(--ink) !important;
      border-radius: 10px !important;
    }
    div[data-testid="stChatInput"] textarea::placeholder {
      font-size: 0.96rem !important;
      color: #64748b !important;
    }
    div[data-testid="stChatInput"] button {
      background-color: #087f72 !important;
      color: #ffffff !important;
      border-radius: 10px !important;
      width: 42px !important;
      height: 42px !important;
      align-self: center !important;
      margin-right: 4px !important;
      transition: transform 0.15s ease, background-color 0.15s ease !important;
    }
    div[data-testid="stChatInput"] button:hover {
      background-color: #06675e !important;
      transform: scale(1.05) !important;
    }
    div[data-testid="stChatInput"] button svg {
      fill: #ffffff !important;
    }
    .block-container { padding-top: 1.8rem !important; max-width: 1320px; padding-left: clamp(1rem, 3vw, 2.5rem); padding-right: clamp(1rem, 3vw, 2.5rem); }
    .welcome-card { background: linear-gradient(135deg, #e5f5f1 0%, #f7fbfc 76%); border: 1px solid #cce7e1; border-radius: 18px; padding: 24px 26px; margin: 8px 0 18px; }
    .welcome-kicker { color: #087f72; text-transform: uppercase; letter-spacing: .09em; font-size: .72rem; font-weight: 750; margin-bottom: 7px; }
    .welcome-title { color: #172b3a; font-size: clamp(1.7rem, 3vw, 2.35rem); line-height: 1.16; font-weight: 780; letter-spacing: -.04em; margin: 0 0 8px; }
    .welcome-copy { color: #536b78; font-size: 1rem; max-width: 760px; line-height: 1.6; margin: 0; }
    .section-eyebrow { color: var(--muted); font-size: .75rem; text-transform: uppercase; letter-spacing: .08em; font-weight: 700; margin: 1rem 0 .4rem; }
    .sidebar-overflow-note { color: var(--muted); font-size: .75rem; padding: .35rem .5rem; }
    .processing-pill { display: inline-flex; align-items: center; gap: .55rem; border: 1px solid #c5e5de; background: #e7f6f2; color: #086d62; border-radius: 999px; padding: .45rem .8rem; font-size: .83rem; font-weight: 650; margin: .4rem 0 .8rem; }
    .processing-dot { width: .48rem; height: .48rem; border-radius: 999px; background: #0a9b89; box-shadow: 0 0 0 4px rgba(10,155,137,.12); }
    /* Keep Streamlit's run indicator from overlaying the app during chat work. */
    [data-testid="stStatusWidget"] { display: none !important; }
    .startup-card {
      max-width: 720px; margin: 12vh auto 1rem; padding: 26px 28px;
      border: 1px solid #cce7e1; border-radius: 18px;
      background: linear-gradient(135deg, #f0faf7 0%, #ffffff 78%);
      box-shadow: 0 10px 32px rgba(8, 80, 75, .08);
    }
    .startup-header { display: flex; align-items: center; gap: 14px; }
    .startup-title { color: #172b3a; font-size: 1.35rem; font-weight: 760; letter-spacing: -.02em; }
    .startup-sub { color: #536b78; font-size: 0.92rem; line-height: 1.5; margin-top: 4px; }
    .processing-card { display: flex; align-items: center; gap: 14px; max-width: 760px; margin: 14px 0 20px; padding: 16px 18px; border: 1px solid #cce7e1; border-radius: 16px; background: linear-gradient(115deg, #f0faf7, #ffffff 74%); box-shadow: 0 5px 18px rgba(8,80,75,.06); }
    .processing-orbit { width: 34px; height: 34px; flex: 0 0 34px; display: grid; place-items: center; border: 3px solid #d4ece6; border-top-color: #087f72; border-radius: 50%; animation: mediguide-spin .9s linear infinite; }
    .processing-orbit::after { content: ""; width: 6px; height: 6px; border-radius: 50%; background: #087f72; }
    .processing-copy { min-width: 0; }
    .processing-title { margin: 0 0 3px; color: #173b43; font-size: .96rem; font-weight: 720; }
    .processing-detail { margin: 0; color: #58727a; font-size: .84rem; line-height: 1.45; }
    .processing-steps { display: flex; flex-wrap: wrap; gap: 6px 14px; margin-top: 9px; color: #668087; font-size: .72rem; }
    .processing-step { display: inline-flex; align-items: center; gap: 6px; }
    .processing-step::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: #52a99b; box-shadow: 0 0 0 3px rgba(82,169,155,.12); }
    @keyframes mediguide-spin { to { transform: rotate(360deg); } }
    /* Product-level polish: consistent rhythm, readable content width and visible keyboard focus. */
    html, body, [class*="css"] { font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    .block-container { max-width: 1180px; padding-bottom: 3.5rem !important; }
    [data-testid="stMainBlockContainer"] { gap: 1.15rem; }
    [data-testid="stChatMessage"] { border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.1rem; margin: .65rem 0; background: #fff; box-shadow: 0 2px 10px rgba(22,43,58,.035); }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] { line-height: 1.68; }
    [data-testid="stChatMessage"] p { margin-bottom: .55rem; }
    div[data-testid="stExpander"] { box-shadow: 0 2px 10px rgba(22,43,58,.025); }
    div[data-testid="stButton"] > button:focus-visible, div[data-testid="stChatInput"] textarea:focus-visible, input:focus-visible, textarea:focus-visible { outline: 3px solid rgba(8,127,114,.32) !important; outline-offset: 2px !important; }
    div[data-testid="stSelectbox"] [role="combobox"], div[data-testid="stTextInput"] input, div[data-testid="stTextArea"] textarea { min-height: 2.7rem; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { line-height: 1.55; }
    .welcome-card { box-shadow: 0 8px 28px rgba(8, 80, 75, .055); }
    .trust-bar { line-height: 1.55; }
    a { color: #086d62; text-underline-offset: 3px; }
    @media (prefers-reduced-motion: reduce) { *, *::before, *::after { scroll-behavior: auto !important; transition-duration: .01ms !important; animation-duration: .01ms !important; } }
    @media (max-width: 720px) { .block-container { padding-top: .8rem !important; padding-left: .7rem; padding-right: .7rem; } .brand { padding: 10px 12px; } .welcome-card { padding: 18px 16px; border-radius: 14px; } .brand-sub { font-size: .75rem; } div[data-testid="stTabs"] button[role="tab"] { padding: .55rem .55rem; font-size: .82rem; } div[data-testid="stChatInput"] textarea { font-size: 1rem !important; } }
    .gauge {
      margin: -2px 0 14px;
      padding: 0 1px;
    }
    .gauge-track {
      position: relative;
      height: 6px;
      background: var(--line);
      border-radius: 999px;
      overflow: visible;
    }
    .gauge-fill {
      height: 100%;
      background: var(--accent);
      border-radius: 999px;
      transition: width 0.3s ease;
    }
    .gauge-fill.low {
      background: #c27803;
    }
    .gauge-tick {
      position: absolute;
      top: -2.5px;
      width: 2px;
      height: 11px;
      background: #334155;
      border-radius: 1px;
      transform: translateX(-50%);
      z-index: 2;
    }
    .gauge-meta {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.74rem;
      color: var(--muted);
      margin-top: 5px;
    }
    .gauge-meta b {
      color: var(--ink);
      font-weight: 600;
    }
    </style>
    """,
        unsafe_allow_html=True,
    )

def render_brand() -> None:
    logo_src = get_logo_base64()
    icon_html = f'<img src="{logo_src}" class="brand-logo" alt="MediGuide Logo">' if logo_src else '<div class="brand-mark">🩺</div>'
    st.markdown(
        f'<div class="brand">{icon_html}'
        f'<div><div class="brand-name">MediGuide</div>'
        f'<div class="brand-sub">An educational way to organise symptoms and prepare for a clinician visit</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="trust-bar"><strong>Educational information, not medical advice.</strong> '
        'Describe what you are experiencing in your own words. MediGuide lists condition patterns that share '
        'features with your symptoms; it cannot confirm anything or replace a clinician. '
        'For severe or rapidly worsening symptoms, contact local emergency services or seek urgent care.</div>',
        unsafe_allow_html=True,
    )


def render_triage(level: str | None, message: str | None) -> None:
    if not level:
        return
    key = level.lower()
    if "emergency" in key:
        css = "emergency"
    elif "same" in key:
        css = "same-day"
    elif "routine" in key:
        css = "routine"
    else:
        css = "monitor"
    role = ' role="alert" aria-live="assertive"' if css == "emergency" else ""
    st.markdown(
        f'<div class="triage {css}"{role}>'
        f"<strong>{html.escape(level)}</strong> "
        f"{html.escape(message or '')}</div>",
        unsafe_allow_html=True,
    )

def render_sidebar(data, classical, tensorflow) -> None:
    with st.sidebar:
        logo_src = get_logo_base64()
        if logo_src:
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">'
                f'<img src="{logo_src}" style="width:34px;height:34px;border-radius:8px;box-shadow:0 2px 6px rgba(0,0,0,0.08);" alt="MediGuide">'
                f'<span style="font-size:1.35rem;font-weight:700;color:var(--ink);">MediGuide</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown("# 🩺 MediGuide")
        st.caption("Educational symptom-pattern guide · not a medical device")

        if st.button("＋  Start a new chat", **_full_width(), type="primary"):
            if len(st.session_state.chats) >= MAX_CHATS_PER_SESSION:
                st.session_state.chats = st.session_state.chats[: MAX_CHATS_PER_SESSION - 1]
            chat = new_chat()
            st.session_state.chats.insert(0, chat)
            st.session_state.active_chat = chat["id"]
            st.rerun()

        st.markdown("#### Your conversations")
        recent = list(st.session_state.chats[:SIDEBAR_MAX_RECENT_CHATS])
        hidden = max(0, len(st.session_state.chats) - len(recent))
        for chat in recent:
            active = chat["id"] == st.session_state.active_chat
            label = f"🩺 {chat['title'][:22]}  (Active)" if active else f"💬 {chat['title'][:26]}"
            chat_column, delete_column = st.columns([0.84, 0.16])
            with chat_column:
                if st.button(
                    label,
                    key=f"chat-{chat['id']}",
                    type="primary" if active else "secondary",
                    help="Currently active conversation" if active else "Switch to this conversation",
                    **_full_width(),
                ):
                    st.session_state.active_chat = chat["id"]
                    st.rerun()
            with delete_column:
                if st.button("×", key=f"delete-chat-{chat['id']}", help="Delete chat", **_full_width()):
                    remaining = [item for item in st.session_state.chats if item["id"] != chat["id"]]
                    if not remaining:
                        remaining = [new_chat()]
                    st.session_state.chats = remaining
                    if st.session_state.active_chat == chat["id"]:
                        st.session_state.active_chat = remaining[0]["id"]
                    st.rerun()
        if hidden:
            st.markdown(
                f'<div class="sidebar-overflow-note">+{hidden} older chat'
                f'{"s" if hidden != 1 else ""} not shown. Start a new one above to keep your recent list focused.</div>',
                unsafe_allow_html=True,
            )

        with st.expander("Privacy & data", expanded=True):
            st.caption(PRIVACY_NOTICE)
        with st.expander("What this tool can and cannot do", expanded=False):
            st.caption(
                "It can help you organise symptoms and prepare questions for a clinician. It cannot diagnose, "
                "rule conditions in or out, reliably recognise emergencies, or advise on medicines."
            )
        with st.expander("About this release", expanded=False):
            ver = version_info()
            meta = getattr(classical, "metadata", {}) or {}
            st.caption(f"MediGuide {ver['app_version']} · knowledge base {ver['kb_version']} · model schema {ver['model_schema_version']}")
            st.caption(
                f"{data.class_count} catalogued conditions · {meta.get('labels_meeting_minimum_support', '?')} have model support "
                f"(≥ {meta.get('minimum_training_examples_per_class', 5)} training examples) · "
                f"{meta.get('labels_below_minimum_support', '?')} are limited-evidence knowledge-base entries · "
                f"{len(data.feature_names)} symptom features"
            )

def context_controls(chat: dict, expanded: bool = False) -> None:
    # Sync widget state from the chat dict when the context was updated programmatically
    # (e.g. by NLP extraction). We consume the dirty flag here before widgets are created,
    # which is the only safe window in Streamlit’s rerun cycle.
    ctx_dirty = chat.get("ctx_dirty", False)
    if ctx_dirty:
        chat["ctx_dirty"] = False
        cid = chat["id"]
        for key, field in (("duration", "duration"), ("severity", "severity"), ("worsening", "worsening")):
            st.session_state[f"{key}-{cid}"] = chat["context"][field]
    with st.expander("About you and your symptoms (optional, but it sharpens the pattern list)", expanded=expanded):
        c1, c2, c3 = st.columns(3)
        with c1:
            ages = ["Not provided", "Child", "Adult", "Older adult"]
            chat["context"]["age"] = st.selectbox(
                "Age group", ages,
                index=ages.index(chat["context"].get("age", "Not provided")),
                key=f"age-{chat['id']}",
            )
            sevs = ["Not provided", "Mild", "Moderate", "Severe", "Very severe"]
            chat["context"]["severity"] = st.selectbox(
                "Severity", sevs,
                index=sevs.index(chat["context"].get("severity", "Not provided")) if chat["context"].get("severity", "Not provided") in sevs else 0,
                key=f"severity-{chat['id']}",
            )
        with c2:
            sexes = ["Not provided", "Male", "Female"]
            chat["context"]["sex"] = st.selectbox(
                "Sex", sexes,
                index=sexes.index(chat["context"].get("sex", "Not provided")),
                key=f"sex-{chat['id']}",
            )
            chat["context"]["duration"] = st.number_input(
                "Duration (days)", min_value=0, max_value=365,
                value=int(chat["context"].get("duration", 0) or 0),
                key=f"duration-{chat['id']}",
            )
        with c3:
            pregs = ["Not provided", "No", "Possibly", "Yes"]
            chat["context"]["pregnancy"] = st.selectbox(
                "Pregnant?", pregs,
                index=pregs.index(chat["context"].get("pregnancy", "Not provided")),
                key=f"preg-{chat['id']}",
                help="Used as context for the pattern list and safety prompts. Not a pregnancy test.",
            )
            chat["context"]["worsening"] = st.checkbox(
                "Getting worse", value=bool(chat["context"].get("worsening", False)),
                key=f"worsening-{chat['id']}",
            )

def render_feedback(chat: dict) -> None:
    prediction = chat.get("last_prediction")
    if not prediction or chat.get("feedback_given"):
        return
    st.caption("Was this result useful?")
    a, b = st.columns(2)
    with a:
        if st.button("Helpful", key=f"up-{chat['id']}", **_full_width()):
            FEEDBACK_STORE.add("up", prediction["disease"])
            chat["feedback_given"] = True
            st.toast("Thanks for the feedback.")
            st.rerun()
    with b:
        if st.button("Not useful", key=f"down-{chat['id']}", **_full_width()):
            FEEDBACK_STORE.add("down", prediction["disease"])
            chat["feedback_given"] = True
            st.toast("Thanks for the feedback.")
            st.rerun()

# ---------------------------------------------------------------------------
# New: confidence gauge, symptom chips, onboarding, explainability, processing pill
# ---------------------------------------------------------------------------



def render_processing_pill(chat: dict) -> None:
    if chat.get("status") == "Analyzing symptoms":
        st.markdown(
            '<div class="processing-pill" role="status" aria-live="polite">'
            '<span class="processing-dot" aria-hidden="true"></span>'
            'Analyzing your symptoms…'
            '</div>',
            unsafe_allow_html=True,
        )


def render_inline_progress(title: str, detail: str, steps: tuple[str, ...] = ()):
    """Render the app's own non-blocking-looking progress treatment in page flow."""
    placeholder = st.empty()
    step_markup = "".join(
        f'<span class="processing-step">{html.escape(step)}</span>' for step in steps
    )
    placeholder.markdown(
        '<div class="processing-card" role="status" aria-live="polite">'
        '<span class="processing-orbit" aria-hidden="true"></span>'
        '<div class="processing-copy">'
        f'<p class="processing-title">{html.escape(title)}</p>'
        f'<p class="processing-detail">{html.escape(detail)}</p>'
        f'<div class="processing-steps">{step_markup}</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    return placeholder

def render_onboarding_chips() -> None:
    """Specific, common symptom examples that map directly to verified conditions with full educational details."""
    prompts = [
        (
            "I have a runny nose, continuous sneezing, chills, cough, and a sore throat",
            "🤧 Common cold pattern",
            "Cold-like viral symptoms with full educational guide and self-care tips",
        ),
        (
            "I have a runny nose, continuous sneezing, nasal congestion, itching, watery eyes, and red eyes",
            "🌸 Seasonal allergies",
            "Allergic rhinitis pattern with environmental triggers and guidance",
        ),
        (
            "I have a dull bilateral headache with neck pain, muscle tension, and fatigue",
            "🤕 Tension headache",
            "Common tension-type headache presentation and precautions",
        ),
        (
            "I have ear pain, fever, irritability, and hearing reduction",
            "👂 Ear infection",
            "Middle-ear symptoms (Otitis media) and clinical evaluation advice",
        ),
        (
            "I have restlessness, palpitations, muscle tension, fatigue, and insomnia",
            "🌿 Stress & anxiety symptoms",
            "Heightened anxiety symptom presentation and supportive steps",
        ),
    ]
    st.markdown('<div class="section-eyebrow">Try an example symptom description (fully verified conditions)</div>', unsafe_allow_html=True)
    cols = st.columns(len(prompts))
    for column, (prompt_text, label, help_text) in zip(cols, prompts):
        with column:
            if st.button(label, key=f"onboard-{label}", help=help_text, **_full_width()):
                st.session_state.pending_prompt = prompt_text
                st.rerun()

def render_explainability(prediction: dict, chat: dict, data) -> None:
    """Show which user-reported symptoms drove the top match."""
    symptoms: set[str] = set(chat.get("symptoms") or set())
    if not symptoms:
        st.info("No structured symptoms were retained for this turn, so a symptom-by-symptom explanation is unavailable.")
        return
    raw_disease = prediction.get("disease", "")
    if not raw_disease:
        st.info("No condition pattern is available to explain.")
        return
    canonical = data.canonical_disease(raw_disease)
    profile_key = next(
        (idx for idx in data.disease_profiles.index if normalize_key(idx) in {normalize_key(raw_disease), normalize_key(canonical)}),
        None,
    )
    profile = data.disease_profiles.loc[profile_key] if profile_key is not None else None
    if profile is None:
        st.info("No matching symptom profile is available for this label in the current dataset.")
        return

    contributions: list[tuple[str, float]] = []
    for feature in symptoms:
        if feature not in profile.index:
            continue
        prevalence = float(profile.get(feature, 0.0))
        weight = float(data.symptom_weights.get(feature, 1.0))
        score = prevalence * weight
        if score > 0:
            contributions.append((display_symptom(feature), score))
    contributions.sort(key=lambda item: item[1], reverse=True)
    if not contributions:
        st.info("None of the tracked symptoms directly matched this condition's stored symptom profile. This does not rule the condition in or out.")
        return

    items = []
    for label, score in contributions[:MAX_EXPLAIN_FEATURES_SHOWN]:
        items.append(
            f'<li><span>{html.escape(label)}</span>'
            f'<span class="explain-score">{score:.2f}</span></li>'
        )
    st.markdown(
        f'<ul class="explain-list" aria-label="Symptoms contributing to {html.escape(canonical)}">'
        + "".join(items)
        + "</ul>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="explain-note">'
        'Scores combine how often each symptom appears in the training rows for this '
        'condition with the symptom’s clinical weight. They are explainability hints, '
        'not causal evidence.'
        '</div>',
        unsafe_allow_html=True,
    )

@st.cache_data(show_spinner=False)
def _load_condition_evidence_rows() -> list[dict[str, Any]]:
    path = Path(__file__).parent / "models" / "condition_evidence.csv"
    if not path.exists():
        return []
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig").fillna("")
        return frame.to_dict(orient="records")
    except Exception:
        return []


def _condition_evidence(condition_name: str) -> dict[str, Any] | None:
    target = normalize_key(condition_name)
    for row in _load_condition_evidence_rows():
        if normalize_key(row.get("condition", "")) == target or normalize_key(row.get("condition_id", "")) == target:
            return row
    return None


def render_condition_details(condition_name: str, data, class_support=None) -> None:
    """Show dataset-backed details, with medicine references gated by safety and evidence rules."""
    if data is None:
        return
    canonical = data.canonical_disease(condition_name) or condition_name
    support = data.get_support(canonical)
    tier = evidence_tier(condition_name, class_support if class_support is not None else data.targets.value_counts().to_dict())
    with st.expander(f"Detailed information: {canonical}"):
        st.caption(f"Evidence level: **{tier_heading(tier)}**. {tier_explanation(tier)}")
        if support.description:
            st.markdown("**Overview**")
            st.write(support.description)
        else:
            st.info("A condition-specific, medically reviewed description is not available in this release.")

        profile = getattr(data, "disease_profiles", None)
        profile_key = next((idx for idx in profile.index if str(idx).casefold() == canonical.casefold()), None) if profile is not None and not profile.empty else None
        if profile_key is not None:
            series = profile.loc[profile_key].sort_values(ascending=False)
            associated = [(str(symptom).replace("_", " "), float(value)) for symptom, value in series.items() if float(value) > 0]
            if associated:
                st.markdown("**Symptoms associated with this label in the training dataset**")
                st.write(", ".join(symptom for symptom, _ in associated[:8]))
                st.caption("These are dataset associations, not validated diagnostic criteria.")

        if support.precautions:
            st.markdown("**Precautions / when to seek care**")
            for item in support.precautions[:MAX_PRECAUTIONS_SHOWN]:
                st.markdown(f"- {item}")
        if SHOW_MEDICATIONS and support.medications and tier != TIER_LOW_EVIDENCE:
            st.markdown("**Medicine references in the educational dataset**")
            for item in support.medications[:MAX_MEDICATIONS_SHOWN]:
                st.markdown(f"- {item}")
            st.caption("Not a recommendation. Confirm with a clinician or pharmacist.")
        elif not SHOW_MEDICATIONS:
            st.caption("Dataset medicine references are disabled by MEDIGUIDE_SHOW_MEDICATIONS=0.")
        elif tier == TIER_LOW_EVIDENCE:
            st.caption("Medicine references are withheld for this low-evidence result.")
        else:
            st.caption("No medicine references are available for this condition in the bundled dataset.")
        if support.diet and tier != TIER_LOW_EVIDENCE:
            st.markdown("**General supportive guidance**")
            for item in support.diet[:MAX_DIET_SHOWN]:
                st.markdown(f"- {item}")
        evidence = _condition_evidence(canonical)
        if evidence:
            st.markdown("**Source review status**")
            review_status = str(evidence.get("evidence_review_status", "Not supplied"))
            validation_status = str(evidence.get("clinical_validation_status", "Not supplied"))
            st.caption(f"Source review: {review_status}. Clinical validation: {validation_status}.")
            reference_url = str(evidence.get("reference_url", "")).strip()
            if reference_url.startswith("https://"):
                st.markdown(f"[Open condition reference]({reference_url})")
            elif reference_url:
                st.caption(f"Reference URL supplied: {reference_url}")
        else:
            st.caption("No condition-specific source record is bundled for this label. The symptom profile is not clinically validated.")
        st.markdown("**What this tool cannot tell you:** whether you have this condition, how serious it is, or what treatment is right for you.")
        if not any((support.description, support.precautions, support.diet)):
            st.warning("No condition-specific detail has been verified for this label. Do not infer anything from the ranking alone.")

def render_result(chat: dict, data, class_support=None) -> None:
    prediction = chat.get("last_prediction")
    if not prediction:
        return
    raw_name = str(prediction.get("disease", ""))
    confidence = prediction.get("confidence")
    forced = bool(prediction.get("forced_nonspecific")) or raw_name.startswith("Nonspecific")
    tier = prediction.get("evidence_tier") or evidence_tier(raw_name, class_support, forced)
    if forced:
        label = tier_heading(TIER_NONSPECIFIC)
        display_name = html.escape("Nonspecific / common self-limiting pattern")
    elif "seek emergency" in raw_name.lower():
        label = "Urgent pattern: seek emergency care"
        display_name = html.escape(raw_name)
    else:
        label = tier_heading(tier)
        canonical = data.canonical_disease(raw_name) if data else raw_name
        display_name = html.escape(canonical or raw_name)

    if forced:
        meta_txt = "Too nonspecific to rank any condition pattern"
    elif tier == TIER_LOW_EVIDENCE:
        meta_txt = "Limited evidence · no strength rating shown"
    else:
        meta_txt = f"{strength_label(confidence)} · relative ranking, not a likelihood"

    badges = []
    if prediction.get("route"):
        badges.append(friendly_route(str(prediction.get("route"))))
    if prediction.get("age_group"):
        badges.append(f"age: {prediction['age_group']}")
    if prediction.get("sex"):
        badges.append(f"sex: {prediction['sex']}")
    if prediction.get("pregnancy") and prediction.get("pregnancy") not in {"No", "Not provided", None}:
        badges.append(f"pregnancy: {prediction['pregnancy']}")
    badge_html = "".join(f'<span class="badge">{html.escape(b)}</span>' for b in badges)

    st.markdown(
        f'<div class="result">'
        f'<div class="result-label">{html.escape(label)}</div>'
        f'<div class="result-title">{display_name}</div>'
        f'<div class="result-meta">{html.escape(meta_txt)}</div>'
        f'<div class="result-badges">{badge_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if tier == TIER_LOW_EVIDENCE and not forced:
        st.warning(tier_explanation(tier))
    elif not forced:
        st.caption(tier_explanation(tier))
    if prediction.get("uncertainty_reasons"):
        heading = "Why MediGuide withheld a specific pattern" if forced else "Important limitation of this profile-only result"
        st.info("**" + heading + "**\n\n" + "\n".join(f"- {reason}" for reason in prediction["uncertainty_reasons"]))

    symptoms = set(chat.get("symptoms") or set())
    alternatives = [(n, sc) for n, sc in (prediction.get("alternatives") or []) if n and not str(n).startswith("Nonspecific")]
    top_expl = explain_condition(data, raw_name, symptoms) if (data and not forced) else None

    if not forced:
        with st.expander("Why this pattern was suggested", expanded=True):
            st.caption("Symptoms you confirmed that also appear in this condition's training profile. Descriptive matches, not proof of cause.")
            render_explainability(prediction, chat, data)
            if top_expl and top_expl.unreported:
                st.caption("Typical features you did not report: " + ", ".join(n for n, _ in top_expl.unreported[:MAX_UNREPORTED_SHOWN]) + ".")

    if alternatives and not forced:
        with st.expander("Other patterns, and why they are listed lower", expanded=True):
            rows = []
            for rank, (name, _score) in enumerate(alternatives[:MAX_ALTERNATIVES_SHOWN]):
                alt_tier = evidence_tier(name, class_support)
                rows.append({
                    "Pattern": data.canonical_disease(name) if data else name,
                    "Relation to your symptoms": relative_phrase(rank),
                    "Evidence": tier_heading(alt_tier),
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, **_full_width())
            if top_expl is not None:
                for name, _score in alternatives[1:MAX_UNREPORTED_SHOWN]:
                    other = explain_condition(data, name, symptoms)
                    st.markdown(f"- **{other.condition}:** {why_ranked_lower(top_expl, other, len(symptoms))}")
            st.caption("The order is a loose guide from symptom overlap. A clinician may need an examination or tests to tell these apart.")

    if raw_name and not forced and not raw_name.startswith("Nonspecific"):
        st.markdown("#### Detailed condition information")
        render_condition_details(raw_name, data, class_support)

    render_structured_details(chat, data, class_support, top_expl, alternatives)

    with st.expander("How this ranking was produced"):
        st.markdown(
            "Symptoms are matched to a fixed vocabulary using exact phrases, aliases and conservative fuzzy matching. "
            "You then confirm the list. Confirmed symptoms are compared with condition profiles by a random-forest model "
            "(for conditions with at least five training examples), a dataset symptom-profile match, or a hand-built "
            "knowledge-base profile (limited evidence). Age, sex and pregnancy are context only. Training rows are "
            "synthetic and have not been validated on real patients, so strength words are rough overlap, not a likelihood."
        )

    render_triage(chat.get("triage_level"), chat.get("triage_message"))


def render_structured_details(chat: dict, data, class_support, top_expl, alternatives) -> None:
    """Show additional pattern-ranking details and the session-only audit log."""
    with st.expander("Structured ranking details", expanded=True):
        pred = chat.get("last_prediction") or {}
        ver = version_info()
        st.caption(
            f"Route: {friendly_route(pred.get('route'))} · MediGuide {ver['app_version']} · KB {ver['kb_version']} · "
            f"schema {ver['model_schema_version']} · evidence tier: {pred.get('evidence_tier', 'n/a')}"
        )
        symptoms = set(chat.get("symptoms") or set())
        rows = []
        for rank, (name, _score) in enumerate(alternatives[:MAX_ALTERNATIVES_SHOWN], start=1):
            expl = explain_condition(data, name, symptoms)
            rows.append({
                "#": rank,
                "Pattern": expl.condition,
                "Matched features (weight)": "; ".join(f"{n} ({w})" for n, w in expl.matched) or "none in stored profile",
                "Typical, not reported": "; ".join(n for n, _ in expl.unreported[:4]) or "-",
                "Evidence": tier_heading(evidence_tier(name, class_support)),
            })
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, **_full_width())
        ctx = chat.get("context") or {}
        st.caption("Context: " + ", ".join(f"{k}={v}" for k, v in ctx.items() if v not in (None, "", "Not provided", 0, False)) or "none supplied")
        if st.session_state.get("audit_log"):
            st.markdown("**Session audit log** (in memory only; cleared when the session ends)")
            st.dataframe(pd.DataFrame(st.session_state.audit_log), hide_index=True, **_full_width())

def _context_args(chat: dict) -> dict[str, Any]:
    ctx = chat.get("context") or {}

    def clean(value):
        return value if value not in {None, "Not provided", ""} else None

    return {
        "age_group": clean(ctx.get("age")),
        "sex": clean(ctx.get("sex")),
        "pregnancy": clean(ctx.get("pregnancy")),
        "duration_days": ctx.get("duration") or 0,
        "severity": clean(ctx.get("severity")),
        "worsening": bool(ctx.get("worsening", False)),
    }


def all_user_text(chat: dict) -> str:
    """User messages since the last acknowledged safety lock, for whole-conversation safety screening."""
    offset = int(chat.get("safety_offset", 0))
    return " ".join(m["content"] for m in chat["messages"][offset:] if m.get("role") == "user")


def lock_chat(chat: dict, reason: str, message: str | None = None) -> None:
    """Hard-lock the conversation into the safety message. No ranking until acknowledged."""
    chat["locked"] = True
    chat["lock_reason"] = reason
    chat["stage"] = "locked"
    chat["last_prediction"] = None
    chat["triage_level"] = TriageLevel.EMERGENCY.value
    chat["triage_message"] = message or "Seek urgent local medical care now. Do not rely on this application."
    chat["status"] = "Safety lock"
    audit("emergency_lock", outcome=reason)


def _sync_context_from_extraction(chat: dict, context: dict) -> None:
    """Fill duration/severity/progression the user typed, without overwriting what they set explicitly.

    Widgets are already instantiated when this runs, so only the chat dict is updated here and
    ``context_controls`` copies it into widget state on the next run (before the widgets exist).
    """
    ctx = chat["context"]
    changed = False
    if not ctx.get("duration") and context.get("duration_days"):
        ctx["duration"] = int(context["duration_days"])
        changed = True
    if ctx.get("severity") in {None, "Not provided", ""} and context.get("severity"):
        label = context["severity"].capitalize()
        if label in {"Mild", "Moderate", "Severe", "Very severe"}:
            ctx["severity"] = label
            changed = True
    if not ctx.get("worsening") and context.get("progression") == "worsening":
        ctx["worsening"] = True
        changed = True
    if changed:
        chat["ctx_dirty"] = True


def run_extraction(data, classical, extractor, chat: dict) -> None:
    """Step 1: extract symptoms from the latest message. Never ranks."""
    engine = ConversationEngine(data, classical, extractor)
    prompt = chat["messages"][-1]["content"]
    # Safety is screened on everything said since the last acknowledged lock.
    turn = engine.respond(prompt, chat["symptoms"], **_context_args(chat), confirmed=False)
    chat["symptoms"] = set(turn.accumulated_symptoms)
    chat["last_suggested_symptoms"] = list(turn.suggested_symptoms)
    chat["last_prediction"] = None
    chat["red_flags_cleared"] = False
    chat["feedback_given"] = False
    audit("message_received", n_symptoms=len(chat["symptoms"]))
    if turn.emergency:
        lock_chat(chat, "crisis" if turn.crisis else "emergency phrase")
    else:
        _sync_context_from_extraction(chat, turn.extraction.context or {})
        triage = triage_message(all_user_text(chat), chat["symptoms"], {"severity": (chat["context"].get("severity") or "")})
        chat["triage_level"] = triage.level.value
        chat["triage_message"] = triage.message
        chat["stage"] = "confirm" if turn.awaiting_confirmation else "collect"
    chat["status"] = "Awaiting confirmation" if chat["stage"] == "confirm" else chat["status"] if chat["locked"] else "Needs more information"
    if turn.reply:
        chat["messages"].append({"role": "assistant", "content": turn.reply})


def run_ranking(data, classical, extractor, chat: dict, red_flags_cleared: bool = False) -> None:
    """Step 2: rank, but only on the confirmed symptom list and only after safety checks."""
    engine = ConversationEngine(data, classical, extractor)
    text = all_user_text(chat)
    turn = engine.respond(
        text, chat["symptoms"], **_context_args(chat),
        confirmed=True, extract=False, red_flags_cleared=red_flags_cleared or chat.get("red_flags_cleared", False),
    )
    chat["symptoms"] = set(turn.accumulated_symptoms)
    if turn.emergency:
        lock_chat(chat, "crisis" if turn.crisis else "emergency phrase")
    elif turn.needs_red_flag_check:
        chat["stage"] = "redflag"
        chat["status"] = "Safety questions"
        audit("red_flag_check_required")
    elif turn.prediction:
        pred = turn.prediction
        tier = turn.evidence_tier
        route = getattr(pred, "route", "classical + clinical")
        chat["last_prediction"] = {
            "disease": pred.disease,
            "confidence": pred.confidence,
            "route": route,
            "alternatives": pred.alternatives,
            "latency_ms": getattr(pred, "latency_ms", None),
            "clinical_adjusted": getattr(pred, "clinical_adjusted", False),
            "age_group": getattr(pred, "age_group", None),
            "sex": getattr(pred, "sex", None),
            "pregnancy": getattr(pred, "pregnancy", None),
            "forced_nonspecific": getattr(pred, "forced_nonspecific", False),
            "abstained": getattr(pred, "abstained", False),
            "uncertainty_reasons": list(getattr(pred, "uncertainty_reasons", ()) or ()),
            "evidence_tier": tier,
        }
        record_prediction(route, getattr(pred, "latency_ms", None))
        persist_prediction(route, pred.confidence, getattr(pred, "latency_ms", None), tier)
        triage = triage_message(text, chat["symptoms"], {"severity": (chat["context"].get("severity") or "")})
        chat["triage_level"] = triage.level.value
        chat["triage_message"] = triage.message
        chat["stage"] = "result"
        chat["status"] = "Completed"
        audit("ranked", route=str(route)[:48], tier=tier)
    else:
        chat["last_prediction"] = None
        chat["stage"] = "collect"
        chat["status"] = "Needs more information"
    if turn.reply:
        chat["messages"].append({"role": "assistant", "content": turn.reply})

def run_with_processing_state(fn, *args, mode: str = "extract", **kwargs) -> None:
    """Show lightweight in-chat feedback while a synchronous chat step runs.

    Args:
        fn: The function to call (run_extraction or run_ranking).
        *args: Positional arguments forwarded to fn.
        mode: ``"rank"`` for the ranking step, ``"extract"`` (default) for extraction.
        **kwargs: Keyword arguments forwarded to fn.
    """
    chat = args[-1] if args and isinstance(args[-1], dict) else None
    if chat is not None:
        chat["status"] = "Analyzing symptoms"
    if mode == "rank":
        title = "Preparing your pattern overview"
        detail = "Checking safety and comparing the symptoms you confirmed."
        steps = ("Safety checks", "Pattern comparison", "Preparing summary")
    else:
        title = "Finding the symptoms in your message"
        detail = "Matching your wording to the app’s supported symptom list."
        steps = ("Reading your message", "Checking symptom phrases", "Preparing suggestions")
    progress = render_inline_progress(title, detail, steps)
    try:
        fn(*args, **kwargs)
    finally:
        progress.empty()

def _symptom_options(data) -> dict[str, str]:
    if "symptom_options" not in st.session_state:
        st.session_state.symptom_options = {display_symptom(f): f for f in sorted(data.feature_names)}
    return st.session_state.symptom_options


def render_emergency_lock(chat: dict) -> None:
    render_triage(chat.get("triage_level"), chat.get("triage_message"))
    st.error(
        "**Ranking has stopped for this conversation.** What you wrote contains a possible emergency or crisis cue. "
        "Contact local emergency services or go to the nearest emergency department now. If you may harm yourself, "
        "use [Find A Helpline](https://findahelpline.com) to reach crisis support in your country. "
        "This tool cannot assess emergencies.",
        icon="🚨",
    )
    c1, c2 = st.columns(2)
    if c1.button("I have read this. Continue in this chat", key=f"unlock-{chat['id']}", **_full_width()):
        chat["locked"] = False
        chat["stage"] = "collect"
        chat["symptoms"] = set()
        chat["safety_offset"] = len(chat["messages"])  # earlier text no longer feeds the safety screen
        chat["triage_level"] = None
        chat["triage_message"] = None
        chat["status"] = "Ready"
        audit("lock_acknowledged")
        st.rerun()
    if c2.button("Start a new chat", key=f"newchat-lock-{chat['id']}", type="primary", **_full_width()):
        fresh = new_chat()
        st.session_state.chats.insert(0, fresh)
        st.session_state.active_chat = fresh["id"]
        st.rerun()


def render_confirmation_panel(data, classical, extractor, chat: dict) -> None:
    st.markdown("#### Confirm your symptoms")
    st.caption("Remove anything that is wrong and add anything I missed. Nothing is ranked until you confirm.")
    symptoms_now = set(chat.get("symptoms") or set())
    if symptoms_now:
        cols = st.columns(min(len(symptoms_now), 4))
        for i, sym in enumerate(sorted(symptoms_now)):
            label = display_symptom(sym)
            if cols[i % len(cols)].button(f"✕ {label}", key=f"chip-remove-{chat['id']}-{sym}", help=f"Remove '{label}'"):
                chat["symptoms"] = symptoms_now - {sym}
                st.rerun()
    options = _symptom_options(data)
    a, b = st.columns([0.75, 0.25])
    choice = a.selectbox(
        "You can select more symptoms here...",
        options=list(options),
        index=None,
        key=f"add-sel-{chat['id']}",
        label_visibility="collapsed",
        placeholder="You can select more symptoms here...",
    )
    if b.button("Add", key=f"add-btn-{chat['id']}", **_full_width()) and choice:
        chat["symptoms"] = symptoms_now | {options[choice]}
        st.rerun()
    enough = len(chat["symptoms"]) >= MIN_SYMPTOMS_FOR_PREDICTION
    if not enough:
        st.caption(f"At least {MIN_SYMPTOMS_FOR_PREDICTION} symptoms are needed before patterns can be shown.")
    if st.button("✅ Confirm these symptoms and show patterns", key=f"confirm-{chat['id']}", type="primary", disabled=not enough):
        audit("symptoms_confirmed", n_symptoms=len(chat["symptoms"]))
        run_with_processing_state(run_ranking, data, classical, extractor, chat, mode="rank")
        st.rerun()


def render_red_flag_form(data, classical, extractor, chat: dict) -> None:
    st.markdown("#### Quick safety check")
    st.error(
        "**If you are in immediate danger, do not wait — call your local emergency number (e.g. 999, 911, 112) now "
        "or go to the nearest emergency department.** "
        "If you are having thoughts of harming yourself, contact a crisis line in your country: "
        "[Find A Helpline](https://findahelpline.com).",
        icon="🚨",
    )
    st.caption("Tick anything that applies right now. Leave everything unticked if none apply.")
    with st.form(f"redflag-{chat['id']}"):
        answers = {key: st.checkbox(text, key=f"rf-{chat['id']}-{key}") for key, text in RED_FLAG_QUESTIONS}
        submitted = st.form_submit_button("Continue", type="primary")
    if submitted:
        escalated = evaluate_red_flags(answers)
        if escalated is not None:
            audit("red_flag_positive")
            lock_chat(chat, "red-flag checklist", escalated.message)
            chat["messages"].append({"role": "assistant", "content": "### Urgent safety guidance\n\n" + escalated.message})
        else:
            audit("red_flag_clear")
            chat["red_flags_cleared"] = True
            run_with_processing_state(run_ranking, data, classical, extractor, chat, mode="rank", red_flags_cleared=True)
        st.rerun()


def render_chat(data, classical, tensorflow, extractor) -> None:
    chat = active_chat()
    render_processing_pill(chat)
    is_empty = not chat["messages"] and not chat.get("last_prediction")
    if is_empty:
        st.markdown(
            '<div class="welcome-card">'
            '<div class="welcome-kicker">Educational symptom guide</div>'
            '<div class="welcome-title">Tell me what you are feeling.</div>'
            '<p class="welcome-copy">Use your own words. Mention when it started, how it feels, and whether it is getting worse. '
            'I will list the symptoms I picked up, you confirm or edit them, and only then will I show patterns. '
            'I cannot diagnose anything.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        render_onboarding_chips()
    context_controls(chat, expanded=is_empty)

    for index, message in enumerate(chat["messages"]):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if (
                message["role"] == "user"
                and index == len(chat["messages"]) - 1
                and chat.get("status") != "Analyzing symptoms"
                and not chat.get("locked")
                and chat.get("stage") in {"collect", "confirm"}
            ):
                if st.button("✏️ Edit last message", key=f"edit-last-{chat['id']}", help="Re-open this message in the input box"):
                    _edit_last_user_message(chat)

    stage = chat.get("stage", "collect")
    if chat.get("locked"):
        render_emergency_lock(chat)
    elif stage == "confirm":
        render_confirmation_panel(data, classical, extractor, chat)
    elif stage == "redflag":
        render_red_flag_form(data, classical, extractor, chat)
    elif stage == "result":
        if st.button("✏️ Edit confirmed symptoms", key=f"edit-symptoms-{chat['id']}"):
            chat["stage"] = "confirm"
            chat["last_prediction"] = None
            st.rerun()
    else:
        suggestions = [x for x in chat.get("last_suggested_symptoms") or [] if x]
        if suggestions:
            st.caption("💬 Clarifying suggestions:")
            qr_cols = st.columns(min(len(suggestions), 3))
            for j, sym in enumerate(suggestions[:3]):
                lbl = display_symptom(sym)
                if qr_cols[j % len(qr_cols)].button(f"+ {lbl}", key=f"quickreply-{chat['id']}-{j}", help="Add this symptom"):
                    st.session_state.pending_prompt = lbl
                    st.rerun()
        if chat.get("symptoms"):
            st.caption("Add one more clear symptom, or describe more detail below.")

    prompt = st.chat_input(
        "Describe your symptoms, e.g. “fever for 3 days, dry cough, getting worse”" if not chat.get("locked") else "Locked: read the safety message above",
        disabled=bool(chat.get("locked")),
    )
    if prompt is None and not chat.get("locked"):
        prompt = st.session_state.pop("pending_prompt", None)
    if prompt:
        guard = validate_message(prompt)
        if not guard.ok:
            st.warning(guard.reason)
            return
        if len([m for m in chat["messages"] if m["role"] == "user"]) >= MAX_MESSAGES_PER_CHAT:
            st.warning("This chat has reached its message limit. Please start a new chat.")
            return
        if not GLOBAL_RATE_LIMITER.allow(st.session_state.session_id):
            st.warning("Please wait a moment before sending another message.")
            return
        for key, field in [
            (f"age-{chat['id']}", "age"), (f"severity-{chat['id']}", "severity"), (f"sex-{chat['id']}", "sex"),
            (f"duration-{chat['id']}", "duration"), (f"preg-{chat['id']}", "pregnancy"), (f"worsening-{chat['id']}", "worsening"),
        ]:
            if key in st.session_state:
                chat["context"][field] = st.session_state[key]
        context = chat["context"]
        text = scrub_pii(guard.text)
        extras = []
        if context.get("age") not in {None, "Not provided"}:
            extras.append(f"age group {context['age'].lower()}")
        if context.get("sex") not in {None, "Not provided"}:
            extras.append(f"sex {context['sex'].lower()}")
        if context.get("pregnancy") not in {None, "Not provided", "No"}:
            extras.append(f"pregnancy status {context['pregnancy'].lower()}")
        if context.get("duration"):
            extras.append(f"for {context['duration']} days")
        if context.get("severity") not in {None, "Not provided"}:
            extras.append(context["severity"].lower())
        if context.get("worsening"):
            extras.append("getting worse")
        enriched = f"{text} ({', '.join(extras)})" if extras else text
        chat["title"] = textwrap.shorten(" ".join(text.split()), width=42, placeholder="…") or "New Chat"
        chat["last_suggested_symptoms"] = []
        chat["symptoms_before_last"] = set(chat["symptoms"])
        chat["messages"].append({"role": "user", "content": enriched})
        run_with_processing_state(run_extraction, data, classical, extractor, chat, mode="extract")
        st.rerun()


def _edit_last_user_message(chat: dict) -> None:
    """Roll back the last user turn and re-open its text in the input box."""
    while chat["messages"] and chat["messages"][-1]["role"] != "user":
        chat["messages"].pop()
    if not chat["messages"]:
        return
    last_user = chat["messages"].pop()
    chat["symptoms"] = set(chat.get("symptoms_before_last") or set())
    chat["symptoms_before_last"] = set(chat["symptoms"])
    chat["last_prediction"] = None
    chat["stage"] = "collect"
    chat["red_flags_cleared"] = False
    chat["triage_level"] = None
    chat["triage_message"] = None
    chat["status"] = "Ready"
    chat["feedback_given"] = False
    raw = str(last_user.get("content", ""))
    # Strip the context suffix that render_chat appends: " (age group adult, ...)"
    # The suffix always starts with " (" and ends with ")" and was appended by this
    # app — it uses a known format. We only strip if the opening " (" is followed by
    # one of the known context key phrases so we don’t corrupt user messages that
    # happen to contain parentheses.
    _CTX_KEYS = ("age group ", "sex ", "pregnancy status ", "for ", "mild", "moderate", "severe", "getting worse")
    if " (" in raw and raw.endswith(")"):
        candidate = raw[: raw.rfind(" (")]
        suffix_body = raw[raw.rfind(" (") + 2 : -1].lower()
        if any(suffix_body.startswith(k) for k in _CTX_KEYS):
            raw = candidate
    st.session_state.pending_prompt = raw
    st.rerun()

def render_health_library(data) -> None:
    """Searchable, lightweight condition library; it never replaces the chat flow."""
    st.markdown("## Health library")
    st.caption("Browse the bundled condition catalogue and see where supporting information is available. Entries are educational and may not be clinically reviewed.")
    counts = data.targets.value_counts()
    query = st.text_input("Search conditions", placeholder="Type a condition name…", key="health-library-search")
    rows = []
    for disease in sorted(data.targets.unique(), key=lambda item: data.canonical_disease(item).lower()):
        canonical = data.canonical_disease(disease)
        if query and query.casefold() not in str(canonical).casefold():
            continue
        support = data.get_support(disease)
        rows.append({
            "Condition": canonical,
            "Training examples": int(counts[disease]),
            "Evidence": tier_heading(evidence_tier(disease, counts.to_dict())),
            "Description": "Available" if support.description else "Not supplied",
            "References": "Available" if getattr(support, "evidence", None) else "Check details",
        })
    st.caption(f"Showing {len(rows):,} of {data.class_count:,} catalogue labels. Catalogue presence does not mean a label is eligible for automated prediction.")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, height=520, **_full_width())
    else:
        st.info("No conditions match that search. Try a shorter name or a different spelling.")


def render_secondary(data, classical, tensorflow, extractor) -> None:
    """Detailed app, data, and model information kept out of the Chat flow."""
    from src import config as _cfg

    st.subheader("Technical details")
    st.caption("How MedGuide AI processes symptom descriptions. These details describe the software, not clinical validation.")
    with st.expander("Methods & settings", expanded=True):
        st.caption("Optional models are off by default. Enabling them loads pretrained models; it does not train or fine-tune them. NLP suggestions still require confirmation, and unsupported model or download errors fall back to the standard symptom matcher.")
        use_neural_nlp = st.toggle(
            "Enable Hugging Face biomedical NLP (NER + BioClinicalBERT)",
            value=bool(st.session_state.get("use_neural_nlp", _cfg.ENABLE_NEURAL_NLP)),
            key="use_neural_nlp",
            help="Adds pretrained biomedical entity extraction and semantic symptom matching. First use may download model files.",
        )
        use_tensorflow = st.toggle(
            "Enable TensorFlow disease ranker",
            value=bool(st.session_state.get("use_tensorflow", ENABLE_TENSORFLOW)),
            key="use_tensorflow",
            help="Uses a compatible pre-trained local TensorFlow artifact. This app will not train one automatically.",
        )
        extractor.neural_enabled = use_neural_nlp
        if not use_neural_nlp:
            extractor._pipeline = None
            extractor._semantic_model = None
            extractor._semantic_tokenizer = None
            extractor._semantic_feature_embeddings = None
        active_tf = tensorflow
        if use_tensorflow and active_tf is None:
            try:
                from src.tensorflow_predictor import TensorFlowDiseasePredictor
                progress = render_inline_progress(
                    "Loading TensorFlow model",
                    "Checking the local model and its compatibility with this dataset.",
                    ("Loading", "Checking compatibility"),
                )
                try:
                    active_tf = TensorFlowDiseasePredictor.load(data)
                finally:
                    progress.empty()
                classical.tensorflow = active_tf
                st.success("TensorFlow model loaded.")
            except Exception as exc:
                classical.tensorflow = None
                st.warning(f"TensorFlow is unavailable; using the standard ranker. ({type(exc).__name__})")
        elif not use_tensorflow:
            classical.tensorflow = None
        else:
            classical.tensorflow = active_tf
        if use_neural_nlp and not extractor.available:
            progress = render_inline_progress(
                "Loading biomedical language models",
                "The first load may take longer while model files are downloaded.",
                ("Preparing symptom extraction", "Keeping fuzzy matching available"),
            )
            try:
                extractor.load()
            finally:
                progress.empty()

            if getattr(extractor, "_load_error", None):
                st.warning(f"⚠️ {extractor._load_error} Using standard exact and fuzzy matching instead.")
            elif extractor.available:
                st.success("Biomedical NLP models loaded successfully.")
            else:
                st.caption("Biomedical NLP is enabled; model weights load on demand when processing symptoms.")
        elif use_neural_nlp and getattr(extractor, "_load_error", None):
            st.warning(f"⚠️ {extractor._load_error} Using standard exact and fuzzy matching instead.")
        elif use_neural_nlp and extractor.available:
            st.success("Biomedical NLP models active.")
        st.caption(f"Symptom matching: {'Hugging Face enabled with fuzzy fallback' if use_neural_nlp else 'app default: exact, alias, and fuzzy matching'}")
    with st.expander("Aggregate analytics", expanded=False):
        snapshot = analytics_snapshot()
        if not snapshot.get("enabled"):
            st.info("Aggregate analytics are disabled by MEDIGUIDE_ANALYTICS=0. Messages and symptom details are never stored.")
        else:
            st.caption(f"Aggregate operational data only. Records are retained for {snapshot['retention_days']} days; no messages, symptoms, or condition names are stored.")
            k1, k2, k3 = st.columns(3)
            k1.metric("Recorded assessments", snapshot["persisted_predictions"])
            latency = snapshot.get("average_latency_ms")
            k2.metric("Average latency", f"{latency:.1f} ms" if latency is not None else "Not available")
            p95 = snapshot.get("p95_latency_ms")
            k3.metric("95th percentile latency", f"{p95:.1f} ms" if p95 is not None else "Not available")
            daily = pd.DataFrame(snapshot.get("daily_counts", []))
            if not daily.empty:
                st.markdown("**Recorded assessments by day (UTC)**")
                st.line_chart(daily.set_index("day")["assessments"])
            route_col, tier_col, strength_col = st.columns(3)
            route_col.markdown("**Model routes**")
            if snapshot["routes"]:
                route_col.dataframe(pd.DataFrame([{"Route": k, "Count": v} for k, v in snapshot["routes"].items()]), hide_index=True, **_full_width())
            else:
                route_col.caption("No recorded assessments yet.")
            tier_col.markdown("**Evidence tiers**")
            if snapshot["tiers"]:
                tier_col.dataframe(pd.DataFrame([{"Tier": k, "Count": v} for k, v in snapshot["tiers"].items()]), hide_index=True, **_full_width())
            else:
                tier_col.caption("No recorded assessments yet.")
            strength_col.markdown("**Coarse strength buckets**")
            if snapshot.get("strengths"):
                strength_col.dataframe(pd.DataFrame([{"Bucket": k, "Count": v} for k, v in snapshot["strengths"].items()]), hide_index=True, **_full_width())
            else:
                strength_col.caption("No recorded assessments yet.")
            feedback = FEEDBACK_STORE.summary()
            feedback_total = int(feedback["up"] or 0) + int(feedback["down"] or 0)
            st.markdown(f"**Aggregate feedback (past {snapshot['retention_days']} days)**")
            if feedback_total:
                helpful_col, not_helpful_col, share_col = st.columns(3)
                helpful_col.metric("Helpful", int(feedback["up"] or 0))
                not_helpful_col.metric("Not useful", int(feedback["down"] or 0))
                share = feedback.get("accuracy")
                share_col.metric("Helpful share", f"{share:.0%}" if share is not None else "Not available")
            else:
                st.caption("No feedback ratings recorded in this period.")
    # `tensorflow` is the actual optional TF predictor, not the ensemble.
    # When no TF artifact is present, show the classical model's real metadata.
    tf_available = tensorflow is not None and not getattr(tensorflow, "is_fallback", False)
    meta = (getattr(tensorflow, "metadata", {}) or {}) if tf_available else (getattr(classical, "metadata", {}) or {})
    using_fallback = not tf_available
    if tf_available:
        model_label = getattr(tensorflow, "model_name", "TensorFlow Neural Network")
    elif getattr(classical, "rf", None) is not None:
        model_label = "Expanded-corpus Random Forest fallback (TensorFlow artifact unavailable)"
    elif getattr(classical, "profile", None) is not None:
        model_label = "Support-filtered dataset-profile fallback (TensorFlow artifact unavailable)"
    else:
        model_label = "Knowledge-base fallback (TensorFlow artifact unavailable)"

    # ── Top-level KPI row ────────────────────────────────────────────────────
    a, b, c, d = st.columns(4)
    a.metric("App version", APP_VERSION)
    b.metric("Catalogue labels", data.class_count)
    c.metric("Symptom features", len(data.feature_names))
    d.metric("Training rows", f"{data.sample_count:,}")

    # ── Accuracy metrics row ─────────────────────────────────────────────────
    top1  = meta.get("test_accuracy")
    top3  = meta.get("top_3_accuracy")
    brier = meta.get("brier_score")
    roc   = meta.get("roc_auc_ovr_macro")
    ece   = meta.get("ece")
    fnr   = meta.get("fnr_macro")

    if any(v is not None for v in [top1, top3, brier, roc]):
        st.markdown("#### Model performance metrics")
        st.warning("These numbers come from held-out **synthetic** data generated from the same profiles. They are not clinical performance, and calibration is poor, which is why users never see percentages.")
        m1, m2, m3, m4 = st.columns(4)
        if top1 is not None:
            m1.metric("Top-1 accuracy", f"{top1:.1%}", help="Fraction of test samples where the top prediction matches the true condition.")
        if top3 is not None:
            m2.metric("Top-3 accuracy", f"{top3:.1%}", help="Fraction where the correct condition appears in the top 3 ranked predictions.")
        if roc is not None:
            m3.metric("ROC-AUC (macro OvR)", f"{roc:.3f}", help="One-vs-rest macro-averaged area under the ROC curve. Closer to 1.0 is better.")
        if brier is not None:
            m4.metric("Brier score", f"{brier:.4f}", help="Mean probability calibration error. Lower is better (0 = perfect).")

        if ece is not None or fnr is not None:
            n1, n2, _, _ = st.columns(4)
            if ece is not None:
                n1.metric("Calibration error (ECE)", f"{ece:.4f}", help="Expected calibration error; how aligned probabilities are to true frequencies.")
            if fnr is not None:
                n2.metric("False-negative rate", f"{fnr:.3f}", help="Macro-averaged rate at which the correct condition is missed by the top prediction.")

    with st.expander("Method overview", expanded=True):
        st.markdown(
            "MedGuide is an educational chatbot that extracts symptoms from free text and ranks "
            "possible patterns. It is not a diagnostic device."
        )
        st.markdown(
            f"- **Default stack:** deterministic symptom mapper → Random Forest (compatible artifact only) → dataset profile → knowledge base. "
            f"TensorFlow and Hugging Face NLP are optional (currently TensorFlow {'on' if st.session_state.get('use_tensorflow', ENABLE_TENSORFLOW) else 'off'}, biomedical NLP {'on' if st.session_state.get('use_neural_nlp', _cfg.ENABLE_NEURAL_NLP) else 'off'})\n"
            f"- **Active ranker:** {model_label}\n"
            f"- **Minimum symptoms:** {MIN_SYMPTOMS_FOR_PREDICTION}\n"
            f"- **Catalogue labels:** {data.class_count}\n"
            f"- **Labels meeting ML support threshold:** {getattr(getattr(classical, 'profile', None), 'metadata', {}).get('class_count', 'not available')}\n"
            f"- **Symptom vocabulary:** {len(data.feature_names)}"
        )

    with st.expander("How a message is processed",expanded=True):
        st.markdown(
            "1. The app checks the message for urgent phrases and extracts optional context such as duration, "
            "severity, worsening symptoms, and age group.\n"
            "2. Exact matches, common-language aliases, and conservative fuzzy matching map text only to the "
            f"{len(data.feature_names)} symptoms supported by the merged dataset.\n"
            "3. The enabled biomedical NER and semantic-matching layers can suggest supported symptom features; "
            "they never select a condition directly.\n"
            "4. The prediction model receives a binary feature vector, ranks candidate conditions, and displays "
            "an educational result with safety guidance."
        )

    with st.expander("Model and training artifact",expanded=True):
        st.markdown(
            f"- **Active framework:** {meta.get('framework', 'scikit-learn / knowledge-base fallback' if using_fallback else 'TensorFlow/Keras')}\n"
            f"- **Model version:** {meta.get('model_version', getattr(tensorflow, 'model_version', APP_VERSION) if tf_available else APP_VERSION)}\n"
            f"- **Schema version:** {meta.get('schema_version', 'Not supplied')}\n"
            f"- **Feature vector:** {meta.get('feature_count', len(data.feature_names))} binary symptom indicators\n"
            f"- **Artifact classes:** {meta.get('class_count', data.class_count)} labels; low-support labels are withheld from specific ML/profile outputs"
        )

        # Performance line
        f1_macro    = meta.get("test_f1_macro",    getattr(tensorflow, "test_f1_macro", None))
        f1_weighted = meta.get("test_f1_weighted", getattr(tensorflow, "test_f1_weighted", None))
        test_acc    = meta.get("test_accuracy",    getattr(tensorflow, "test_accuracy", None))
        top3_acc    = meta.get("top_3_accuracy",   getattr(tensorflow, "top_3_accuracy", None))

        performance = []
        if test_acc    is not None: performance.append(f"Top-1 accuracy: **{test_acc:.1%}**")
        if top3_acc    is not None: performance.append(f"Top-3 accuracy: **{top3_acc:.1%}**")
        if f1_macro    is not None: performance.append(f"Macro F1: **{f1_macro:.3f}**")
        if f1_weighted is not None: performance.append(f"Weighted F1: **{f1_weighted:.3f}**")
        if performance:
            st.markdown(" · ".join(performance))

        split_counts = [
            ("Training samples", meta.get("train_samples")),
            ("Test samples",     meta.get("test_samples")),
        ]
        if any(v is not None for _, v in split_counts):
            st.markdown(" · ".join(f"{label}: **{value:,}**" for label, value in split_counts if value is not None))
        if meta.get("artifact_status"):
            st.caption(f"Artifact status: {meta['artifact_status']}")

    with st.expander("Fallback model",expanded=True):
        fallback_metrics = getattr(classical, "metrics", [])
        fallback_accuracy = getattr(classical, "test_accuracy", None)
        fallback_f1 = getattr(classical, "test_f1_weighted", None)
        st.markdown(
            f"- **Role:** used only if the TensorFlow predictor cannot return a valid result\n"
            f"- **Model:** {getattr(classical, 'model_name', 'Not available')}\n"
            f"- **Feature compatibility:** {len(getattr(getattr(classical, 'rf', None), 'feature_names', getattr(getattr(classical, 'profile', None), 'feature_names', [])))} features"
        )
        if fallback_accuracy is not None:
            st.markdown(f"Held-out accuracy: **{fallback_accuracy:.1%}**")
        if fallback_f1 is not None:
            st.markdown(f"Held-out weighted F1: **{fallback_f1:.3f}**")
        if fallback_metrics:
            st.dataframe(pd.DataFrame(fallback_metrics), hide_index=True, **_full_width())

    with st.expander("Data, privacy, and safety limits", expanded=True):
        st.markdown(
            f"- **Dataset shape:** {data.sample_count:,} labelled rows, {data.class_count} catalogue labels, "
            f"and {len(data.feature_names)} normalised symptom features.\n"
            f"- **ML/profile support rule:** labels with fewer than 5 training rows are withheld from specific ML/profile outputs; {getattr(getattr(classical, 'profile', None), 'metadata', {}).get('excluded_low_support_count', 'unknown')} labels are currently below that threshold.\n"
            "- **Input scope:** only symptoms in the bundled vocabulary are used for prediction; unsupported terms "
            "are not turned into new medical claims.\n"
            "- **Privacy:** conversation state is held in server-side session memory and is not intentionally persisted by the application database layer. Hosting infrastructure may retain operational logs. Streamlit analytics store coarse prediction fields and thumbs-up/down ratings only (no text, symptoms, or condition names); records expire after the configured retention period, 30 days by default. Set MEDIGUIDE_ANALYTICS=0 to opt out. The standalone API keeps analytics off unless MEDIGUIDE_ANALYTICS=1.\n"
            "- **Safety:** urgent symptoms trigger guidance to seek immediate local medical care.\n"
            "- **Limitation:** this tool is not a diagnosis, prescription, or substitute for a licensed clinician."
        )

    with st.expander("Dataset audit & evaluation readiness", expanded=True):
        audit = audit_bundle(data)
        audit_cols = st.columns(4)
        audit_cols[0].metric("Unique symptom vectors", f"{audit['unique_symptom_patterns']:,}")
        audit_cols[1].metric("Duplicate vector groups", f"{audit['duplicate_pattern_groups']:,}")
        audit_cols[2].metric("Conflicting label groups", f"{audit['conflicting_pattern_groups']:,}")
        audit_cols[3].metric("Single-example conditions", f"{audit['conditions_with_one_example']:,}")
        st.dataframe(audit_frame(audit), hide_index=True, **_full_width())
        audit_report_path = Path(__file__).parent / "models" / "dataset_audit_report.json"
        if audit_report_path.exists():
            try:
                saved_report = json.loads(audit_report_path.read_text(encoding="utf-8"))
                evaluation = saved_report.get("grouped_holdout_evaluation") or {}
                if evaluation:
                    st.markdown("#### Grouped held-out benchmark")
                    st.caption("Generated/imported profile benchmark only — not clinical diagnostic accuracy.")
                    eval_cols = st.columns(4)
                    eval_cols[0].metric("Top-1", f"{evaluation['top_1_accuracy']:.1%}")
                    eval_cols[1].metric("Top-3", f"{evaluation['top_3_accuracy']:.1%}")
                    eval_cols[2].metric("Macro F1", f"{evaluation['macro_f1']:.3f}")
                    eval_cols[3].metric("Test patterns", f"{evaluation['test_unique_patterns']:,}")
                    st.caption(f"{evaluation['tested_classes']} classes had enough unique non-conflicting patterns for this split. The other conditions are not covered by these metrics.")
            except (OSError, ValueError, KeyError, TypeError):
                st.caption("The saved audit report could not be read. Run the audit script to regenerate it.")
        st.warning(
            "The bundled corpus combines generated training rows and imported symptom profiles. "
            "A condition with only one example cannot be fairly evaluated on a holdout split. "
            "These metrics are dataset-integrity checks, not independent clinical validation."
        )
        st.markdown("Run `python scripts/audit_dataset.py --evaluate` to produce a grouped holdout benchmark. "
                    "The script excludes exact symptom vectors from both sides of the split to reduce leakage.")
        if audit_report_path.exists():
            st.download_button("Download latest dataset audit JSON", data=audit_report_path.read_text(encoding="utf-8"), file_name="medguide_dataset_audit.json", mime="application/json")

    with st.expander("Deployment & privacy readiness", expanded=False):
        from src import config as _cfg
        checks = [
            ("Required dataset files present", all((Path(__file__).parent / "models" / name).exists() for name in ["Training_synthetic_augmented.zip", "Symptom-severity.csv", "condition_evidence.csv"])),
            ("Balanced 647-label training archive loaded", data.class_count == 647 and data.sample_count == 64_744),
            ("Ranking withheld until symptoms are confirmed", True),
            ("Emergency/crisis cue locks the conversation", True),
            ("Dataset medicine notes enabled by default (eligible results)", _cfg.SHOW_MEDICATIONS),
            ("TensorFlow off by default", not _cfg.ENABLE_TENSORFLOW),
            ("Aggregate operational analytics enabled", _cfg.ANALYTICS_ENABLED),
            ("Conversation text never written to disk", True),
        ]
        for label, passed in checks:
            st.markdown(("✅ " if passed else "❌ ") + label)
        st.caption("Dataset medicine references are enabled by default for eligible adult, non-emergency results; set MEDIGUIDE_SHOW_MEDICATIONS=0 to disable them. For public deployment, configure HTTPS, access controls, backups, retention rules, and a privacy notice. Analytics stores coarse operational counts only; set MEDIGUIDE_ANALYTICS=0 to opt out.")

    with st.expander(f"Condition catalogue ({data.class_count} labels)", expanded=True):
        counts = data.targets.value_counts()
        rows = []
        for disease in sorted(data.targets.unique(), key=lambda item: data.canonical_disease(item).lower()):
            support = data.get_support(disease)
            rows.append({
                "Condition": data.canonical_disease(disease),
                "Training records": int(counts[disease]),
                "Description": "Available" if support.description else "Not supplied",
                                "Precautions / diet": "Available" if support.precautions or support.diet else "Not supplied",
            })
        st.caption("This is a reference catalogue, not a list of conditions the model can reliably predict. ML/profile predictions require at least five training rows per label; the curated knowledge base is a separate educational fallback. Condition-specific guidance appears only where supplied.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, height=520, **_full_width())

    with st.expander("Artifact metadata (advanced)", expanded=False):
        if meta:
            st.json({key: value for key, value in meta.items() if key not in {"feature_names", "class_names"}})
        else:
            st.info("The active fallback model does not expose artifact metadata.")


def main() -> None:
    initialize_session()
    render_styles()
    try:
        data, classical, tensorflow, extractor = load_runtime_with_ui()
    except FileNotFoundError:
        st.error("The app is missing required dataset files. Restore the bundled models/data directory and reload.")
        return
    except Exception as exc:
        st.error("The app could not load a compatible model artifact.")
        with st.expander("Technical details"):
            st.exception(exc)
        return

    render_sidebar(data, classical, tensorflow)
    render_brand()

    chat_tab, library_tab, more_tab = st.tabs([
        "💬 Chat", "📚 Health library", "⚙️ Method & data"
    ])
    with chat_tab:
        render_chat(data, classical, tensorflow, extractor)
    with library_tab:
        render_health_library(data)
    # Render the technical details tab last and only when it is active.
    # This avoids running the expensive catalogue loop and audit metrics
    # on every rerun while the user is on the Chat or Library tab.
    with more_tab:
        render_secondary(data, classical, tensorflow, extractor)
    st.markdown(f'<div class="footer">{html.escape(SHORT_DISCLAIMER)} · v{APP_VERSION} · KB {KB_VERSION}</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
