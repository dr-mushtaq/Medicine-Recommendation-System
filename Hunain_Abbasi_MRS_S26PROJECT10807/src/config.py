"""Central configuration and permanent safety copy for the application."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
# The supplied training/support data is kept beside the persisted model files.
DATA_DIR = MODELS_DIR
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = MODELS_DIR / "model_comparison.csv"
METADATA_PATH = MODELS_DIR / "training_metadata.json"
TF_MODEL_PATH = MODELS_DIR / "medguide_tensorflow.keras"
TF_METADATA_PATH = MODELS_DIR / "tensorflow_metadata.json"

# Biomedical NER is used only for symptom extraction. Disease ranking is
# TensorFlow-first when a compatible artifact exists, then compatible Random Forest,
# dataset-profile, and knowledge-base fallbacks.
MEDICAL_NER_MODEL = "d4data/biomedical-ner-all"
# BioClinicalBERT is used only as an optional semantic symptom-matching layer.
# It does not replace the persisted disease classifier or the existing NER path.
MEDICAL_SEMANTIC_MODEL = "emilyalsentzer/Bio_ClinicalBERT"
# Semantic similarity is only a last-resort single-symptom fallback.  A high
# threshold prevents a short symptom description from expanding into many
# loosely related features.
MEDICAL_SEMANTIC_THRESHOLD = 0.92
# When the deterministic extractor finds no symptoms, BioClinicalBERT can
# surface up to this many features above the semantic threshold.  Capped at
# 3 so a single free-text message cannot explode into many loosely related
# symptoms.
MEDICAL_SEMANTIC_TOP_K = 3
MIN_SYMPTOMS_FOR_PREDICTION = 2  # kept at 2; clinical layer handles nonspecific bags
CONFIDENCE_THRESHOLD = 0.38  # legacy display threshold; scores are not calibrated probabilities
RANDOM_STATE = 42
APP_VERSION = "1.3.0"
KB_VERSION = "2026.11-r1"  # bump whenever knowledge_base.py / condition_evidence.csv change
RELEASE_LABEL = f"MediGuide {APP_VERSION} · KB {KB_VERSION}"
ANALYTICS_DB_PATH = PROJECT_ROOT / "data" / "medguide_analytics.sqlite3"
MODEL_SCHEMA_VERSION = 3
MIN_TRAINING_EXAMPLES_PER_CLASS = 5  # model-support floor; synthetic rows are not clinical validation

# Display caps (UI rendering limits — not ML parameters)
SIDEBAR_MAX_RECENT_CHATS = 6         # max chat entries shown in sidebar
MAX_ALTERNATIVES_SHOWN = 5           # ranked alternatives shown in results table
MAX_PRECAUTIONS_SHOWN = 8            # precaution bullets shown per condition
MAX_MEDICATIONS_SHOWN = 6            # maximum dataset medicine references per result
MAX_DIET_SHOWN = 6                   # diet/lifestyle bullets shown
MAX_EXPLAIN_FEATURES_SHOWN = 6       # symptom contributions shown in explainability
MAX_UNREPORTED_SHOWN = 4             # "typical but unreported" features shown


def _env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean deployment flag (1/true/yes/on)."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# --- Deployment flags --------------------------------------------------------
# Biomedical NLP (torch + transformers) and the local TensorFlow disease ranker
# are enabled by default. Set MEDIGUIDE_ENABLE_NEURAL_NLP=0 or
# MEDIGUIDE_ENABLE_TENSORFLOW=0 to disable either one.
ENABLE_TENSORFLOW = _env_flag("MEDIGUIDE_ENABLE_TENSORFLOW", True)
ENABLE_NEURAL_NLP = _env_flag("MEDIGUIDE_ENABLE_NEURAL_NLP", True)
# Show dataset medicine references for adequately supported, non-emergency results.
# They do not assess suitability, dose, contraindications, pregnancy, allergies,
# or interactions and are not treatment advice. Enabled by default; operators can
# disable them with MEDIGUIDE_SHOW_MEDICATIONS=0.
SHOW_MEDICATIONS = _env_flag("MEDIGUIDE_SHOW_MEDICATIONS", True)
# Disabled by default for direct config/API use; the Streamlit entry point opts
# in unless the deployment explicitly sets MEDIGUIDE_ANALYTICS=0.
ANALYTICS_ENABLED = _env_flag("MEDIGUIDE_ANALYTICS", False)
ANALYTICS_RETENTION_DAYS = max(1, int(os.getenv("MEDIGUIDE_ANALYTICS_RETENTION_DAYS", "30")))

# --- Input limits / abuse protection ----------------------------------------
MAX_MESSAGE_CHARS = 600
MAX_MESSAGES_PER_CHAT = 40
MAX_CHATS_PER_SESSION = 12

FULL_MEDICAL_DISCLAIMER = (
    "**Educational use only.** MediGuide is a machine-learning demonstration that lists conditions "
    "whose typical symptom patterns overlap with what you describe. It is not a doctor, not a medical "
    "device, and not cleared or approved for any clinical use in any jurisdiction. Its lists come only "
    "from bundled educational datasets and may be incomplete or wrong for you. Do not start, stop, or "
    "change any medicine because of this tool. If you have severe or rapidly worsening symptoms, chest "
    "pain, trouble breathing, fainting, confusion, one-sided weakness, thoughts of harming yourself, or "
    "any emergency, contact local emergency services or seek urgent care immediately."
)

SHORT_DISCLAIMER = (
    "MediGuide is an experimental educational symptom-pattern tool, not a medical device. "
    "Its safety prompts are keyword rules, not a validated triage system. Seek urgent local care "
    "for severe, sudden, or rapidly worsening symptoms."
)

PRIVACY_NOTICE = (
    "MediGuide processes messages on the application server and keeps conversation state in server-side "
    "session memory. The application does not intentionally persist conversation text in its database; "
    "session state is discarded when the session ends or resets. Hosting infrastructure may maintain its "
    "own operational logs and retention. Aggregate prediction counters and thumbs ratings (never symptoms "
    "or message text) are enabled by default in Streamlit and retained for 30 days by default; set "
    "MEDIGUIDE_ANALYTICS=0 to opt out. The standalone API keeps them off unless MEDIGUIDE_ANALYTICS=1. "
    "Downloads are generated on demand. Identifier removal is "
    "best-effort, not guaranteed; "
    "avoid entering names, phone numbers, addresses, dates of birth, or record numbers."
)

LIMITATIONS_SUMMARY = (
    "Cannot do: diagnose, rule conditions in or out, assess emergencies reliably, advise on medicines, "
    "or replace an examination. Can do: help you organise symptoms and prepare questions for a clinician."
)

MEDICATION_DATASET_WARNING = (
    "No medication list is available for this result. Please speak to a clinician or pharmacist about "
    "treatment options."
)

MEDICATION_DISPLAY_WARNING = (
    "These are medication names found in an educational dataset, not treatment advice. The dataset does "
    "not assess dosage, allergies, interactions, pregnancy, age, or suitability. Ask a licensed clinician "
    "or pharmacist before taking any medicine."
)

LOW_EVIDENCE_LABEL = "Knowledge-base pattern match — limited evidence"
