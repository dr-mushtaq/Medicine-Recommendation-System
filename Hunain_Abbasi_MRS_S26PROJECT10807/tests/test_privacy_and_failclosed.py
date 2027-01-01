import json
import logging

import pytest

from src import config, database
from src.enhancements import FeedbackStore
from src.ops import export_doctor_summary, export_reasoning_json, track_event


def test_analytics_off_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ANALYTICS_DB_PATH", tmp_path / "a.sqlite3")
    monkeypatch.setattr(database, "ANALYTICS_DB_PATH", tmp_path / "a.sqlite3")
    database.record_prediction("route", 0.9, 1.0, "model_supported")
    assert not (tmp_path / "a.sqlite3").exists()
    assert database.analytics_snapshot() == {"enabled": False}


def test_analytics_store_only_coarse_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ANALYTICS_ENABLED", True)
    monkeypatch.setattr(database, "ANALYTICS_DB_PATH", tmp_path / "a.sqlite3")
    database.record_prediction("random-forest", 0.83, 2.0, "model_supported")
    import sqlite3
    cols = [r[1] for r in sqlite3.connect(tmp_path / "a.sqlite3").execute("PRAGMA table_info(predictions_v2)")]
    assert set(cols) == {"id", "hour", "route", "strength", "tier", "latency_ms"}


def test_feedback_store_keeps_no_case_data(tmp_path):
    store = FeedbackStore(tmp_path / "f.jsonl", enabled=True)
    store.add("up", "Influenza", "my name is Bob and I have a cough")
    line = json.loads((tmp_path / "f.jsonl").read_text().splitlines()[0])
    assert set(line) == {"day", "rating"}


def test_disabled_feedback_writes_nothing(tmp_path):
    FeedbackStore(tmp_path / "f.jsonl", enabled=False).add("down")
    assert not (tmp_path / "f.jsonl").exists()


def test_log_lines_drop_user_content(caplog):
    with caplog.at_level(logging.INFO, logger="medguide"):
        track_event("x", symptoms=["fever"], message="hello", text="t", route="rf", tier="nonspecific")
    fields = caplog.records[-1].fields
    assert "symptoms" not in fields and "message" not in fields and "text" not in fields
    assert fields["route"] == "rf"


CHAT = {
    "id": "1", "context": {"age": "Adult"}, "symptoms": {"fever", "cough"}, "triage_level": "Monitor",
    "last_prediction": {"disease": "Influenza", "confidence": 0.82, "route": "random-forest fallback",
                        "alternatives": (("Influenza", 0.82), ("Common cold", 0.5)), "evidence_tier": "model_supported"},
    "messages": [{"role": "user", "content": "SECRET-TEXT fever"}],
}


def test_visit_summary_has_no_transcript_numbers_or_medicines():
    text = export_doctor_summary(CHAT)
    assert "SECRET-TEXT" not in text and "%" not in text and "0.82" not in text
    assert "KB" in text or "knowledge base" in text
    assert "SECRET-TEXT" in export_doctor_summary(CHAT, include_transcript=True)


def test_reasoning_export_has_no_free_text():
    payload = export_reasoning_json(CHAT, [{"event": "ranked"}])
    assert "SECRET-TEXT" not in payload and json.loads(payload)["versions"]["app_version"]


def test_stale_model_artifact_fails_closed():
    from src.data_pipeline import load_data_bundle
    from src.rf_predictor import RandomForestPredictor
    rf = RandomForestPredictor.load()
    rf.meta = {**rf.meta, "dataset_fingerprint": "stale"}
    with pytest.raises(ValueError):
        rf.validate_compatibility(load_data_bundle())


def test_newer_schema_artifact_is_rejected():
    from src.predictor import DiseasePredictor
    with pytest.raises(ValueError):
        DiseasePredictor({"schema_version": 999, "model": object(), "model_name": "x", "feature_names": []})


def test_runtime_health_fingerprints_the_deployed_random_forest():
    from src.ops import runtime_health
    from src.rf_predictor import RF_MODEL_PATH
    health = runtime_health()
    assert health["classical_artifact"] is RF_MODEL_PATH.exists()
    if RF_MODEL_PATH.exists():
        assert health["classical_sha256"]
