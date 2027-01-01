import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402

H = {"X-API-Key": "test-key"}


@pytest.fixture(scope="module")
def client():
    api.API_KEY = "test-key"
    return TestClient(api.app)


def test_health_route_is_actually_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and "kb_version" in body


def test_ready_reports_checks_and_request_id(client):
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["checks"]["data_loaded"] and r.headers["x-request-id"]
    assert r.headers["x-educational-use-only"] == "true"


def test_auth_required(client):
    assert client.post("/v1/assess", json={"symptoms": ["fever"]}).status_code == 401


def test_noise_rejected(client):
    assert client.post("/v1/assess", json={"symptoms": ["!!!!!!"]}, headers=H).status_code == 422


def test_oversized_body_rejected(client):
    assert client.post("/v1/assess", content=b"x" * 9000, headers={**H, "content-length": "9000"}).status_code == 413


def test_emergency_withholds_prediction(client):
    body = client.post("/v1/assess", json={"symptoms": ["chest pain"]}, headers=H).json()
    assert body["status"] == "emergency_guidance" and body["prediction_withheld"] is True


def test_unconfirmed_symptoms_are_not_ranked(client):
    body = client.post("/v1/assess", json={"symptoms": ["fever, cough, sore throat"]}, headers=H).json()
    assert body["status"] == "needs_confirmation" and "condition" not in body


def test_completed_response_has_no_numeric_scores(client):
    body = client.post("/v1/assess", json={"symptoms": ["fever, cough, sore throat"], "confirmed_symptoms": True}, headers=H).json()
    assert body["status"] == "completed" and body["educational_only"] is True
    assert "relative_pattern_score" not in body and "alternatives" not in body
    assert all(isinstance(v, (str, type(None))) for p in body["patterns"] for k, v in p.items() if k in {"overlap", "evidence_tier"})


def test_red_flag_round_trip(client):
    first = client.post("/v1/assess", json={"symptoms": ["high fever, vomiting"], "confirmed_symptoms": True}, headers=H).json()
    assert first["status"] == "needs_red_flag_check"
    partial = client.post("/v1/assess", json={"symptoms": ["high fever, vomiting"], "confirmed_symptoms": True,
                                              "red_flag_answers": {"chest": True}}, headers=H)
    assert partial.status_code == 422
    assert "missing_question_ids" in partial.json()["detail"]

    complete_answers = {key: False for key, _ in api.RED_FLAG_QUESTIONS}
    complete_answers["chest"] = True
    flagged = client.post("/v1/assess", json={"symptoms": ["high fever, vomiting"], "confirmed_symptoms": True,
                                              "red_flag_answers": complete_answers}, headers=H).json()
    assert flagged["status"] == "emergency_guidance"


def test_partial_negative_red_flag_checklist_cannot_bypass_safety(client):
    response = client.post("/v1/assess", json={
        "symptoms": ["high fever, vomiting"], "confirmed_symptoms": True,
        "red_flag_answers": {"breathing": False},
    }, headers=H)
    assert response.status_code == 422

def test_unknown_red_flag_question_is_rejected(client):
    answers = {key: False for key, _ in api.RED_FLAG_QUESTIONS}
    answers["made_up_question"] = False
    response = client.post("/v1/assess", json={
        "symptoms": ["high fever, vomiting"], "confirmed_symptoms": True,
        "red_flag_answers": answers,
    }, headers=H)
    assert response.status_code == 422
    assert "unknown_question_ids" in response.json()["detail"]


def test_api_key_rotation_accepts_current_and_next_keys(client, monkeypatch):
    monkeypatch.setattr(api, "API_KEY", "legacy-key")
    monkeypatch.setenv("MEDIGUIDE_API_KEYS", "next-key, another-next-key")
    assert client.post("/v1/assess", json={"symptoms": ["fever"]}, headers={"X-API-Key": "next-key"}).status_code == 200
    assert client.post("/v1/assess", json={"symptoms": ["fever"]}, headers={"X-API-Key": "legacy-key"}).status_code == 200


@pytest.mark.anyio
async def test_request_body_limit_rejects_chunked_body_without_content_length():
    sent = []
    async def downstream(scope, receive, send):
        raise AssertionError("Oversized body must be rejected before reaching the app")

    middleware = api.RequestBodyLimitMiddleware(downstream, max_body_bytes=8)
    chunks = [
        {"type": "http.request", "body": b"12345", "more_body": True},
        {"type": "http.request", "body": b"67890", "more_body": False},
    ]
    async def receive():
        return chunks.pop(0)
    async def send(message):
        sent.append(message)

    await middleware({"type": "http", "method": "POST", "path": "/v1/assess", "headers": []}, receive, send)
    assert sent[0]["status"] == 413
