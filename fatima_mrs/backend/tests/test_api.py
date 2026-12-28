"""
Comprehensive test suite for backend API and ML models.
"""
import pytest
import sys
import os
from pathlib import Path

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.main import app
from app.core.database import Base, get_db
from app.services.nlp_pipeline import NLPPipeline
from app.services.model_service import ModelInference
from app.schemas.schemas import SymptomInput

# Setup test database
SQLALCHEMY_TEST_DATABASE_URL = "sqlite:///./test.db"
engine = create_engine(
    SQLALCHEMY_TEST_DATABASE_URL, connect_args={"check_same_thread": False}
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base.metadata.create_all(bind=engine)

def override_get_db():
    try:
        db = TestingSessionLocal()
        yield db
    finally:
        db.close()

app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)

# ===================== NLP Pipeline Tests =====================

class TestNLPPipeline:
    """Test NLP pipeline functionality."""

    @pytest.fixture
    def nlp(self):
        return NLPPipeline()

    def test_preprocess_symptoms_basic(self, nlp):
        """Test basic symptom preprocessing."""
        result = nlp.preprocess_symptoms("I have fever and cough")
        assert "fever" in result
        assert "cough" in result

    def test_preprocess_symptoms_lowercase(self, nlp):
        """Test that preprocessing converts to lowercase."""
        result = nlp.preprocess_symptoms("FEVER AND COUGH")
        assert all(word.islower() for word in result)

    def test_preprocess_symptoms_removes_special_chars(self, nlp):
        """Test that special characters are removed."""
        result = nlp.preprocess_symptoms("fever@#$, cough!!!")
        assert "@" not in ' '.join(result)
        assert "!" not in ' '.join(result)

    def test_extract_symptoms(self, nlp):
        """Test symptom extraction from text."""
        known_symptoms = ["fever", "cough", "headache"]
        text = "I have high fever and a bad cough"
        result = nlp.extract_symptoms(text, known_symptoms)
        assert "fever" in result
        assert "cough" in result

    def test_normalize_symptoms(self, nlp):
        """Test symptom normalization."""
        symptoms = ["fever", "head pain", "high temperature"]
        result = nlp.normalize_symptoms(symptoms)
        assert "fever" in result
        assert "headache" in result

    def test_extract_empty_symptoms(self, nlp):
        """Test handling of text with no known symptoms."""
        known_symptoms = ["fever", "cough"]
        text = "xyz abc def"
        result = nlp.extract_symptoms(text, known_symptoms)
        assert len(result) == 0


# ===================== Model Service Tests =====================

class TestModelService:
    """Test model inference service."""

    @pytest.fixture
    def model_inference(self):
        return ModelInference()

    def test_predict_disease_with_fever(self, model_inference):
        """Test disease prediction with fever symptom."""
        disease, confidence = model_inference.predict_disease(["fever"])
        assert isinstance(disease, str)
        assert isinstance(confidence, float)
        assert 0 <= confidence <= 1

    def test_predict_disease_with_cough(self, model_inference):
        """Test disease prediction with cough symptom."""
        disease, confidence = model_inference.predict_disease(["cough"])
        assert isinstance(disease, str)
        assert confidence > 0

    def test_predict_disease_multiple_symptoms(self, model_inference):
        """Test disease prediction with multiple symptoms."""
        disease, confidence = model_inference.predict_disease(["fever", "headache", "body pain"])
        assert isinstance(disease, str)
        assert confidence > 0.5

    def test_predict_disease_empty_list(self, model_inference):
        """Test prediction with empty symptom list."""
        disease, confidence = model_inference.predict_disease([])
        # Should return a default disease
        assert isinstance(disease, str)
        assert len(disease) > 0


# ===================== API Endpoint Tests =====================

class TestPredictEndpoint:
    """Test /predict endpoint."""

    def test_predict_success(self):
        """Test successful prediction."""
        response = client.post(
            "/api/v1/predict",
            json={"symptoms": ["fever", "headache"], "age": 35}
        )
        assert response.status_code == 200
        data = response.json()
        assert "predicted_disease" in data
        assert "confidence_score" in data
        assert "medicines" in data
        assert "disclaimer" in data

    def test_predict_with_single_symptom(self):
        """Test prediction with single symptom."""
        response = client.post(
            "/api/v1/predict",
            json={"symptoms": ["cough"]}
        )
        assert response.status_code == 200
        assert response.json()["predicted_disease"]

    def test_predict_empty_symptoms(self):
        """Test prediction with empty symptoms list."""
        response = client.post(
            "/api/v1/predict",
            json={"symptoms": []}
        )
        # Should fail validation at schema level
        assert response.status_code in [400, 422]

    def test_predict_confidence_score_format(self):
        """Test that confidence score is properly formatted."""
        response = client.post(
            "/api/v1/predict",
            json={"symptoms": ["fever"]}
        )
        if response.status_code == 200:
            confidence = response.json()["confidence_score"]
            assert 0 <= confidence <= 1
            assert isinstance(confidence, (int, float))

    def test_predict_includes_disclaimer(self):
        """Test that prediction includes medical disclaimer."""
        response = client.post(
            "/api/v1/predict",
            json={"symptoms": ["fever"]}
        )
        if response.status_code == 200:
            disclaimer = response.json()["disclaimer"]
            assert "educational" in disclaimer.lower() or "doctor" in disclaimer.lower()


class TestChatEndpoint:
    """Test /chat endpoint."""

    def test_chat_success(self):
        """Test successful chat interaction."""
        response = client.post(
            "/api/v1/chat",
            json={"message": "I have fever and headache"}
        )
        assert response.status_code == 200
        data = response.json()
        assert "conversational_response" in data

    def test_chat_with_valid_symptoms(self):
        """Test chat with identifiable symptoms."""
        response = client.post(
            "/api/v1/chat",
            json={"message": "My head hurts and I have fever"}
        )
        assert response.status_code == 200
        response_data = response.json()
        assert response_data["conversational_response"]

    def test_chat_with_no_symptoms(self):
        """Test chat without identifying symptoms."""
        response = client.post(
            "/api/v1/chat",
            json={"message": "Hello, how are you?"}
        )
        assert response.status_code == 200
        response_data = response.json()
        assert "couldn't identify" in response_data["conversational_response"].lower()

    def test_chat_empty_message(self):
        """Test chat with empty message."""
        response = client.post(
            "/api/v1/chat",
            json={"message": ""}
        )
        assert response.status_code == 400

    def test_chat_response_format(self):
        """Test chat response format."""
        response = client.post(
            "/api/v1/chat",
            json={"message": "I have fever"}
        )
        if response.status_code == 200:
            data = response.json()
            assert isinstance(data.get("conversational_response"), str)


class TestHealthEndpoint:
    """Test health check endpoint."""

    def test_health_check(self):
        """Test health check endpoint."""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

    def test_root_endpoint(self):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data


# ===================== Integration Tests =====================

class TestIntegration:
    """Integration tests for full prediction pipeline."""

    def test_end_to_end_prediction_flow(self):
        """Test complete prediction flow from input to output."""
        # 1. Send prediction request
        response = client.post(
            "/api/v1/predict",
            json={"symptoms": ["fever", "body pain"], "age": 30}
        )

        assert response.status_code == 200
        data = response.json()

        # 2. Verify response structure
        assert data["predicted_disease"]
        assert data["confidence_score"] >= 0
        assert isinstance(data["medicines"], list)
        assert "disclaimer" in data

        # 3. Verify medicine structure
        if data["medicines"]:
            medicine = data["medicines"][0]
            assert "medicine_name" in medicine
            assert "dosage_guidelines" in medicine

    def test_multiple_predictions_consistency(self):
        """Test that predictions are consistent for same input."""
        symptoms = {"symptoms": ["fever", "cough"]}

        response1 = client.post("/api/v1/predict", json=symptoms)
        response2 = client.post("/api/v1/predict", json=symptoms)

        assert response1.status_code == 200
        assert response2.status_code == 200

        data1 = response1.json()
        data2 = response2.json()

        # Same input should give same disease (or similar confidence)
        assert data1["predicted_disease"] == data2["predicted_disease"]

    def test_error_handling_with_invalid_data(self):
        """Test error handling with invalid input."""
        response = client.post(
            "/api/v1/predict",
            json={"symptoms": None}
        )
        assert response.status_code in [400, 422]


if __name__ == "__main__":
    # Run tests with coverage
    pytest.main([__file__, "-v", "--tb=short", "--cov=backend/app"])
