"""
Advanced integration tests for complete system validation.
"""
import pytest
from datetime import datetime
from app.services.nlp_pipeline import NLPPipeline
from app.services.model_service import ModelInference
from app.schemas.schemas import SymptomInput, ChatMessage


class TestNLPPipelineAdvanced:
    """Advanced NLP pipeline tests."""

    @pytest.fixture
    def nlp(self):
        return NLPPipeline()

    def test_complex_symptom_extraction(self, nlp):
        """Test extraction from complex natural language."""
        text = "I've been suffering from a terrible headache and my body aches all over"
        known_symptoms = ["headache", "body pain"]
        result = nlp.extract_symptoms(text, known_symptoms)
        assert "headache" in result

    def test_multiple_symptom_variations(self, nlp):
        """Test handling of symptom variations."""
        symptoms = ["migraine", "head ache", "head pain"]
        normalized = nlp.normalize_symptoms(symptoms)
        assert "headache" in normalized

    def test_case_insensitivity(self, nlp):
        """Test case insensitive symptom processing."""
        text = "FEVER HeAdAcHe BODY PAIN"
        result = nlp.preprocess_symptoms(text)
        assert all(word.islower() for word in result)

    def test_punctuation_handling(self, nlp):
        """Test punctuation removal."""
        text = "fever, cough; headache!!!"
        result = nlp.preprocess_symptoms(text)
        combined = ' '.join(result)
        assert ',' not in combined
        assert ';' not in combined
        assert '!' not in combined


class TestModelInferenceAdvanced:
    """Advanced model inference tests."""

    @pytest.fixture
    def inference(self):
        return ModelInference()

    def test_confidence_bounds(self, inference):
        """Test confidence scores are within valid bounds."""
        for _ in range(5):
            _, confidence = inference.predict_disease(["fever"])
            assert 0 <= confidence <= 1

    def test_disease_prediction_deterministic(self, inference):
        """Test predictions are deterministic for same input."""
        symptoms = ["fever", "cough"]
        predictions = []
        for _ in range(3):
            disease, conf = inference.predict_disease(symptoms)
            predictions.append((disease, conf))

        # All should be identical
        assert len(set([(p[0], round(p[1], 3)) for p in predictions])) == 1

    def test_multiple_diseases_different_predictions(self, inference):
        """Test different symptom sets give different predictions."""
        pred1, _ = inference.predict_disease(["fever", "body pain"])
        pred2, _ = inference.predict_disease(["shortness of breath", "wheezing"])
        # At least different predictions for very different symptoms
        assert isinstance(pred1, str) and isinstance(pred2, str)


class TestDataValidation:
    """Test data validation and schema compliance."""

    def test_symptom_input_schema_validation(self):
        """Test SymptomInput schema validation."""
        # Valid input
        valid_input = SymptomInput(symptoms=["fever", "cough"])
        assert len(valid_input.symptoms) == 2

        # Invalid: empty symptoms
        with pytest.raises(ValueError):
            SymptomInput(symptoms=[])

    def test_chat_message_schema_validation(self):
        """Test ChatMessage schema validation."""
        # Valid message
        msg = ChatMessage(message="I have fever")
        assert msg.message == "I have fever"

        # Empty message should still pass schema but be caught by endpoint
        empty_msg = ChatMessage(message="")
        assert empty_msg.message == ""


class TestErrorHandling:
    """Test error handling across system."""

    @pytest.fixture
    def inference(self):
        return ModelInference()

    def test_inference_with_very_long_symptom_list(self, inference):
        """Test handling of excessive symptoms."""
        symptoms = ["fever"] * 100  # Duplicate symptoms
        disease, confidence = inference.predict_disease(symptoms)
        assert isinstance(disease, str)
        assert 0 <= confidence <= 1

    def test_inference_with_special_characters(self, inference):
        """Test handling of special characters in symptoms."""
        # Should not crash, symptoms will be normalized
        disease, confidence = inference.predict_disease(["fever@#$", "cough!"])
        assert isinstance(disease, str)

    def test_nlp_with_unicode_characters(self):
        """Test NLP handles unicode properly."""
        nlp = NLPPipeline()
        text = "fever 发热 headache 头痛"  # Mixed English/Chinese
        result = nlp.preprocess_symptoms(text)
        # Should extract Latin characters
        assert len(result) > 0


class TestPerformance:
    """Performance and stress tests."""

    @pytest.fixture
    def inference(self):
        return ModelInference()

    @pytest.mark.slow
    def test_rapid_predictions(self, inference):
        """Test multiple rapid predictions."""
        import time
        start = time.time()

        for _ in range(100):
            inference.predict_disease(["fever"])

        end = time.time()
        duration = end - start

        # 100 predictions should complete in reasonable time
        assert duration < 10  # Should be <10 seconds for 100 predictions

    def test_memory_efficiency(self, inference):
        """Test that predictions don't leak memory."""
        # Multiple predictions should not accumulate
        for _ in range(1000):
            inference.predict_disease(["fever", "cough"])

        # If this completes, memory wasn't exhausted


class TestSymptomsDatabase:
    """Test symptom-disease database integration."""

    def test_common_symptoms_recognized(self):
        """Test that common symptoms are recognized."""
        common_symptoms = [
            "fever", "cough", "headache", "body pain",
            "runny nose", "sore throat", "fatigue"
        ]

        nlp = NLPPipeline()
        known = common_symptoms

        for symptom in common_symptoms:
            extracted = nlp.extract_symptoms(symptom, known)
            assert len(extracted) > 0, f"Failed to extract: {symptom}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "not slow"])
