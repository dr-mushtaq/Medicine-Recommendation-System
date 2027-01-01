import pytest

from src.conversation import ConversationEngine
from src.data_pipeline import load_data_bundle
from src.evidence import (
    TIER_LOW_EVIDENCE, TIER_MODEL_SUPPORTED, TIER_NONSPECIFIC, friendly_route, relative_phrase, strength_label,
    tier_explanation, tier_heading,
)
from src.kb_predictor import DiseasePrediction, KnowledgeBasePredictor
from src.nlp import HuggingFaceSymptomExtractor, SymptomMapper


@pytest.fixture(scope="module")
def engine():
    data = load_data_bundle()
    return ConversationEngine(data, KnowledgeBasePredictor(), HuggingFaceSymptomExtractor(SymptomMapper(data.feature_names)))


def test_greeting_and_unrecognised_text(engine):
    assert "Describe current symptoms" in engine.respond("hello").reply
    assert "No supported symptoms" in engine.respond("zzzz qqqq wwww").reply


def test_single_symptom_asks_clarifying_question(engine):
    turn = engine.respond("cough")
    assert turn.prediction is None and not turn.awaiting_confirmation and "cough" in turn.reply.lower()


def test_render_paths_for_each_tier(engine):
    symptoms = {"cough", "fever"}
    support = engine.class_support
    supported = next(n for n, c in support.items() if c >= 5)
    singleton = next(n for n, c in support.items() if c == 1)
    for name, tier in ((supported, TIER_MODEL_SUPPORTED), (singleton, TIER_LOW_EVIDENCE)):
        pred = DiseasePrediction(name, 0.8, ((name, 0.8), (supported, 0.5)))
        text = engine._render_recommendation(pred, symptoms, tier, ["Do you also have **rash**?"])
        assert "See a clinician" in text and "%" not in text
        assert ("Evidence:" in text) == (tier == TIER_LOW_EVIDENCE)
    forced = DiseasePrediction("Nonspecific / common self-limiting symptoms", 0.25, (("Nonspecific / common self-limiting symptoms", 0.25), (supported, 0.1)), forced_nonspecific=True)
    assert "too nonspecific" in engine._render_recommendation(forced, symptoms, TIER_NONSPECIFIC, ["q"])
    low = DiseasePrediction(supported, 0.2, ((supported, 0.2), (singleton, 0.1)), age_group="Adult")
    text = engine._render_low_confidence(low, symptoms, TIER_LOW_EVIDENCE, ["q"])
    assert "weak evidence" in text and "Age group" in text and "relative score" not in text


def test_evidence_helpers():
    assert "Weak" in strength_label(0.1) and "Moderate" in strength_label(0.5) and "Stronger" in strength_label(0.9)
    assert strength_label(None) == "Pattern ranking complete"
    assert relative_phrase(0) != relative_phrase(2)
    for tier in (TIER_MODEL_SUPPORTED, TIER_LOW_EVIDENCE, TIER_NONSPECIFIC):
        assert tier_heading(tier) and tier_explanation(tier)
    for route in ("tensorflow primary", "random-forest fallback", "profile fallback", "knowledge-base fallback", "x", None):
        assert friendly_route(route)
