"""End-to-end conversation policy: confirmation, lock, red flags, tiers, no medicines, no probabilities."""
import re

import pytest

from src.conversation import ConversationEngine
from src.data_pipeline import load_data_bundle
from src.ensemble import EnsemblePredictor
from src.kb_predictor import KnowledgeBasePredictor
from src.nlp import HuggingFaceSymptomExtractor, SymptomMapper
from src.profile_predictor import DatasetProfilePredictor


@pytest.fixture(scope="module")
def engine():
    data = load_data_bundle()
    support = data.targets.value_counts().to_dict()
    predictor = EnsemblePredictor(kb=KnowledgeBasePredictor(), profile=DatasetProfilePredictor(data), class_support=support)
    return ConversationEngine(data, predictor, HuggingFaceSymptomExtractor(SymptomMapper(data.feature_names)))


def test_never_ranks_without_confirmation(engine):
    turn = engine.respond("fever, cough and sore throat")
    assert turn.awaiting_confirmation and turn.prediction is None and not turn.recommendation_shown


def test_emergency_locks_and_withholds_ranking(engine):
    turn = engine.respond("chest pain and cough", confirmed=True)
    assert turn.emergency and turn.prediction is None


def test_crisis_flagged(engine):
    turn = engine.respond("I want to kill myself, I have a headache")
    assert turn.emergency and turn.crisis and "findahelpline" in turn.reply


def test_red_flag_checklist_required_before_ranking(engine):
    turn = engine.respond("high fever and vomiting", confirmed=True)
    assert turn.needs_red_flag_check and turn.prediction is None
    cleared = engine.respond("high fever and vomiting", confirmed=True, red_flags_cleared=True)
    assert cleared.prediction is not None


def test_removed_symptom_is_not_reextracted(engine):
    turn = engine.respond("fever and cough", {"cough", "runny nose"}, confirmed=True, extract=False)
    assert set(turn.accumulated_symptoms) == {"cough", "runny nose"}


def test_replies_never_show_probabilities_or_medicines(engine):
    for text in ("fever, cough and sore throat", "headache and nausea", "itching and skin rash", "fatigue and dizziness"):
        reply = engine.respond(text, confirmed=True, red_flags_cleared=True).reply
        assert not re.search(r"\d\s?%", reply), reply
        assert not re.search(r"relative score|probabilit", reply, re.I), reply
        assert "**Medicines:**" not in reply and "paracetamol" not in reply.lower()
        assert "you have " not in reply.lower()


def test_low_evidence_label_for_singleton_condition(engine):
    from src.evidence import TIER_LOW_EVIDENCE, evidence_tier
    singleton = next(n for n, c in engine.class_support.items() if c == 1)
    assert evidence_tier(singleton, engine.class_support) == TIER_LOW_EVIDENCE


def test_nonspecific_result_has_follow_up_questions(engine):
    turn = engine.respond("fatigue and malaise", confirmed=True, red_flags_cleared=True)
    if turn.prediction is not None and (turn.prediction.forced_nonspecific or turn.follow_up_questions):
        assert 1 <= len(turn.follow_up_questions) <= 3
