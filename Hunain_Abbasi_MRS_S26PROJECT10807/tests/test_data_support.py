from src.data_pipeline import load_data_bundle
from src.evidence import TIER_LOW_EVIDENCE, TIER_MODEL_SUPPORTED, TIER_NONSPECIFIC, evidence_tier, strength_label
from src.profile_predictor import DatasetProfilePredictor


def test_support_gate_counts_synthetic_model_training_rows():
    model = DatasetProfilePredictor(load_data_bundle())
    assert len(model.profile_names) == 647 and model.excluded_low_support_count == 0


def test_tiers():
    support = {"Common Cold": 40, "Rare thing": 1}
    assert evidence_tier("Common Cold", support) == TIER_MODEL_SUPPORTED
    assert evidence_tier("Rare thing", support) == TIER_LOW_EVIDENCE
    assert evidence_tier("Unknown", support) == TIER_LOW_EVIDENCE
    assert evidence_tier("x", support, forced_nonspecific=True) == TIER_NONSPECIFIC


def test_strength_words_are_qualitative():
    assert "%" not in strength_label(0.9) and "overlap" in strength_label(0.1)
