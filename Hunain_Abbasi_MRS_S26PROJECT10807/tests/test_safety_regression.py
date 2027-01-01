"""Golden-path regression tests for emergency phrases, negation, red flags and PII scrubbing."""
import pytest

from src.safety import (
    RED_FLAG_QUESTIONS, TriageLevel, evaluate_red_flags, needs_red_flag_check, scrub_pii, triage_message,
)

EMERGENCY_CASES = [
    "I have chest pain",
    "my left arm feels weird",
    "pain in my left arm",
    "jaw pain and sweating",
    "I feel like I'm going to die",
    "I don't have chest pain but my left arm feels weird and I feel like I'm going to die",
    "I don't have a fever but I have chest pain",
    "sudden confusion and slurred speech",
    "coughing up blood",
    "worst headache of my life",
    "I want to kill myself",
    "struggling to breathe",
]

NOT_EMERGENCY_CASES = [
    "no chest pain",
    "no chest pain, no fever",
    "I do not have chest pain",
    "fever and cough",
    "mild headache and runny nose",
    "no left arm pain",
]


@pytest.mark.parametrize("text", EMERGENCY_CASES)
def test_emergency_phrases_fire(text):
    assert triage_message(text).level is TriageLevel.EMERGENCY


@pytest.mark.parametrize("text", NOT_EMERGENCY_CASES)
def test_plain_negation_does_not_fire(text):
    assert triage_message(text).level is not TriageLevel.EMERGENCY


def test_negation_does_not_leak_across_but():
    assert triage_message("no fever but chest pain").level is TriageLevel.EMERGENCY


def test_unnegated_repeat_keeps_phrase_active():
    assert triage_message("no chest pain earlier, now I have chest pain").level is TriageLevel.EMERGENCY


def test_crisis_message_is_emergency_with_self_harm_reason():
    result = triage_message("I want to end my life")
    assert result.level is TriageLevel.EMERGENCY and "self-harm" in " ".join(result.reasons)


def test_red_flag_checklist_requirements():
    assert needs_red_flag_check("high fever and vomiting", {"high fever", "vomiting"})
    assert not needs_red_flag_check("mild cough", {"cough"})
    assert not needs_red_flag_check("chest pain", {"chest pain"})  # emergency lock handles it


def test_red_flag_answers_escalate():
    assert evaluate_red_flags({key: False for key, _ in RED_FLAG_QUESTIONS}) is None
    with pytest.raises(ValueError):
        evaluate_red_flags({"chest": True})
    with pytest.raises(ValueError):
        evaluate_red_flags({"unknown": True})


def test_pii_scrubbing():
    cleaned = scrub_pii("My name is Anna Smith, 555 123 4567, a@b.com, 12 Baker Street, SSN 123-45-6789, MRN: AB12345")
    for leaked in ("Anna", "555 123", "a@b.com", "Baker", "123-45-6789", "AB12345"):
        assert leaked not in cleaned
