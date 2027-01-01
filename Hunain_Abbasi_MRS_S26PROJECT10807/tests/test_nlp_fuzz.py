import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings, strategies as st  # noqa: E402

from src.data_pipeline import load_data_bundle  # noqa: E402
from src.input_guard import validate_message  # noqa: E402
from src.nlp import HuggingFaceSymptomExtractor, SymptomMapper, parse_duration_days  # noqa: E402
from src.safety import scrub_pii, triage_message  # noqa: E402

_EXTRACTOR = HuggingFaceSymptomExtractor(SymptomMapper(load_data_bundle().feature_names))
_FAST = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@_FAST
@given(st.text(max_size=300))
def test_extractor_and_safety_never_crash(text):
    result = _EXTRACTOR.extract(text)
    assert set(result.symptoms).isdisjoint(result.negated_symptoms)
    triage_message(text, set(result.symptoms))
    scrub_pii(text)
    validate_message(text)


@_FAST
@given(st.text(max_size=100))
def test_duration_parser_is_bounded(text):
    value = parse_duration_days(text)
    assert value is None or 0 < value <= 365


@_FAST
@given(st.sampled_from(["chest pain", "coughing up blood", "slurred speech", "cannot breathe"]), st.text(alphabet="abcdef ", max_size=20))
def test_emergency_phrase_survives_surrounding_noise(phrase, noise):
    assert triage_message(f"{noise} {phrase} {noise}").level.value == "Emergency"
