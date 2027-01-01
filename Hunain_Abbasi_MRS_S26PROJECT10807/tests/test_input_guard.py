import pytest
from src.config import MAX_MESSAGE_CHARS
from src.input_guard import clean_text, validate_message


@pytest.mark.parametrize("text", ["", "   ", "!!!!!!", "aaaaaaaaaaaaaa", "12345 67890", "x" * (MAX_MESSAGE_CHARS + 1)])
def test_rejects_noise_empty_and_oversized(text):
    assert validate_message(text).ok is False


def test_accepts_normal_description():
    assert validate_message("fever and sore throat since yesterday").ok


def test_strips_control_characters():
    assert "\x00" not in clean_text("fever\x00 cough\x07")
