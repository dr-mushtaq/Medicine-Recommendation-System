"""Headless Streamlit run: confirmation gate and emergency lock work in the real UI."""
import pytest

pytest.importorskip("streamlit.testing.v1")
from pathlib import Path  # noqa: E402

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture()
def app():
    return AppTest.from_file(APP, default_timeout=180).run()


def _text(at):
    return " ".join(m.value for m in at.markdown)


def test_pre_ranking_notice_is_always_visible(app):
    assert not app.exception
    assert any("not diagnostic" in i.value for i in app.info)


def test_ranking_waits_for_confirmation(app):
    app.chat_input[0].set_value("I have fever, cough and sore throat for 3 days").run()
    assert not app.exception
    confirm = [b for b in app.button if "Confirm these symptoms" in b.label]
    assert confirm and "Educational pattern" not in _text(app) and "Insufficient specificity" not in _text(app)
    confirm[0].click().run()
    assert not app.exception
    assert any("Edit confirmed symptoms" in b.label for b in app.button)


def test_emergency_locks_chat_input(app):
    app.chat_input[0].set_value("chest pain and my left arm feels weird").run()
    assert not app.exception
    assert app.chat_input[0].disabled
    assert any("Ranking has stopped" in e.value for e in app.error)
