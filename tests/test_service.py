"""Tests that need no API key and no model download."""
import os
from pathlib import Path

from fastapi.testclient import TestClient

from app.answerer import REFUSAL, Answerer, Citation
from app.documents import load_chunks, normalise
from app.main import create_app

os.environ.setdefault("ANTHROPIC_API_KEY", "not-used-in-tests")
CHUNKS = load_chunks(Path(__file__).parent.parent / "policies")
ANSWERER = Answerer(CHUNKS, "claude-haiku-5-5", 5)
PATERNITY = "Fathers and partners receive 10 working days of paternity leave at full pay."


def check(doc_id, section, quote):
    return ANSWERER.check_citation(Citation(doc_id=doc_id, section=section, quote=quote))


def test_policies_are_split_into_48_sections():
    keys = [chunk.key for chunk in CHUNKS]
    assert len(keys) == 48
    assert "08_parental_leave_policy#2" in keys


def test_normalise_ignores_markdown_and_spaces_but_keeps_case():
    assert normalise("**10 working days**  of leave") == "10 working days of leave"
    assert normalise("Leave") != normalise("leave")


def test_citation_check():
    assert check("08_parental_leave_policy", "2", PATERNITY)["section"] == "2"  # exact quote kept
    assert check("08_parental_leave_policy", "1", PATERNITY)["section"] == "2"  # wrong section corrected
    assert check("08_parental_leave_policy", "2", "Dogs are welcome.") is None  # invented quote dropped
    assert check("99_pension_policy", "1", PATERNITY) is None  # unknown document dropped


class FakeAssistant:
    """Stands in for the real assistant, so the API can be tested without a key."""

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error

    def ask(self, question):
        if self.error:
            raise self.error
        return self.result


def ask(assistant, body):
    with TestClient(create_app(assistant), raise_server_exceptions=False) as client:
        return client.post("/ask", json=body)


def test_health():
    with TestClient(create_app(FakeAssistant())) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_bad_input_returns_422():
    for body in [{}, {"question": ""}, {"question": "   "}, {"question": "x" * 1001}, {"question": 5}]:
        response = ask(FakeAssistant(), body)
        assert response.status_code == 422
        assert "error" in response.json()


def test_refusal_echoes_the_question():
    refusal = {"answered": False, "answer": REFUSAL, "citations": []}
    response = ask(FakeAssistant(refusal), {"question": "Can I bring my dog?"})
    assert response.status_code == 200
    assert response.json() == {"question": "Can I bring my dog?", **refusal}


def test_failure_returns_500_not_a_refusal():
    response = ask(FakeAssistant(error=RuntimeError("boom")), {"question": "anything"})
    assert response.status_code == 500
    assert "error" in response.json()
