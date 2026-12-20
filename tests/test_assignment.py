"""Tests for the two assignment scripts (mocked Groq, no key or internet needed)."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import groq
import httpx
import pytest
from streamlit.testing.v1 import AppTest

DIR = Path(__file__).resolve().parents[1] / "assignment"
REQ = httpx.Request("POST", "https://api.groq.com")
q1_spec = importlib.util.spec_from_file_location("q1", DIR / "q1_error_handling.py")
q1 = importlib.util.module_from_spec(q1_spec)
q1_spec.loader.exec_module(q1)


def client_raising(exc=None, text="Hello!"):
    def create(**k):
        if exc:
            raise exc
        return NS(choices=[NS(message=NS(content=text))])
    return NS(chat=NS(completions=NS(create=create)))


@pytest.mark.parametrize("exc,expected", [
    (groq.AuthenticationError("bad", response=httpx.Response(401, request=REQ), body=None), "API key is incorrect"),
    (groq.APIConnectionError(request=REQ), "internet connection"),
    (groq.APITimeoutError(request=REQ), "timed out"),
    (groq.RateLimitError("slow", response=httpx.Response(429, request=REQ), body=None), "Too many requests"),
    (groq.InternalServerError("x", response=httpx.Response(503, request=REQ), body=None), "code 503"),
    (ValueError("boom"), "unexpected"),
])
def test_q1_errors_are_messages(exc, expected):
    ok, msg = q1.ask_ai(client_raising(exc), "hi")
    assert not ok and expected in msg


def test_q1_success_and_empty_answer():
    assert q1.ask_ai(client_raising(), "hi") == (True, "Hello!")
    assert q1.ask_ai(client_raising(text=""), "hi")[0] is False


def test_q1_loop_survives_everything(monkeypatch, capsys):
    inputs = iter(["", "   ", "What is AI?", "exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    monkeypatch.setattr(q1, "create_client", lambda: client_raising(groq.APIConnectionError(request=REQ)))
    q1.main()
    out = capsys.readouterr().out
    assert out.count("empty") == 2 and "internet connection" in out and "Goodbye" in out


def test_q1_ctrl_c(monkeypatch, capsys):
    def boom(_):
        raise KeyboardInterrupt
    monkeypatch.setattr("builtins.input", boom)
    monkeypatch.setattr(q1, "create_client", lambda: client_raising())
    q1.main()
    assert "Goodbye" in capsys.readouterr().out


def test_q1_missing_key(monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr(q1, "load_dotenv", lambda: None)
    assert q1.create_client() is None and "No API key" in capsys.readouterr().out


FORMATTED = "## RAG\n**Retrieval + generation.**\n### Key points\n- Retrieve\n- Generate\n### Steps\n1. Index\n2. Query"


def run_q2(fail=None, answer=FORMATTED):
    def create(self, **k):
        if fail:
            raise fail
        return NS(choices=[NS(message=NS(content=answer))])
    with patch("groq.resources.chat.completions.Completions.create", create):
        at = AppTest.from_file(str(DIR / "q2_formatted_output.py")).run()
        at.sidebar.text_input[0].set_value("gsk_test")
        at.chat_input[0].set_value("What is RAG?").run()
        return at


def test_q2_formatted_in_container_and_clear():
    at = run_q2()
    md = " ".join(m.value for m in at.markdown)
    assert "## RAG" in md and "- Retrieve" in md and "1. Index" in md and not at.exception
    at.sidebar.button[0].click().run()
    assert at.session_state.chat == []


def test_q2_plain_text_gets_formatted():
    at = run_q2(answer="RAG combines search with an LLM. It retrieves documents. It then generates an answer. It reduces hallucination.")
    md = " ".join(m.value for m in at.markdown)
    assert "## Answer" in md and "- It retrieves documents." in md


def test_q2_errors_and_empty():
    at = run_q2(fail=groq.APIConnectionError(request=REQ))
    assert "internet connection" in at.error[0].value and not at.exception
    at.chat_input[0].set_value("   ").run()
    assert "type a question" in at.warning[0].value
