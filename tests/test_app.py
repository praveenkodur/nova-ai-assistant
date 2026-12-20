"""End-to-end UI tests with Streamlit's AppTest and a mocked Groq API.  Run:  pytest -q"""

import html
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import groq
import httpx
import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
REQ = httpx.Request("POST", "https://api.groq.com")
STATE = {"fail": None, "calls": []}


def _usage():
    return NS(prompt_tokens=20, completion_tokens=30, total_tokens=50)


def fake_create(self, **p):
    STATE["calls"].append(p)
    if STATE["fail"]:
        raise STATE["fail"]
    system = p["messages"][0]["content"]
    user = p["messages"][-1]["content"]
    if p.get("tools"):
        tool = NS(browser_results=[NS(title="NASA", url="https://www.nasa.gov/wall", content="Not visible.")],
                  search_results=None)
        return NS(choices=[NS(message=NS(content="NASA: not visible", executed_tools=[tool]), finish_reason="stop")],
                  usage=_usage())
    if p.get("response_format"):
        if "fix user prompts" in system:
            data = {"fixed": "What is machine learning?", "changed": True, "clear": True, "note": "typos"}
        else:
            data = {"claim": "Great Wall visible", "verdict": "FALSE", "confidence": 90, "summary": "Not visible.",
                    "explanation": "Too narrow.", "evidence": [{"source": 1, "stance": "refutes", "point": "x"}]}
        return NS(choices=[NS(message=NS(content=json.dumps(data), executed_tools=None), finish_reason="stop")],
                  usage=_usage())
    if p.get("stream"):
        text = f"Answer to: {user[:40]}"
        if "table" in user.lower():
            text = ("**Summary.**\n\n## Data\n| Year | Sites |\n|---|---|\n| 2022 | 10 |\n| 2023 | 25 |\n| 2024 | 50 |\n\n"
                    "```mermaid\nA[Camera (CCTV)] --> B{Violation?}\n```\n\n### Key takeaways\n- Growth")
        words = text.split(" ")
        chunks = [NS(choices=[NS(delta=NS(content=w + " "), finish_reason=None)], usage=None, x_groq=None) for w in words]
        chunks.append(NS(choices=[NS(delta=NS(content=None), finish_reason="stop")], usage=None, x_groq=NS(usage=_usage())))
        return iter(chunks)
    return NS(choices=[NS(message=NS(content="chunk notes", executed_tools=None), finish_reason="stop")], usage=_usage())


def fake_list(self, **k):
    if STATE.get("list_fail"):
        raise STATE["list_fail"]
    return NS(data=[NS(id=m, active=True) for m in ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "whisper-large-v3")])


@pytest.fixture
def app():
    STATE.update(fail=None, list_fail=None, calls=[])
    with patch("groq.resources.chat.completions.Completions.create", fake_create), \
         patch("groq.resources.models.Models.list", fake_list), \
         patch("core.factcheck.wikipedia_reachable", lambda: True), \
         patch("app.wikipedia_reachable", lambda: True, create=True), \
         patch("core.assistant.wikipedia_evidence", lambda claim, log=None: [
             {"title": "Wikipedia: Great Wall", "url": "https://en.wikipedia.org/wiki/Great_Wall_of_China",
              "content": "not visible", "origin": "wikipedia"}]), \
         patch("time.sleep", lambda s: None):
        at = AppTest.from_file(APP, default_timeout=30).run()
        yield at


def connect(at, key="gsk_validkey123456"):
    at.sidebar.text_input(key="api_key").set_value(key)
    at.sidebar.button[0].click().run()
    return at


def ask(at, text):
    at.chat_input[0].set_value(text).run()
    return at


def chat_text(at):
    return " ".join(m.value for msg in at.chat_message for m in msg.markdown)


def test_first_load(app):
    assert not app.exception
    assert "STEP 1" in html.unescape(" ".join(m.value for m in app.markdown))


def test_bad_key_format(app):
    connect(app, "abc")
    assert "doesn't look like a Groq key" in html.unescape(" ".join(m.value for m in app.sidebar.markdown))


def test_rejected_key(app):
    STATE["list_fail"] = groq.AuthenticationError("Invalid API Key", response=httpx.Response(401, request=REQ), body=None)
    connect(app)
    assert "API key rejected" in html.unescape(" ".join(m.value for m in app.sidebar.markdown))


def test_connect_ask_name_cache(app):
    connect(app)
    assert not app.exception and app.sidebar.selectbox(key="model").options == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    ask(app, "My name is Praveen. What is RAG?")
    assert "Answer to:" in chat_text(app)
    assert app.session_state.memory.user_name == "Praveen"
    assert "Praveen" in app.markdown[1].value                          # hero greeting
    system = [c for c in STATE["calls"] if c.get("stream")][0]["messages"][0]["content"]
    assert "Praveen" in system
    n = len(STATE["calls"])
    ask(app, "My name is Praveen. What is RAG?")                         # identical -> cache
    assert len(STATE["calls"]) == n
    assert "from cache" in html.unescape(" ".join(m.value for m in app.markdown))
    assert app.metric[2].value == "1"


def test_typo_fixed(app):
    connect(app)
    ask(app, "wht is machne lerning")
    assert any("read your prompt as" in c.value for c in app.caption)
    assert "What is machine learning" in chat_text(app)


def test_fact_check(app):
    connect(app)
    app.segmented_control(key="feature").set_value("factcheck").run()
    ask(app, "The Great Wall of China is visible from space")
    page = html.unescape(" ".join(m.value for m in app.markdown))
    assert "False" in page and "nasa.gov" in page and "trusted" in page and not app.exception


def test_rate_limit_error_and_retry(app):
    connect(app)
    STATE["fail"] = groq.RateLimitError("Rate limit reached: tokens per minute",
                                        response=httpx.Response(429, request=REQ), body=None)
    ask(app, "What is a neural network?")
    page = html.unescape(" ".join(m.value for m in app.markdown))
    assert "Rate limit reached" in page or "Gave up" in page
    retry = [b for b in app.button if b.label == "Retry"]
    assert retry
    STATE["fail"] = None
    retry[0].click().run()
    assert "Answer to:" in chat_text(app) and not app.exception


def test_gibberish_has_no_retry(app):
    connect(app)
    ask(app, "asdf qwer zxcv")
    assert "couldn't understand" in html.unescape(" ".join(m.value for m in app.markdown))
    assert not [b for b in app.button if b.label == "Retry"]


def test_long_summary(app):
    connect(app)
    app.segmented_control(key="feature").set_value("summarize").run()
    ask(app, "AI is changing construction. " * 1200)
    assert any("summarized in" in c.value for c in app.caption) and not app.exception


def test_debug_console_and_new_chat(app):
    connect(app)
    app.sidebar.toggle(key="debug").set_value(True).run()
    ask(app, "Hello there, I'm Asha")
    assert any("Debug console" in e.label for e in app.expander)
    [b for b in app.sidebar.button if b.label == "New chat"][0].click().run()
    assert app.session_state.messages == [] and app.session_state.memory.user_name is None


def test_table_becomes_chart_and_mermaid_renders(app):
    connect(app)
    ask(app, "Show the rollout as a table")
    assert not app.exception
    assert len(app.get("arrow_vega_lite_chart")) + len(app.get("vega_lite_chart")) >= 1      # auto-chart drawn
    assert app.get("mermaid_chart") or any("Diagram" in c.value for c in app.caption)
    assert "No diagram type" not in html.unescape(" ".join(m.value for m in app.markdown))
    system = [c for c in STATE["calls"] if c.get("stream")][-1]["messages"][0]["content"]
    assert "## " in system and "Markdown table" in system


def test_analytics_view(app):
    connect(app)
    ask(app, "What is RAG?")
    ask(app, "What is RAG?")                                      # cache hit
    app.segmented_control(key="feature").set_value("summarize").run()
    ask(app, "AI is changing construction. Sites use cameras. Safety improves. Costs fall. " * 3)
    app.segmented_control(key="feature").set_value("factcheck").run()
    ask(app, "The Great Wall of China is visible from space")
    app.segmented_control(key="feature").set_value("create").run()
    ask(app, "Write a paragraph about AI in EPC projects")
    STATE["fail"] = groq.AuthenticationError("bad", response=httpx.Response(401, request=REQ), body=None)
    ask(app, "Write a paragraph about drones on construction sites")
    STATE["fail"] = None

    ev = app.session_state.events
    assert [e["feature"] for e in ev] == ["qa", "qa", "summarize", "factcheck", "create", "create"]
    assert ev[1]["cached"] and ev[1]["tokens"] == 0 and ev[-1]["status"] == "error"
    assert ev[3]["tokens"] == 100 and ev[3]["api_calls"] == 2               # web search + verdict

    app.segmented_control(key="view").set_value("analytics").run()
    assert not app.exception
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["User requests"] == "6" and metrics["Summarizations"] == "1"
    assert metrics["Fact-checks"] == "1" and metrics["Paragraphs created"] == "2" and metrics["Cache hits"] == "1"
    charts = len(app.get("vega_lite_chart")) + len(app.get("arrow_vega_lite_chart"))
    assert charts >= 6
    assert not app.chat_input                                                # chat hidden in analytics view
    app.segmented_control(key="view").set_value("chat").run()
    assert app.chat_input and not app.exception


def test_empty_input_warning_no_message(app):
    connect(app)
    ask(app, "    ")
    assert "message was empty" in app.warning[0].value
    assert app.session_state.messages == [] and not app.exception


def test_answer_in_container_and_clear_chat(app):
    connect(app)
    ask(app, "My name is Ravi. Explain RAG briefly")
    assert not app.exception
    clear = [b for b in app.button if b.label == "Clear Chat"]
    assert clear
    clear[0].click().run()
    assert app.session_state.messages == [] and app.session_state.memory.turns == []
    assert app.session_state.memory.user_name == "Ravi"                  # name kept for the session
