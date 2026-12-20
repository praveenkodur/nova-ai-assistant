"""Tests for the core package. Run:  pytest -q
A fake Groq client raises the SDK's real exception classes, so every error path is exercised
without network access or an API key."""

import json
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import groq
import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import assistant as A, errors as E, factcheck as F, input_guard as G, prompts as P  # noqa: E402
from core.cache import ResponseCache, make_key  # noqa: E402
from core.config import Settings  # noqa: E402
from core.llm import LLMClient, LLMResult, ThinkFilter, extract_sources  # noqa: E402
from core.memory import SessionMemory, extract_name  # noqa: E402

LOG = logging.getLogger("test")
REQ = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def api_error(cls, status, msg="error", headers=None):
    return cls(msg, response=httpx.Response(status, request=REQ, headers=headers or {}), body=None)


def completion(text, finish="stop", tokens=10, executed_tools=None):
    msg = NS(content=text, executed_tools=executed_tools)
    return NS(choices=[NS(message=msg, finish_reason=finish)],
              usage=NS(prompt_tokens=tokens, completion_tokens=tokens, total_tokens=2 * tokens))


def chunk(text=None, finish=None, usage=None):
    return NS(choices=[NS(delta=NS(content=text), finish_reason=finish)], usage=None,
              x_groq=NS(usage=usage) if usage else None)


class FakeGroq:
    """script: list of things to return/raise, one per create() call. Records params."""

    def __init__(self, script, models=("openai/gpt-oss-120b", "openai/gpt-oss-20b", "whisper-large-v3")):
        self.script, self.calls, self._models = list(script), [], models
        self.chat = NS(completions=NS(create=self._create))
        self.models = NS(list=self._list)

    def with_options(self, **_):
        return self

    def _list(self):
        item = self.script.pop(0) if self.script and isinstance(self.script[0], Exception) else None
        if item:
            raise item
        return NS(data=[NS(id=m, active=True) for m in self._models])

    def _create(self, **params):
        self.calls.append(params)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_llm(script, **kw):
    llm = LLMClient("gsk_testkey123456", LOG, **kw)
    llm.client = FakeGroq(script)
    return llm


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)


# ---------------------------------------------------------------- errors
@pytest.mark.parametrize("exc,code", [
    (api_error(groq.AuthenticationError, 401), "AUTH_INVALID"),
    (api_error(groq.PermissionDeniedError, 403), "PERMISSION"),
    (api_error(groq.NotFoundError, 404, "model `x` does not exist"), "MODEL_NOT_FOUND"),
    (api_error(groq.RateLimitError, 429, "Rate limit reached: tokens per minute"), "RATE_LIMIT"),
    (api_error(groq.RateLimitError, 429, "Rate limit reached on tokens per day (TPD)"), "QUOTA_DAILY"),
    (api_error(groq.BadRequestError, 400, "Please reduce the length of the messages; context_length_exceeded"), "CONTEXT_TOO_LONG"),
    (api_error(groq.BadRequestError, 400, "json_validate_failed"), "JSON_INVALID"),
    (api_error(groq.BadRequestError, 400, "The model `x` has been decommissioned"), "MODEL_NOT_FOUND"),
    (api_error(groq.BadRequestError, 400, "something odd"), "BAD_REQUEST"),
    (api_error(groq.InternalServerError, 503, "over capacity"), "SERVER"),
    (api_error(groq.APIStatusError, 413, "payload too large"), "CONTEXT_TOO_LONG"),
    (groq.APITimeoutError(request=REQ), "TIMEOUT"),
    (groq.APIConnectionError(request=REQ), "CONNECTION"),
    (json.JSONDecodeError("x", "y", 0), "JSON_INVALID"),
    (ValueError("weird"), "UNKNOWN"),
])
def test_classify(exc, code):
    assert E.classify(exc).code == code


def test_retry_after_header_and_redaction():
    err = E.classify(api_error(groq.RateLimitError, 429, "slow down gsk_abcdefghijklmnop", {"retry-after": "3"}))
    assert err.retry_after == 3.0
    assert "gsk_abcdefghijklmnop" not in err.details


def test_unsupported_param_detected():
    err = E.classify(api_error(groq.BadRequestError, 400, "`reasoning_effort` is not supported with this model"))
    assert err.extra["unsupported_param"] == "reasoning_effort"


# ---------------------------------------------------------------- LLM client
def test_verify_filters_non_chat_models():
    llm = make_llm([])
    assert llm.verify() == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]


def test_verify_bad_key():
    llm = make_llm([api_error(groq.AuthenticationError, 401, "Invalid API Key")])
    with pytest.raises(E.AppError) as e:
        llm.verify()
    assert e.value.code == "AUTH_INVALID"


def test_missing_key():
    with pytest.raises(E.AppError) as e:
        LLMClient("", LOG)
    assert e.value.code == "MISSING_KEY"


def test_retry_then_success():
    llm = make_llm([api_error(groq.RateLimitError, 429), api_error(groq.InternalServerError, 500), completion("hi")])
    r = llm.complete([{"role": "user", "content": "x"}], "openai/gpt-oss-120b")
    assert r.text == "hi" and llm.stats["retries"] == 2 and len(r.attempts) == 2


def test_fallback_to_next_model_on_404():
    llm = make_llm([api_error(groq.NotFoundError, 404), completion("from 20b")])
    llm.available = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    r = llm.complete([{"role": "user", "content": "x"}], "openai/gpt-oss-120b")
    assert r.model == "openai/gpt-oss-20b" and llm.stats["fallbacks"] == 1


def test_auth_error_not_retried():
    llm = make_llm([api_error(groq.AuthenticationError, 401)])
    with pytest.raises(E.AppError) as e:
        llm.complete([{"role": "user", "content": "x"}], "openai/gpt-oss-120b")
    assert e.value.code == "AUTH_INVALID" and len(llm.client.calls) == 1


def test_unsupported_param_dropped_and_resent():
    llm = make_llm([api_error(groq.BadRequestError, 400, "include_reasoning is not supported"), completion("ok")])
    r = llm.complete([{"role": "user", "content": "x"}], "openai/gpt-oss-120b")
    assert r.text == "ok" and "include_reasoning" not in llm.client.calls[1]


def test_reasoning_params_only_for_gpt_oss():
    llm = make_llm([completion("a"), completion("b")])
    llm.complete([{"role": "user", "content": "x"}], "openai/gpt-oss-120b", reasoning="low")
    llm.complete([{"role": "user", "content": "x"}], "llama-x", fallback=False)
    assert llm.client.calls[0]["reasoning_effort"] == "low" and "reasoning_effort" not in llm.client.calls[1]


def test_empty_answer_doubles_budget():
    llm = make_llm([completion("", finish="length"), completion("answer")])
    r = llm.complete([{"role": "user", "content": "x"}], "openai/gpt-oss-120b", max_tokens=100)
    assert r.text == "answer" and llm.client.calls[1]["max_completion_tokens"] == 200


def test_deadline_respected():
    llm = make_llm([api_error(groq.RateLimitError, 429)] * 10)
    with pytest.raises(E.AppError) as e:
        llm.complete([{"role": "user", "content": "x"}], "m", fallback=False, deadline=time.time() + 1)
    assert e.value.code == "DEADLINE"


def test_think_tags_removed():
    llm = make_llm([completion("<think>secret</think>Visible")])
    assert llm.complete([{"role": "user", "content": "x"}], "qwen/q").text == "Visible"


def test_stream_ok_and_usage():
    stream = [chunk("Hel"), chunk("lo <thi"), chunk("nk>x</think> world"),
              chunk(finish="stop", usage=NS(prompt_tokens=5, completion_tokens=3, total_tokens=8))]
    llm = make_llm([iter(stream)])
    res = LLMResult()
    out = "".join(llm.stream([{"role": "user", "content": "x"}], "openai/gpt-oss-120b", res))
    assert out == "Hello world" and res.usage["total_tokens"] == 8 and res.finish_reason == "stop"


def test_stream_retry_before_first_token():
    llm = make_llm([api_error(groq.InternalServerError, 503), iter([chunk("ok", finish="stop")])])
    res = LLMResult()
    assert "".join(llm.stream([{"role": "user", "content": "x"}], "m", res)) == "ok"
    assert res.usage.get("estimated")          # no usage in stream -> estimated


def test_stream_broken_midway_keeps_partial():
    def gen():
        yield chunk("partial ")
        yield chunk("answer")
        raise httpx.ReadError("connection reset")
    llm = make_llm([gen()])
    res, got = LLMResult(), []
    with pytest.raises(E.AppError) as e:
        for piece in llm.stream([{"role": "user", "content": "x"}], "m", res):
            got.append(piece)
    assert e.value.code == "STREAM_BROKEN" and "partial" in e.value.extra["partial"]


def test_think_filter_split_tags():
    f = ThinkFilter()
    out = [p for c in ["a<th", "ink>zz</th", "ink>b"] for p in f.feed(c)] + f.flush()
    assert "".join(out) == "ab"


def test_extract_sources():
    tool = NS(browser_results=[NS(title="NASA", url="https://www.nasa.gov/x", content="c")], search_results=None)
    msg = NS(executed_tools=[tool], content="see https://en.wikipedia.org/wiki/Moon.")
    urls = [s["url"] for s in extract_sources(msg)]
    assert urls == ["https://www.nasa.gov/x", "https://en.wikipedia.org/wiki/Moon"]


# ---------------------------------------------------------------- input guard / routing
@pytest.mark.parametrize("text,code", [("", "INPUT_EMPTY"), ("   ", "INPUT_EMPTY"), ("!!!!", "INPUT_GIBBERISH"),
                                       ("asdf qwer zxcv", "INPUT_GIBBERISH")])
def test_bad_input(text, code):
    with pytest.raises(E.AppError) as e:
        G.check(text, "qa")
    assert e.value.code == code


def test_typos_and_vague():
    assert G.check("wht is machne lerning", "qa").typo_words
    assert G.check("help", "qa").vague
    assert not G.check("What is machine learning?", "qa").needs_fix
    assert not G.check("hello", "qa").needs_fix


def test_unicode_input_ok():
    assert G.check("செயற்கை நுண்ணறிவு என்றால் என்ன?", "qa").text


def test_long_input_truncated():
    r = G.check("word " * 20000, "summarize")
    assert r.truncated and r.notices


@pytest.mark.parametrize("text,feature", [
    ("What is AI?", "qa"), ("Is it true that bats are blind?", "factcheck"),
    ("Write a paragraph about rain", "create"), ("Summarize: blah", "summarize"),
    ("One. Two. Three. Four sentences here.", "summarize")])
def test_route(text, feature):
    assert P.route(text) == feature


# ---------------------------------------------------------------- memory / cache
@pytest.mark.parametrize("text,name", [("My name is Praveen Kodur", "Praveen Kodur"), ("I'm Praveen", "Praveen"),
                                       ("I am tired", None), ("call me raj", "Raj"),
                                       ("my name is praveen and I like AI", "Praveen"), ("I am a student", None)])
def test_extract_name(text, name):
    assert extract_name(text) == name


def test_memory_name_and_forget():
    m = SessionMemory()
    assert m.update_name("Hi, my name is Asha") == "set:Asha" and "Asha" in m.persona_line()
    assert m.update_name("please forget my name") == "forgot" and m.user_name is None


def test_memory_budget_and_compression_flag():
    m = SessionMemory()
    for i in range(10):
        m.add_turn(f"question {i} " + "x" * 500, "answer " + "y" * 800)
    assert m.needs_compression()
    msgs = m.context_messages()
    assert sum(len(x["content"]) for x in msgs) / 4 <= 1600
    m.apply_compression("summary")
    assert len(m.turns) == 6 and m.context_messages()[0]["content"].startswith("Summary")


def test_cache_lru_ttl():
    c = ResponseCache(max_items=2, ttl=100)
    c.set("a", {"usage": {"total_tokens": 5}})
    c.set("b", {})
    c.get("a")
    c.set("c", {})                       # evicts b (least recently used)
    assert c.get("b") is None and c.get("a") and c.tokens_saved == 10
    c.ttl = -1
    assert c.get("a") is None


def test_cache_key_normalised():
    assert make_key(x=" What is AI? ".lower().split().__str__()) == make_key(x="what is ai?".split().__str__())


# ---------------------------------------------------------------- assistant pipeline
def build(script, settings=None):
    llm = make_llm(script)
    llm.available = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    return A.Assistant(llm, SessionMemory(), ResponseCache(), LOG), settings or Settings()


def test_prepare_fixes_typos():
    fix = completion(json.dumps({"fixed": "What is machine learning?", "changed": True, "clear": True, "note": "typos"}))
    a, s = build([fix])
    p = a.prepare("wht is machne lerning", "auto", s)
    assert p.text == "What is machine learning?" and p.fix_note and p.feature == "qa"


def test_prepare_fixer_failure_keeps_original():
    a, s = build([api_error(groq.InternalServerError, 500)] * 9)
    p = a.prepare("wht is machne lerning", "qa", s)
    assert p.text == "wht is machne lerning"


def test_prepare_skips_fixer_for_clean_prompt():
    a, s = build([])
    a.prepare("What is machine learning?", "qa", s)
    assert a.llm.client.calls == []


def test_full_qa_flow_with_name_and_cache():
    a, s = build([iter([chunk("Hello Praveen!", finish="stop")])])
    p = a.prepare("My name is Praveen. What can you do?", "qa", s)
    msgs = a.build_messages(p, s)
    assert "Praveen" in msgs[0]["content"]
    key = a.cache_key(p, s)
    res = LLMResult()
    text = "".join(a.answer_stream(p, s, res))
    a.finish(p, text, s, key, {"content": text, "usage": res.usage})
    assert a.cache.get(key)["content"] == "Hello Praveen!" and a.memory.user_name == "Praveen"


def test_long_summary_map_reduce():
    long_text = ("This is a sentence about AI. " * 1500)
    n = len(A.split_text(long_text.strip(), 12_000))
    a, s = build([completion(f"notes {i}") for i in range(n)] + [iter([chunk("final", finish="stop")])])
    p = a.prepare(long_text, "summarize", s)
    res = LLMResult()
    assert "".join(a.answer_stream(p, s, res)) == "final" and any("parts" in n for n in p.notices)


def test_fact_check(monkeypatch):
    monkeypatch.setattr(A, "wikipedia_evidence", lambda claim, log=None: [
        {"title": "Wikipedia: Great Wall", "url": "https://en.wikipedia.org/wiki/Great_Wall_of_China",
         "content": "not visible from space", "origin": "wikipedia"}])
    web = completion("NASA says no https://www.nasa.gov/wall",
                     executed_tools=[NS(browser_results=[NS(title="NASA", url="https://www.nasa.gov/wall", content="no")],
                                        search_results=None)])
    verdict = completion(json.dumps({"claim": "c", "verdict": "false", "confidence": "92", "summary": "No.",
                                     "evidence": [{"source": 1, "stance": "refutes", "point": "p"},
                                                  {"source": 9, "stance": "supports"}]}))
    a, s = build([web, verdict])
    p = a.prepare("Is it true that the Great Wall is visible from space?", "auto", s)
    fc = a.fact_check(p, s)
    assert fc["verdict"] == "FALSE" and fc["confidence"] == 92 and len(fc["evidence"]) == 1
    assert all(src["trusted"] for src in fc["sources"]) and len(fc["sources"]) == 2


def test_fact_check_no_sources(monkeypatch):
    monkeypatch.setattr(A, "wikipedia_evidence", lambda claim, log=None: [])
    a, s = build([api_error(groq.InternalServerError, 500)] * 9)
    fc = a.fact_check(a.prepare("Fact check: unicorns live in Chennai", "auto", s), s)
    assert fc["verdict"] == "UNVERIFIABLE" and fc["notes"]


def test_verdict_validation_bad_values():
    fc = A.validate_verdict({"verdict": "banana", "confidence": "high"}, "c", [], [], {}, "m")
    assert fc["verdict"] == "UNVERIFIABLE" and fc["confidence"] == 0


def test_trusted_domains():
    assert F.is_trusted("https://en.wikipedia.org/wiki/X") and F.is_trusted("https://www.cdc.gov/a")
    assert F.is_trusted("https://www.isro.gov.in/") and not F.is_trusted("https://randomblog.com/x")
    assert not F.is_trusted("https://notwikipedia.org.evil.com/")


# ---------------------------------------------------------------- rich output (tables -> charts, Mermaid)
from core import rich as R  # noqa: E402

TABLE_MD = """## Sales
| Year | Revenue (₹ Cr) | Margin % |
|------|---:|---:|
| 2021 | 1,200 | 12% |
| 2022 | 1,450 | 13.5% |
| 2023 | 1.9K | 15% |
| **Total** | 4,550 | - |
"""


def test_table_to_chart_time_series():
    (cd,) = R.charts_for(TABLE_MD)
    assert cd.label == "Year" and cd.time_like and cd.default_kind == "Line"
    assert list(cd.frame.index) == ["2021", "2022", "2023"]          # Total row dropped
    assert cd.frame["Revenue (₹ Cr)"].tolist() == [1200, 1450, 1900]


def test_share_table_is_donut_and_text_table_ignored():
    md = "| Segment | Share |\n|---|---|\n| A | 40% |\n| B | 35% |\n| C | 25% |\n\n| Name | Role |\n|---|---|\n| x | y |\n| z | w |\n"
    charts = R.charts_for(md)
    assert len(charts) == 1 and charts[0].default_kind == "Donut"


def test_category_bar_chart():
    md = "| Model | Speed (tok/s) |\n|:--|--:|\n| A | 500 |\n| B | 1,200 |\n"
    (cd,) = R.charts_for(md)
    assert cd.default_kind == "Bar" and not cd.time_like


@pytest.mark.parametrize("cell,value", [("₹1,200", 1200), ("12.5%", 12.5), ("3 Cr", 3e7), ("2.5M", 2.5e6),
                                        ("-4", -4), ("abc", None), ("~40 km", 40), ("**15**", 15)])
def test_parse_number(cell, value):
    assert R.parse_number(cell) == value


def test_mermaid_repairs():
    code, ok = R.repair_mermaid("mermaid\nA[Start (v2)] --> B{Ok?}\nB -->|yes (go)| C(End)")
    assert ok and code.startswith("flowchart TD") and 'A["Start (v2)"]' in code and '|"yes (go)"|' in code


def test_mermaid_invalid_falls_back():
    assert R.repair_mermaid("Just some text\nwith no diagram")[1] is False
    assert R.repair_mermaid("")[1] is False


def test_split_segments_and_stream_safe():
    segs = R.split_segments("Intro\n```mermaid\nsequenceDiagram\nA->>B: hi\n```\nEnd")
    assert [s.kind for s in segs] == ["markdown", "mermaid", "markdown"] and segs[1].valid
    assert "```mermaid" not in R.stream_safe("x ```mermaid\ngraph")


def test_structured_prompt_defaults():
    s = Settings()
    assert s.length == "Long" and s.structured and s.tone == "Professional"
    sp = P.system_prompt("qa", "", 650, s.tone, s.summary_style)
    assert "## " in sp and "Markdown table" in sp and "mermaid" in sp
    assert "## " not in P.system_prompt("qa", "", 120)                          # short answers stay simple
    assert "Do not include Mermaid" in P.system_prompt("qa", "", 650, diagrams=False)


# ---------------------------------------------------------------- analytics
from core import analytics as AN  # noqa: E402


def _events():
    return [AN.make_event(1, "qa", True, "ok", False, "m", 500, 1, 2.0),
            AN.make_event(2, "qa", True, "ok", True, "m", 0, 0, 0),
            AN.make_event(3, "summarize", False, "ok", False, "m", 1500, 3, 4.0),
            AN.make_event(4, "factcheck", False, "ok", False, "m", 2000, 2, 6.0),
            AN.make_event(5, "create", False, "error", False, "", 0, 3, 1.0, "RATE_LIMIT")]


def test_analytics_summary():
    s = AN.summary(_events())
    assert s["requests"] == 5 and s["tokens"] == 4000 and s["api_calls"] == 9
    assert s["cache_hits"] == 1 and s["cache_rate"] == 20.0 and s["errors"] == 1
    assert s["avg_latency"] == 4.0                       # cache hit + error excluded
    assert s["by_feature"] == {"qa": 2, "summarize": 1, "create": 1, "factcheck": 1}


def test_analytics_frames():
    fc = AN.feature_counts(_events())
    assert list(fc["Feature"]) == list(AN.FEATURE_NAMES.values()) and fc["Requests"].sum() == 5
    tl = AN.timeline(_events())
    assert tl["cumulative_tokens"].iloc[-1] == 4000 and list(tl["source"]) == ["Model", "Cache", "Model", "Model", "Error"]
    assert AN.summary([])["requests"] == 0 and AN.timeline([]).empty


def test_ensure_structure():
    plain = "ML learns from data. It finds patterns. Models improve. It powers search."
    out = R.ensure_structure(plain)
    assert out.startswith("### Answer") and "- It finds patterns." in out
    steps = R.ensure_structure("To deploy, first build. Then push it. Next create the service. Finally test it.")
    assert "1. Then push it." in steps
    assert R.ensure_structure("## Done\n- x") == "## Done\n- x" and R.ensure_structure("Short. Two.") == "Short. Two."
