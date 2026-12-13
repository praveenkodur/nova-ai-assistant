"""Groq client wrapper: timeouts, retries with backoff, model fallback, streaming, token tracking."""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator

import groq

from .config import (HELPER_MODEL, MAX_RETRIES, NON_CHAT_MARKERS, PREFERRED_MODELS,
                     REQUEST_TIMEOUT, TOTAL_DEADLINE, WEB_SEARCH_MODELS)
from .errors import AppError, classify, make_error

THINK_TAG = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def est_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token). Good enough for budgeting."""
    return max(1, len(text or "") // 4)


@dataclass
class LLMResult:
    text: str = ""
    model: str = ""
    usage: dict = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    latency: float = 0.0
    finish_reason: str = ""
    sources: list = field(default_factory=list)     # [{"title":..., "url":...}] from web search
    attempts: list = field(default_factory=list)    # what was tried, for the Debug panel
    cached: bool = False

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("text", "model", "usage", "latency", "finish_reason", "sources")}


class LLMClient:
    def __init__(self, api_key: str, log, timeout: int = REQUEST_TIMEOUT, max_retries: int = MAX_RETRIES):
        if not api_key:
            raise make_error("MISSING_KEY")
        # max_retries=0: we do our own retries so we control backoff, deadlines and model fallback
        self.client = groq.Groq(api_key=api_key, timeout=timeout, max_retries=0)
        self.log, self.timeout, self.max_retries = log, timeout, max_retries
        self.available: list[str] = []
        self.dropped_params: dict[str, set] = {}     # params a model rejected; never sent again
        self.stats = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                      "errors": 0, "retries": 0, "fallbacks": 0}

    # ------------------------------------------------------------------ health
    def verify(self) -> list[str]:
        """Check the key and load the chat models it can use."""
        start = time.time()
        try:
            models = self.client.with_options(timeout=10).models.list()
        except Exception as e:
            err = classify(e)
            self.log.error("Key check failed: %s", err)
            raise err
        names = sorted(m.id for m in models.data
                       if getattr(m, "active", True) is not False
                       and not any(x in m.id.lower() for x in NON_CHAT_MARKERS))
        # put preferred models first
        self.available = [m for m in PREFERRED_MODELS if m in names] + [m for m in names if m not in PREFERRED_MODELS]
        self.log.info("Key verified in %.2fs, %d chat models", time.time() - start, len(self.available))
        return self.available

    def fallback_chain(self, model: str, limit: int = 3) -> list[str]:
        others = [m for m in (self.available or PREFERRED_MODELS) if m != model]
        return [model] + others[: limit - 1]

    def helper_model(self) -> str:
        return HELPER_MODEL if not self.available or HELPER_MODEL in self.available else self.available[0]

    # ------------------------------------------------------------------ params
    def _params(self, model, messages, max_tokens, temperature, reasoning, json_mode, web_search, stream):
        p = {"model": model, "messages": messages, "max_completion_tokens": int(max_tokens),
             "temperature": temperature, "stream": stream}
        if model.startswith("openai/gpt-oss"):
            p["reasoning_effort"] = reasoning          # "low" saves the most tokens
            p["include_reasoning"] = False             # don't send the thinking text back
        elif "qwen" in model:
            p["reasoning_format"] = "hidden"
        if json_mode:
            p["response_format"] = {"type": "json_object"}
        if web_search and model in WEB_SEARCH_MODELS:
            p["tools"] = [{"type": "browser_search"}]
            p["tool_choice"] = "required"
        for bad in self.dropped_params.get(model, ()):
            p.pop(bad, None)
        return p

    # ------------------------------------------------------------------ core retry loop
    def _with_retries(self, models: list[str], attempt_fn: Callable[[str, float], object], deadline: float, attempts: list):
        last: AppError | None = None
        for i, model in enumerate(models):
            if i > 0:
                self.stats["fallbacks"] += 1
                self.log.warning("Falling back to %s", model)
            tries = 0
            while True:
                remaining = deadline - time.time()
                if remaining < 2:
                    raise make_error("DEADLINE", f"Last error: {last}" if last else "")
                try:
                    self.stats["requests"] += 1
                    return attempt_fn(model, min(self.timeout, remaining))
                except Exception as e:
                    err = classify(e)
                    self.stats["errors"] += 1
                    attempts.append({"model": model, "error": err.code, "detail": err.details[:300]})
                    self.log.warning("%s on %s (try %d): %s", err.code, model, tries + 1, err.details[:200])
                    last = err
                    # A parameter this model doesn't support: drop it and resend right away
                    param = err.extra.get("unsupported_param")
                    if param and param not in self.dropped_params.get(model, set()):
                        self.dropped_params.setdefault(model, set()).add(param)
                        self.log.info("Removed unsupported param %s for %s", param, model)
                        continue
                    if err.code in ("AUTH_INVALID", "CONTENT_FILTER", "MISSING_KEY", "STREAM_BROKEN"):
                        raise err                         # no point retrying or switching
                    if err.retryable and tries < self.max_retries:
                        tries += 1
                        self.stats["retries"] += 1
                        wait = err.retry_after or min(8.0, (2 ** tries) * 0.5 + random.uniform(0, 0.5))
                        wait = min(wait, max(0.0, deadline - time.time() - 2))
                        self.log.info("Retrying in %.1fs", wait)
                        time.sleep(wait)
                        continue
                    if err.try_next_model:
                        break                             # next model in the chain
                    raise err
        raise last or make_error("UNKNOWN")

    def _record_usage(self, usage, result: LLMResult):
        if usage is None:
            return
        u = {"prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
             "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
             "total_tokens": getattr(usage, "total_tokens", 0) or 0}
        for k, v in u.items():
            result.usage[k] += v
            self.stats[k] += v

    # ------------------------------------------------------------------ non-streaming
    def complete(self, messages, model, *, max_tokens=800, temperature=0.3, reasoning="low",
                 json_mode=False, web_search=False, fallback=True, deadline=None) -> LLMResult:
        deadline = deadline or time.time() + TOTAL_DEADLINE
        result, start = LLMResult(), time.time()
        models = self.fallback_chain(model) if fallback else [model]
        if web_search:  # only these models can search; put them first
            models = [m for m in models if m in WEB_SEARCH_MODELS] or [m for m in WEB_SEARCH_MODELS
                                                                         if not self.available or m in self.available]

        def attempt(m, timeout):
            budget = max_tokens
            for _ in range(2):   # second pass only if a reasoning model used the whole budget thinking
                params = self._params(m, messages, budget, temperature, reasoning, json_mode, web_search, False)
                resp = self.client.with_options(timeout=timeout).chat.completions.create(**params)
                self._record_usage(resp.usage, result)
                if not resp.choices:
                    raise make_error("EMPTY_RESPONSE", "No choices in response")
                choice = resp.choices[0]
                text = THINK_TAG.sub("", choice.message.content or "").strip()
                if text:
                    result.text, result.model, result.finish_reason = text, m, choice.finish_reason or ""
                    result.sources = extract_sources(choice.message)
                    return result
                if choice.finish_reason == "length":
                    budget *= 2
                    self.log.info("Empty answer (budget used by reasoning); retrying with %d tokens", budget)
                    continue
                break
            raise make_error("EMPTY_RESPONSE", f"finish_reason={choice.finish_reason}")

        self._with_retries(models, attempt, deadline, result.attempts)
        result.latency = round(time.time() - start, 2)
        self.log.info("OK %s | %s tokens | %.2fs", result.model, result.usage["total_tokens"], result.latency)
        return result

    # ------------------------------------------------------------------ streaming
    def stream(self, messages, model, result: LLMResult, *, max_tokens=800, temperature=0.5,
               reasoning="low", deadline=None) -> Iterator[str]:
        """Yield text as it arrives. Retries/fallback happen only before the first word is shown.
        Fills `result` (model, usage, finish_reason) as it goes."""
        deadline = deadline or time.time() + TOTAL_DEADLINE
        start = time.time()

        def open_stream(m, timeout):
            params = self._params(m, messages, max_tokens, temperature, reasoning, False, False, True)
            stream = self.client.with_options(timeout=timeout).chat.completions.create(**params)
            it = iter(stream)
            buffered = []
            for chunk in it:                         # wait for the first real text (errors here can be retried)
                self._chunk_meta(chunk, result)
                text = _chunk_text(chunk)
                if text:
                    buffered.append(text)
                    break
            else:
                raise make_error("EMPTY_RESPONSE", "Stream ended with no text")
            result.model = m
            return buffered, it

        buffered, it = self._with_retries(self.fallback_chain(model), open_stream, deadline, result.attempts)
        cleaner = ThinkFilter()
        parts = []
        try:
            for piece in cleaner.feed("".join(buffered)):
                parts.append(piece)
                yield piece
            for chunk in it:
                if time.time() > deadline:
                    raise make_error("TIMEOUT", "Streaming exceeded the total deadline")
                self._chunk_meta(chunk, result)
                for piece in cleaner.feed(_chunk_text(chunk)):
                    parts.append(piece)
                    yield piece
            for piece in cleaner.flush():
                parts.append(piece)
                yield piece
        except AppError:
            raise
        except Exception as e:
            err = classify(e)
            self.stats["errors"] += 1
            self.log.error("Stream broke after %d chars: %s", len("".join(parts)), err.details[:200])
            raise make_error("STREAM_BROKEN", err.details, extra={"partial": "".join(parts)})
        finally:
            result.text = "".join(parts).strip()
            result.latency = round(time.time() - start, 2)
        if result.usage["total_tokens"] == 0:       # some streams don't report usage: estimate it
            est_in = sum(est_tokens(m["content"]) for m in messages)
            est_out = est_tokens(result.text)
            result.usage = {"prompt_tokens": est_in, "completion_tokens": est_out, "total_tokens": est_in + est_out,
                            "estimated": True}
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                self.stats[k] += result.usage[k]
        self.log.info("STREAM OK %s | %s tokens | %.2fs", result.model, result.usage["total_tokens"], result.latency)

    def _chunk_meta(self, chunk, result: LLMResult):
        usage = getattr(chunk, "usage", None) or getattr(getattr(chunk, "x_groq", None), "usage", None)
        if usage is not None:
            self._record_usage(usage, result)
        if chunk.choices and chunk.choices[0].finish_reason:
            result.finish_reason = chunk.choices[0].finish_reason


def _chunk_text(chunk) -> str:
    if not getattr(chunk, "choices", None):
        return ""
    return getattr(chunk.choices[0].delta, "content", None) or ""


class ThinkFilter:
    """Hides <think>...</think> blocks in streamed text, even if a tag is split across chunks."""

    def __init__(self):
        self.buf, self.inside = "", False

    def feed(self, text: str):
        self.buf += text
        out = []
        while self.buf:
            if self.inside:
                end = self.buf.find("</think>")
                if end == -1:
                    self.buf = self.buf[-8:]
                    break
                self.buf, self.inside = self.buf[end + 8:].lstrip(), False
            else:
                start = self.buf.find("<think>")
                if start == -1:
                    lt = self.buf.rfind("<")
                    # hold back a possible partial "<think" at the end; release everything before it
                    cut = lt if lt != -1 and len(self.buf) - lt < 7 else len(self.buf)
                    if cut > 0:
                        out.append(self.buf[:cut])
                    self.buf = self.buf[cut:]
                    break
                if start:
                    out.append(self.buf[:start])
                self.buf, self.inside = self.buf[start + 7:], True
        return out

    def flush(self):
        rest, self.buf = ("" if self.inside else self.buf), ""
        return [rest] if rest else []


def extract_sources(message) -> list[dict]:
    """Pull real source links from Groq's browser_search results."""
    found, seen = [], set()

    def add(title, url, content=""):
        if url and url.startswith("http") and url not in seen:
            seen.add(url)
            found.append({"title": (title or url)[:120], "url": url, "content": (content or "")[:900]})

    for tool in getattr(message, "executed_tools", None) or []:
        for r in getattr(tool, "browser_results", None) or []:
            add(getattr(r, "title", ""), getattr(r, "url", ""), getattr(r, "content", ""))
        sr = getattr(tool, "search_results", None)
        for r in (getattr(sr, "results", None) or []) if sr else []:
            add(getattr(r, "title", ""), getattr(r, "url", ""), getattr(r, "content", ""))
    for url in re.findall(r"https?://[^\s)\]>\"']+", getattr(message, "content", "") or ""):
        add("", url.rstrip(".,;"))
    return found[:10]
