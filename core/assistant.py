"""The assistant pipeline:
check input -> remember name -> pick feature -> fix prompt -> cache -> run feature -> remember -> compress."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator

from . import input_guard, prompts
from .cache import ResponseCache, make_key, normalize
from .config import (CHUNK_TOKENS, LENGTHS, LONG_TEXT_TOKENS, REASONING_OVERHEAD, TOTAL_DEADLINE,
                     WEB_SEARCH_MODELS, Settings)
from .errors import AppError, make_error
from .factcheck import VERDICTS, format_evidence, is_trusted, wikipedia_evidence
from .llm import LLMClient, LLMResult, est_tokens
from .memory import SessionMemory

Step = Callable[[str], None]


@dataclass
class Prepared:
    original: str
    text: str
    feature: str
    auto_routed: bool = False
    notices: list[str] = field(default_factory=list)
    fix_note: str = ""
    name_event: str | None = None


class Assistant:
    def __init__(self, llm: LLMClient, memory: SessionMemory, cache: ResponseCache, log):
        self.llm, self.memory, self.cache, self.log = llm, memory, cache, log

    # ------------------------------------------------------------------ 1. prepare
    def prepare(self, raw: str, feature: str, s: Settings, step: Step = lambda m: None) -> Prepared:
        step("Checking your input")
        guess = prompts.route(raw) if feature == "auto" else feature
        guard = input_guard.check(raw, guess)                      # raises AppError for unusable input
        p = Prepared(original=raw, text=guard.text, feature=guess, auto_routed=feature == "auto",
                     notices=list(guard.notices))
        p.name_event = self.memory.update_name(guard.text)
        p.text = prompts.strip_command(p.text, p.feature)

        if s.auto_fix and guard.needs_fix and p.feature != "summarize":
            step("Fixing typos / clarifying your prompt")
            self._fix_prompt(p, guard)
        self.log.info("Prepared: feature=%s auto=%s fixed=%s chars=%d", p.feature, p.auto_routed,
                      bool(p.fix_note), len(p.text))
        return p

    def _fix_prompt(self, p: Prepared, guard):
        """Small, cheap model call. If it fails for any reason we just keep the original prompt."""
        last_user = next((t["content"] for t in reversed(self.memory.turns) if t["role"] == "user"), "")
        context = f"Recent context: {last_user[:300]}\n\n" if last_user and guard.vague else ""
        try:
            r = self.llm.complete(
                [{"role": "system", "content": prompts.PROMPT_FIXER},
                 {"role": "user", "content": f"{context}Prompt: {p.text}"}],
                self.llm.helper_model(), max_tokens=500, temperature=0, json_mode=True,
                deadline=time.time() + 20)
            data = json.loads(r.text)
            fixed = str(data.get("fixed") or "").strip()
            if data.get("changed") and fixed and fixed.lower() != p.text.lower() and len(fixed) < len(p.text) * 4 + 200:
                p.fix_note = str(data.get("note") or "Fixed spelling / made the request clearer")
                p.notices.append(f"✏️ I read your prompt as: “{fixed}”")
                p.text = fixed
        except Exception as e:
            self.log.warning("Prompt fixer skipped: %s", e)

    # ------------------------------------------------------------------ 2. cache
    def cache_key(self, p: Prepared, s: Settings) -> str:
        # Follow-ups ("why?", "tell me more about it") depend on the conversation, so the history is part
        # of their key. Self-contained questions are cached on their own text, so repeats are free.
        uses_history = p.feature in ("qa", "create") and is_followup(p.text) and bool(self.memory.turns)
        history_fp = (self.memory.summary + "".join(t["content"] for t in self.memory.turns[-4:])) if uses_history else ""
        return make_key(f=p.feature, m=s.model, r=s.reasoning, l=s.length, t=s.tone, st=s.summary_style,
                        fmt=(s.structured, s.diagrams),
                        ws=s.web_search, x=normalize(p.text), n=self.memory.user_name,
                        h=history_fp)

    # ------------------------------------------------------------------ 3a. chat answers (qa / create / summarize)
    def _budget(self, s: Settings, model: str) -> tuple[int, int]:
        words = LENGTHS[s.length]
        overhead = REASONING_OVERHEAD.get(s.reasoning, 400) if ("gpt-oss" in model or "qwen" in model) else 0
        return words, int(words * 1.8) + overhead + 50

    def build_messages(self, p: Prepared, s: Settings) -> list[dict]:
        words, _ = self._budget(s, s.model)
        system = prompts.system_prompt(p.feature, self.memory.persona_line(), words, s.tone, s.summary_style,
                                       structured=s.structured, diagrams=s.diagrams)
        history = self.memory.context_messages(include_history=p.feature in ("qa", "create"))
        user = p.text if p.feature != "summarize" else f"Text to summarize:\n\"\"\"\n{p.text}\n\"\"\""
        return [{"role": "system", "content": system}, *history, {"role": "user", "content": user}]

    def answer_stream(self, p: Prepared, s: Settings, result: LLMResult, step: Step = lambda m: None) -> Iterator[str]:
        deadline = time.time() + TOTAL_DEADLINE
        if p.feature == "summarize" and est_tokens(p.text) > LONG_TEXT_TOKENS:
            yield from self._summarize_long(p, s, result, step, deadline)
            return
        messages = self.build_messages(p, s)
        _, max_tokens = self._budget(s, s.model)
        step(f"Generating with {s.model}")
        if s.stream:
            yield from self.llm.stream(messages, s.model, result, max_tokens=max_tokens,
                                       temperature=s.temperature, reasoning=s.reasoning, deadline=deadline)
        else:
            r = self.llm.complete(messages, s.model, max_tokens=max_tokens, temperature=s.temperature,
                                  reasoning=s.reasoning, deadline=deadline)
            result.__dict__.update(r.__dict__)
            yield r.text

    def _summarize_long(self, p, s, result: LLMResult, step: Step, deadline) -> Iterator[str]:
        """Map-reduce: summarise each chunk with the small model, then summarise the notes."""
        chunks = split_text(p.text, CHUNK_TOKENS * 4)
        p.notices.append(f"📚 Long text: summarized in {len(chunks)} parts, then combined.")
        notes = []
        for i, chunk in enumerate(chunks, 1):
            step(f"Reading part {i} of {len(chunks)}")
            r = self.llm.complete([{"role": "system", "content": prompts.CHUNK_SUMMARY},
                                   {"role": "user", "content": chunk}],
                                  self.llm.helper_model(), max_tokens=900, temperature=0.2, deadline=deadline)
            notes.append(r.text)
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                result.usage[k] += r.usage.get(k, 0)
        combined = Prepared(original=p.original, text="\n\n".join(notes), feature="summarize")
        messages = self.build_messages(combined, s)
        _, max_tokens = self._budget(s, s.model)
        step("Combining the parts")
        partial = LLMResult()
        yield from self.llm.stream(messages, s.model, partial, max_tokens=max_tokens,
                                   temperature=s.temperature, reasoning=s.reasoning, deadline=deadline)
        result.model, result.finish_reason, result.text = partial.model, partial.finish_reason, partial.text
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            result.usage[k] += partial.usage.get(k, 0)

    # ------------------------------------------------------------------ 3b. fact-check
    def fact_check(self, p: Prepared, s: Settings, step: Step = lambda m: None) -> dict:
        deadline = time.time() + TOTAL_DEADLINE + 30
        claim = p.text[:1500]
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        evidence, notes = [], []

        step("Searching Wikipedia")
        evidence += wikipedia_evidence(claim, log=self.log)

        search_text, web_model = "", None
        if s.web_search:
            web_model = s.model if s.model in WEB_SEARCH_MODELS else next(
                (m for m in WEB_SEARCH_MODELS if not self.llm.available or m in self.llm.available), None)
            if web_model:
                step("Searching the web (trusted sources)")
                try:
                    r = self.llm.complete([{"role": "user", "content": prompts.FACT_SEARCH.format(claim=claim)}],
                                          web_model, max_tokens=2000, temperature=0.2, reasoning="low",
                                          web_search=True, deadline=deadline)
                    search_text = r.text
                    _add_usage(usage, r.usage)
                    known = {e["url"] for e in evidence}
                    for src in r.sources:
                        if src["url"] not in known:
                            evidence.append({**src, "origin": "web",
                                             "content": src.get("content") or _context_for(src["url"], search_text)})
                except AppError as e:
                    notes.append(f"Web search unavailable ({e.title}); used Wikipedia only.")
                    self.log.warning("Web search failed: %s", e)
            else:
                notes.append("Web search needs a GPT-OSS model; used Wikipedia only.")

        # Trusted sources first, then the rest
        evidence.sort(key=lambda e: not is_trusted(e["url"]))
        evidence = evidence[:8]
        for e in evidence:
            e["trusted"] = is_trusted(e["url"])

        if not evidence and not search_text:
            notes.append("No sources could be reached, so the claim could not be checked.")
            return {"claim": claim, "verdict": "UNVERIFIABLE", "confidence": 0,
                    "summary": "I couldn't reach any trusted sources to check this claim.",
                    "explanation": "", "evidence": [], "sources": [], "correction": "", "notes": notes,
                    "usage": usage}

        step("Weighing the evidence")
        ev_text = format_evidence(evidence)
        if search_text:
            ev_text += f"\n\nWeb search notes:\n{search_text[:2500]}"
        r = self.llm.complete([{"role": "user", "content": prompts.FACT_VERDICT.format(claim=claim, evidence=ev_text)}],
                              s.model, max_tokens=1500, temperature=0, reasoning=s.reasoning,
                              json_mode=True, deadline=deadline)
        _add_usage(usage, r.usage)
        try:
            data = json.loads(r.text)
        except json.JSONDecodeError as e:
            raise make_error("JSON_INVALID", f"{e}: {r.text[:200]}")
        return validate_verdict(data, claim, evidence, notes, usage, r.model)

    # ------------------------------------------------------------------ 4. remember
    def remember_cached(self, p: Prepared, answer: str):
        """A cache hit is still part of the conversation."""
        self.memory.add_turn(p.text, answer)

    def finish(self, p: Prepared, answer: str, s: Settings, key: str, reply: dict):
        self.memory.add_turn(p.text if p.feature != "summarize" else f"[Asked to summarize] {p.text[:300]}", answer)
        if s.use_cache and answer and not reply.get("truncated"):
            self.cache.set(key, reply)
        if self.memory.needs_compression():
            self._compress_memory()

    def _compress_memory(self):
        old = self.memory.turns_to_compress()
        convo = "\n".join(f"{t['role']}: {t['content']}" for t in old)
        if self.memory.summary:
            convo = f"Earlier summary: {self.memory.summary}\n\n{convo}"
        try:
            r = self.llm.complete([{"role": "system", "content": prompts.MEMORY_COMPRESSOR},
                                   {"role": "user", "content": convo[:8000]}],
                                  self.llm.helper_model(), max_tokens=600, temperature=0,
                                  deadline=time.time() + 25)
            self.memory.apply_compression(r.text)
            self.log.info("Memory compressed: %d turns -> %d words", len(old), len(r.text.split()))
        except Exception as e:
            self.memory.apply_compression(self.memory.summary)   # still drop old turns to save tokens
            self.log.warning("Memory compression failed, old turns dropped: %s", e)


# ---------------------------------------------------------------------- helpers
FOLLOWUP = re.compile(r"\b(it|its|this|that|these|those|they|them|he|she|his|her|above|previous|earlier|again|"
                      r"more|continue|elaborate|shorter|longer|same|another|also|else|example|why)\b", re.I)


def is_followup(text: str) -> bool:
    return len(text.split()) <= 2 or bool(FOLLOWUP.search(text))


def _add_usage(total: dict, usage: dict):
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        total[k] += usage.get(k, 0)


def _context_for(url: str, text: str) -> str:
    """The sentence(s) of the search notes that mention this URL."""
    idx = text.find(url)
    return text[max(0, idx - 400): idx + 200] if idx >= 0 else ""


def split_text(text: str, max_chars: int) -> list[str]:
    """Split on paragraph, then sentence boundaries."""
    parts, current = [], ""
    for para in re.split(r"\n\s*\n", text):
        pieces = [para] if len(para) <= max_chars else re.split(r"(?<=[.!?])\s+", para)
        for piece in pieces:
            while len(piece) > max_chars:                       # one giant sentence
                parts.append(piece[:max_chars])
                piece = piece[max_chars:]
            if len(current) + len(piece) + 2 > max_chars and current:
                parts.append(current)
                current = ""
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        parts.append(current)
    return parts


def validate_verdict(data: dict, claim: str, evidence: list, notes: list, usage: dict, model: str) -> dict:
    """Never trust model JSON blindly: fix types, drop citations to sources that don't exist."""
    verdict = str(data.get("verdict", "UNVERIFIABLE")).upper().replace(" ", "_")
    if verdict not in VERDICTS:
        verdict = "UNVERIFIABLE"
    try:
        confidence = max(0, min(100, int(float(data.get("confidence", 0)))))
    except (TypeError, ValueError):
        confidence = 0
    cited = []
    for item in data.get("evidence") or []:
        try:
            idx = int(item.get("source")) - 1
        except (TypeError, ValueError, AttributeError):
            continue
        if 0 <= idx < len(evidence):
            src = evidence[idx]
            cited.append({"title": src["title"], "url": src["url"], "trusted": src.get("trusted", False),
                          "stance": str(item.get("stance", "context")).lower(),
                          "point": str(item.get("point", ""))[:400]})
    if not cited and verdict != "UNVERIFIABLE":
        notes.append("The verdict didn't cite specific sources, so confidence was lowered.")
        confidence = min(confidence, 40)
    return {"claim": str(data.get("claim") or claim)[:500], "verdict": verdict, "confidence": confidence,
            "summary": str(data.get("summary", ""))[:500], "explanation": str(data.get("explanation", ""))[:1500],
            "correction": str(data.get("correction", ""))[:500], "evidence": cited,
            "sources": [{"title": e["title"], "url": e["url"], "trusted": e.get("trusted", False)} for e in evidence],
            "notes": notes, "usage": usage, "model": model}


def fact_check_markdown(fc: dict) -> str:
    """Plain-text version of a fact-check, for memory and chat export."""
    icon, label, _ = VERDICTS[fc["verdict"]]
    out = f"{icon} **{label}** ({fc['confidence']}% confidence) — {fc['summary']}"
    if fc.get("correction"):
        out += f"\n\nMore accurate: {fc['correction']}"
    return out
