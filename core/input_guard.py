"""Input checks: empty, gibberish, too long, typos, vague prompts.

Cheap local checks run first. The (small) AI prompt-fixer is only called when they find a problem,
so clean prompts cost no extra tokens.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from .config import MAX_INPUT_CHARS
from .errors import make_error

try:
    from spellchecker import SpellChecker
    _SPELL = SpellChecker(distance=1)
except Exception:  # library missing: typo check is skipped, the app still works
    _SPELL = None

GREETINGS = {"hi", "hello", "hey", "thanks", "thank you", "good morning", "good evening", "bye", "ok", "okay"}
VAGUE = {"help", "tell me", "explain", "info", "something", "anything", "write", "summarize", "summarise",
         "what", "why", "how", "this", "that", "it", "more", "continue", "?", "pls", "plz", "please"}
WORD = re.compile(r"[A-Za-z][A-Za-z']+")
# Collapse "soooo" -> "soo" (keeps real double letters)
REPEATS = re.compile(r"(.)\1{2,}")


@dataclass
class GuardResult:
    text: str                                    # cleaned text
    notices: list[str] = field(default_factory=list)
    typo_words: list[str] = field(default_factory=list)
    vague: bool = False
    truncated: bool = False

    @property
    def needs_fix(self) -> bool:
        return bool(self.typo_words) or self.vague


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("\x00", "")
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")  # strip control chars
    text = REPEATS.sub(r"\1\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def looks_like_gibberish(text: str) -> bool:
    letters = sum(ch.isalpha() for ch in text)
    if letters == 0 and not any(ch.isdigit() for ch in text):
        return True                                       # only symbols, e.g. "!!!!" or "???"
    if len(text) >= 4 and letters / max(1, len(text)) < 0.3 and not any(ch.isdigit() for ch in text):
        return True
    words = WORD.findall(text.lower())
    if not words:          # e.g. Tamil or Hindi script: letters exist but aren't Latin, so that's fine
        return letters < 2 and not any(ch.isdigit() for ch in text)
    no_vowel = [w for w in words if len(w) >= 4 and not re.search(r"[aeiouy]", w)]
    mash = [w for w in words if re.search(r"(asdf|qwer|zxcv|hjkl|sdfg|jkl;)", w)]
    return (len(no_vowel) + len(mash)) / len(words) > 0.5


def find_typos(text: str) -> list[str]:
    if _SPELL is None:
        return []
    # Skip names (Capitalised), acronyms and short words (groq, ppe...). A word only counts as a typo if the
    # dictionary has a close correction for it, so domain terms (rollout, LangGraph, kubernetes) are left alone.
    candidates = [w for w in WORD.findall(text) if len(w) >= 5 and w.islower()]
    if not candidates:
        return []
    typos = []
    for w in sorted(_SPELL.unknown(candidates)):
        fix = _SPELL.correction(w)
        if fix and fix != w:
            typos.append(w)
    return typos[:12]


def check(text: str, feature: str) -> GuardResult:
    """Raises AppError for unusable input, otherwise returns cleaned text + flags."""
    if text is None or not text.strip():
        raise make_error("INPUT_EMPTY")
    cleaned = clean(text)
    if not cleaned:
        raise make_error("INPUT_EMPTY")
    if looks_like_gibberish(cleaned):
        raise make_error("INPUT_GIBBERISH")

    result = GuardResult(text=cleaned)
    if len(cleaned) > MAX_INPUT_CHARS:
        result.text = cleaned[:MAX_INPUT_CHARS]
        result.truncated = True
        result.notices.append(f"Your text was very long, so only the first {MAX_INPUT_CHARS:,} characters were used.")

    words = cleaned.split()
    lower = cleaned.lower().strip(" .!?")
    if feature == "summarize":
        # Text to summarise is never rewritten, but warn if there's nothing to summarise
        if len(words) < 25:
            result.notices.append("This text is quite short, so the summary may be almost as long as the text.")
        return result

    if lower in GREETINGS:
        return result
    if lower in VAGUE or (len(words) <= 2 and feature in ("create", "factcheck")):
        result.vague = True
    # Typo check only on short prompts (long pasted text is the user's content, not an instruction)
    if len(words) <= 60:
        typos = find_typos(cleaned)
        if len(typos) >= 2 or (typos and len(words) <= 4):
            result.typo_words = typos
    return result
