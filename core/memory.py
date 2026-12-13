"""Session memory: the user's name and the conversation. Lives only in st.session_state,
so it is forgotten when the browser tab is closed or the session ends."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import HISTORY_TOKEN_BUDGET, KEEP_RECENT_TURNS
from .llm import est_tokens

NAME_PATTERNS = [
    re.compile(r"\bmy name is\s+([A-Za-z][A-Za-z'\-]{1,30}(?:\s+[A-Za-z][A-Za-z'\-]{1,30})?)", re.I),
    re.compile(r"\bcall me\s+([A-Za-z][A-Za-z'\-]{1,30})", re.I),
    re.compile(r"\bname'?s\s+([A-Z][a-zA-Z'\-]{1,30})"),
    re.compile(r"\b(?i:i am|i'm|im|this is)\s+([A-Z][a-zA-Z'\-]{1,30})\b"),   # name needs a capital letter
]
# Words that follow "I am" but are not names
NOT_NAMES = {
    "a", "an", "the", "not", "so", "very", "just", "fine", "good", "ok", "okay", "here", "back", "sorry",
    "tired", "happy", "sad", "busy", "new", "trying", "looking", "working", "going", "using", "student",
    "engineer", "developer", "from", "in", "at", "confused", "sure", "done", "ready", "interested", "glad",
    "hungry", "bored", "stuck", "learning", "writing", "asking", "wondering", "thinking", "also", "still",
}
FORGET_NAME = re.compile(r"\b(forget|don't use|do not use|stop using)\s+my name\b", re.I)


def extract_name(text: str) -> str | None:
    for pattern in NAME_PATTERNS:
        m = pattern.search(text)
        if m:
            words = m.group(1).split()
            if words[0].lower() in NOT_NAMES:
                continue
            name = [words[0]]
            # keep a surname only if it is written with a capital letter ("Praveen Kodur", not "praveen and")
            if len(words) > 1 and words[1][0].isupper() and words[1].lower() not in NOT_NAMES | {"and", "i"}:
                name.append(words[1])
            return " ".join(w.capitalize() for w in name)
    return None


@dataclass
class SessionMemory:
    user_name: str | None = None
    turns: list[dict] = field(default_factory=list)    # {"role", "content"} pairs sent to the model
    summary: str = ""                                    # compressed older conversation

    def update_name(self, text: str) -> str | None:
        """Returns 'set:<name>', 'forgot' or None."""
        if FORGET_NAME.search(text):
            self.user_name = None
            return "forgot"
        name = extract_name(text)
        if name and name != self.user_name:
            self.user_name = name
            return f"set:{name}"
        return None

    def add_turn(self, user_text: str, answer: str):
        # Long pasted texts are stored shortened: the model needs the gist, not every word
        self.turns.append({"role": "user", "content": _shorten(user_text, 600)})
        self.turns.append({"role": "assistant", "content": _shorten(answer, 900)})

    def needs_compression(self) -> bool:
        return len(self.turns) > KEEP_RECENT_TURNS * 2 and \
            sum(est_tokens(t["content"]) for t in self.turns) > HISTORY_TOKEN_BUDGET

    def turns_to_compress(self) -> list[dict]:
        return self.turns[:-KEEP_RECENT_TURNS * 2]

    def apply_compression(self, new_summary: str):
        self.summary = new_summary.strip()
        self.turns = self.turns[-KEEP_RECENT_TURNS * 2:]

    def context_messages(self, include_history: bool = True) -> list[dict]:
        """Messages to put between the system prompt and the new user message."""
        msgs = []
        if include_history and self.summary:
            msgs.append({"role": "system", "content": f"Summary of the earlier conversation: {self.summary}"})
        if include_history:
            budget, picked = HISTORY_TOKEN_BUDGET, []
            for t in reversed(self.turns):               # newest first, until the budget is used
                cost = est_tokens(t["content"])
                if cost > budget:
                    break
                picked.append(t)
                budget -= cost
            msgs += list(reversed(picked))
        return msgs

    def persona_line(self) -> str:
        if self.user_name:
            return (f"The user's name is {self.user_name}. Use it naturally now and then (not in every reply). "
                    f"If asked, you know their name.")
        return "You don't know the user's name. If they ask, say they haven't told you yet."

    def clear(self):
        self.user_name, self.turns, self.summary = None, [], ""


def _shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 20] + " …[shortened]"
