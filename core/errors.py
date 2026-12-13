"""Error detector: turns every possible failure into a clear, friendly AppError."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

try:
    import groq
except ImportError:  # pragma: no cover
    groq = None


@dataclass
class AppError(Exception):
    code: str
    title: str
    message: str
    hint: str = ""
    retryable: bool = False        # worth trying again with the same model
    try_next_model: bool = False   # worth trying another model
    details: str = ""              # technical text, shown only in the details box
    retry_after: float | None = None
    icon: str = "⚠️"
    extra: dict = field(default_factory=dict)

    def __str__(self):
        return f"[{self.code}] {self.title}: {self.message}"


# code -> (icon, title, message, hint, retryable, try_next_model)
CATALOG = {
    "MISSING_KEY": ("🔑", "API key needed", "Enter your Groq API key in the sidebar and click Connect.",
                    "Get a free key at console.groq.com/keys.", False, False),
    "KEY_FORMAT": ("🔑", "That doesn't look like a Groq key", "Groq keys start with 'gsk_'.",
                   "Copy the full key from console.groq.com/keys.", False, False),
    "AUTH_INVALID": ("🔒", "API key rejected", "Groq did not accept this API key.",
                     "Check for missing characters, or create a new key at console.groq.com/keys.", False, False),
    "PERMISSION": ("⛔", "No permission", "Your key or organisation is not allowed to use this resource.",
                   "Check your Groq organisation settings, or pick another model.", False, True),
    "MODEL_NOT_FOUND": ("🧩", "Model not available", "This model does not exist or was retired by Groq.",
                        "Pick another model in the sidebar.", False, True),
    "RATE_LIMIT": ("⏳", "Rate limit reached", "Too many requests or tokens in a short time.",
                   "Wait a few seconds, use a smaller model, or choose a shorter answer length.", True, True),
    "QUOTA_DAILY": ("📅", "Daily limit reached", "Your key has used today's token or request allowance for this model.",
                    "Switch to another model, or upgrade your Groq plan.", False, True),
    "CONTEXT_TOO_LONG": ("📏", "Text too long for the model", "The request is bigger than the model's context window.",
                         "Shorten the text or clear the conversation.", False, True),
    "BAD_REQUEST": ("🧾", "Request not accepted", "Groq could not process this request.",
                    "Try rephrasing, or turn on Debug mode to see details.", False, True),
    "JSON_INVALID": ("🧾", "Model returned malformed data", "The model's structured reply could not be read.",
                     "Try again; a different model often fixes this.", True, True),
    "CONTENT_FILTER": ("🛡️", "Request blocked", "The model declined this request because of content policy.",
                       "Rephrase your request.", False, False),
    "TIMEOUT": ("⌛", "Request timed out", "The model took too long to answer.",
                "Try again, choose a shorter answer, or raise the timeout in Advanced settings.", True, True),
    "DEADLINE": ("⌛", "Gave up after several tries", "The request did not finish in time, even with retries.",
                 "Try again in a moment.", False, False),
    "CONNECTION": ("🌐", "Can't reach Groq", "Network problem between this app and Groq.",
                   "Check your internet connection and try again.", True, False),
    "SERVER": ("🛠️", "Groq service problem", "Groq returned a server error or is overloaded.",
               "This is temporary. Retrying or switching model usually works.", True, True),
    "EMPTY_RESPONSE": ("🫙", "Empty answer", "The model returned no text.",
                       "Raise the answer length or lower reasoning depth, then retry.", True, True),
    "STREAM_BROKEN": ("✂️", "Answer cut off", "The connection dropped while the answer was being written.",
                      "Click Retry to get the full answer.", True, False),
    "SOURCE_UNAVAILABLE": ("📚", "Sources unavailable", "Could not reach the trusted sources for fact-checking.",
                           "The verdict may be less reliable. Try again later.", False, False),
    "INPUT_EMPTY": ("✏️", "Nothing to process", "Please type a question or paste some text.", "", False, False),
    "INPUT_GIBBERISH": ("🤔", "I couldn't understand that", "The input looks like random characters.",
                        "Try writing a full question or sentence.", False, False),
    "UNKNOWN": ("❗", "Something went wrong", "An unexpected error happened.",
                "Try again. If it keeps happening, turn on Debug mode and check the logs.", True, True),
}


def make_error(code: str, details: str = "", **overrides) -> AppError:
    icon, title, msg, hint, retry, nxt = CATALOG.get(code, CATALOG["UNKNOWN"])
    fields = dict(code=code, icon=icon, title=title, message=msg, hint=hint,
                  retryable=retry, try_next_model=nxt, details=redact(details))
    fields.update(overrides)
    return AppError(**fields)


KEY_PATTERN = re.compile(r"gsk_[A-Za-z0-9]{6,}")


def redact(text: str) -> str:
    """Never show or log a full API key."""
    return KEY_PATTERN.sub(lambda m: m.group(0)[:8] + "…", str(text or ""))


def _retry_after(exc) -> float | None:
    try:
        value = exc.response.headers.get("retry-after")
        return min(float(value), 30.0) if value else None
    except Exception:
        return None


def classify(exc: Exception) -> AppError:
    """Map any exception (Groq SDK, network, parsing...) to an AppError."""
    if isinstance(exc, AppError):
        return exc
    text = str(exc)
    low = text.lower()

    if groq is not None:
        if isinstance(exc, groq.APITimeoutError):          # must come before APIConnectionError
            return make_error("TIMEOUT", text)
        if isinstance(exc, groq.APIConnectionError):
            return make_error("CONNECTION", text)
        if isinstance(exc, groq.AuthenticationError):
            return make_error("AUTH_INVALID", text)
        if isinstance(exc, groq.PermissionDeniedError):
            return make_error("PERMISSION", text)
        if isinstance(exc, groq.NotFoundError):
            return make_error("MODEL_NOT_FOUND", text)
        if isinstance(exc, groq.RateLimitError):
            if "per day" in low or "tpd" in low or "rpd" in low:
                return make_error("QUOTA_DAILY", text)
            return make_error("RATE_LIMIT", text, retry_after=_retry_after(exc))
        if isinstance(exc, (groq.BadRequestError, groq.UnprocessableEntityError)):
            if "context" in low and ("length" in low or "window" in low) or "reduce the length" in low \
                    or "too large" in low:
                return make_error("CONTEXT_TOO_LONG", text)
            if "json_validate_failed" in low or "failed to generate json" in low:
                return make_error("JSON_INVALID", text)
            if "content" in low and ("policy" in low or "filter" in low or "moderation" in low):
                return make_error("CONTENT_FILTER", text)
            if "decommissioned" in low or "does not exist" in low or "model_not_found" in low:
                return make_error("MODEL_NOT_FOUND", text)
            return make_error("BAD_REQUEST", text, extra={"unsupported_param": _unsupported_param(low)})
        if isinstance(exc, groq.InternalServerError):
            return make_error("SERVER", text)
        if isinstance(exc, groq.APIStatusError):
            status = getattr(exc, "status_code", 0) or 0
            if status == 413:
                return make_error("CONTEXT_TOO_LONG", text)
            if status >= 500:
                return make_error("SERVER", text)
            return make_error("BAD_REQUEST", text)
        if isinstance(exc, groq.APIResponseValidationError):
            return make_error("SERVER", text)

    # Errors from other libraries (requests, json, httpx...) matched by name
    name = type(exc).__name__.lower()
    if "timeout" in name:
        return make_error("TIMEOUT", text)
    if "connection" in name or "network" in name:
        return make_error("CONNECTION", text)
    if "json" in name:
        return make_error("JSON_INVALID", text)
    return make_error("UNKNOWN", f"{type(exc).__name__}: {text}")


def _unsupported_param(low: str) -> str | None:
    """Detect 'parameter X is not supported for this model' so we can resend without it."""
    for p in ("reasoning_effort", "include_reasoning", "reasoning_format", "response_format", "tools", "tool_choice"):
        if p in low and ("support" in low or "unknown" in low or "unrecognized" in low or "invalid" in low):
            return p
    return None
