"""All settings and constants in one place."""

from dataclasses import dataclass

APP_NAME = "Nova AI Assistant"
APP_VERSION = "2.0.0"

# Preferred models, best first. The real list comes from Groq after the key is verified.
PREFERRED_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.6-27b",
]
# Small, fast model for helper jobs (fixing prompts, compressing memory, structuring verdicts)
HELPER_MODEL = "openai/gpt-oss-20b"
# Only these models have Groq's built-in browser_search tool
WEB_SEARCH_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
# Groq models that are not chat models
NON_CHAT_MARKERS = ("whisper", "tts", "guard", "orpheus", "playai", "distil", "safeguard", "allam")

# ---------- Limits ----------
MAX_INPUT_CHARS = 60_000           # hard cap on pasted text
CHUNK_TOKENS = 3_000               # long texts are summarised in chunks of this size
LONG_TEXT_TOKENS = 6_000           # above this, use chunked (map-reduce) summarising
HISTORY_TOKEN_BUDGET = 1_500       # recent conversation sent with each request
KEEP_RECENT_TURNS = 3              # user+assistant pairs kept word for word
REASONING_OVERHEAD = {"low": 400, "medium": 1_200, "high": 3_000}  # extra tokens reasoning models need

# ---------- Timeouts (seconds) ----------
REQUEST_TIMEOUT = 30               # one API call
TOTAL_DEADLINE = 90                # one user request, all retries included
SOURCE_TIMEOUT = 8                 # Wikipedia lookups
MAX_RETRIES = 2                    # retries per model for temporary errors

# ---------- Cache ----------
CACHE_MAX_ITEMS = 200
CACHE_TTL_SECONDS = 60 * 60

LENGTHS = {"Short": 120, "Medium": 300, "Long": 650}   # target words
TONES = ["Professional", "Friendly", "Academic", "Persuasive", "Simple (ELI5)", "Creative"]
SUMMARY_STYLES = ["Bullet points", "One paragraph", "TL;DR (1 line)", "Key takeaways + action items"]

# Sources treated as trusted for fact-checking
TRUSTED_DOMAINS = (
    "wikipedia.org", "britannica.com", "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk",
    "nature.com", "science.org", "who.int", "un.org", "worldbank.org", "imf.org", "nih.gov",
    "cdc.gov", "nasa.gov", "noaa.gov", ".gov", ".edu", ".ac.uk", "gov.in", "nic.in",
    "snopes.com", "factcheck.org", "politifact.com", "fullfact.org", "nytimes.com",
    "theguardian.com", "economist.com", "ft.com", "pib.gov.in", "rbi.org.in", "isro.gov.in",
)


@dataclass
class Settings:
    """What the user picked in the sidebar."""
    model: str = PREFERRED_MODELS[0]
    reasoning: str = "low"          # low = fewest tokens
    length: str = "Long"            # default: detailed answers
    temperature: float = 0.5
    tone: str = TONES[0]            # Professional
    summary_style: str = SUMMARY_STYLES[0]
    auto_fix: bool = True           # fix typos / vague prompts
    use_cache: bool = True
    web_search: bool = True         # Groq browser_search for fact-checking
    stream: bool = True
    debug: bool = False
    structured: bool = True         # headings, sub-headings, bullets, tables
    auto_charts: bool = True        # draw charts from numeric tables
    diagrams: bool = True           # allow Mermaid diagrams
    request_timeout: int = REQUEST_TIMEOUT
