"""Evidence gathering for fact-checking: Wikipedia (free, no key) + Groq browser search."""

from __future__ import annotations

import re
import threading
import time
from urllib.parse import urlparse

import requests

from .config import SOURCE_TIMEOUT, TRUSTED_DOMAINS

WIKI_API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "NovaAIAssistant/2.0 (Streamlit educational app; contact: github)"}
VERDICTS = {
    "TRUE": ("✅", "True", "#16a34a"),
    "MOSTLY_TRUE": ("🟢", "Mostly true", "#22c55e"),
    "PARTLY_TRUE": ("🟡", "Partly true", "#eab308"),
    "MISLEADING": ("🟠", "Misleading", "#f97316"),
    "FALSE": ("❌", "False", "#dc2626"),
    "UNVERIFIABLE": ("❔", "Unverifiable", "#64748b"),
}

# Small shared cache for public Wikipedia lookups (safe to share between users: public data only)
_WIKI_CACHE: dict[str, tuple[float, list]] = {}
_LOCK = threading.Lock()
_TTL = 6 * 3600


def is_trusted(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    return any(host.endswith(d) if d.startswith(".") else (host == d or host.endswith("." + d))
               for d in TRUSTED_DOMAINS)


def search_query(claim: str) -> str:
    q = re.sub(r"[^\w\s°%.-]", " ", claim)
    q = re.sub(r"\b(is|are|was|were|the|a|an|that|it|true|really|actually|do|does)\b", " ", q, flags=re.I)
    return " ".join(q.split()[:12]) or claim[:100]


def wikipedia_evidence(claim: str, limit: int = 3, log=None) -> list[dict]:
    """Search Wikipedia and return intro extracts with URLs. Never raises: returns [] on any problem."""
    query = search_query(claim)
    key = query.lower()
    with _LOCK:
        hit = _WIKI_CACHE.get(key)
        if hit and time.time() - hit[0] < _TTL:
            return hit[1]
    params = {"action": "query", "format": "json", "generator": "search", "gsrsearch": query,
              "gsrlimit": limit, "prop": "extracts|info", "exintro": 1, "explaintext": 1,
              "exsentences": 6, "inprop": "url", "redirects": 1}
    try:
        r = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=SOURCE_TIMEOUT)
        r.raise_for_status()
        pages = (r.json().get("query") or {}).get("pages") or {}
        results = sorted(pages.values(), key=lambda p: p.get("index", 99))
        evidence = [{"title": f"Wikipedia: {p.get('title', '')}", "url": p.get("fullurl", ""),
                     "content": (p.get("extract") or "")[:1200], "origin": "wikipedia"}
                    for p in results if p.get("extract")]
        with _LOCK:
            _WIKI_CACHE[key] = (time.time(), evidence)
        if log:
            log.info("Wikipedia: %d results for %r", len(evidence), query)
        return evidence
    except Exception as e:  # network down, blocked, bad JSON... fact-check continues without it
        if log:
            log.warning("Wikipedia lookup failed: %s", e)
        return []


def wikipedia_reachable() -> bool:
    try:
        r = requests.get(WIKI_API, params={"action": "query", "meta": "siteinfo", "format": "json"},
                         headers=HEADERS, timeout=5)
        return r.ok
    except Exception:
        return False


def format_evidence(items: list[dict], max_chars: int = 5000) -> str:
    """Numbered evidence list for the verdict prompt, trimmed to save tokens."""
    lines, used = [], 0
    for i, item in enumerate(items, 1):
        block = f"[{i}] {item['title']} ({item['url']})\n{item['content'][:900]}"
        if used + len(block) > max_chars:
            break
        lines.append(block)
        used += len(block)
    return "\n\n".join(lines) or "(no evidence found)"
