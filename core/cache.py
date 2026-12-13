"""Response cache: identical requests are answered instantly and use zero tokens.

The cache lives inside the user's session, so one user's answers are never shown to another user.
"""

import hashlib
import json
import time
from collections import OrderedDict

from .config import CACHE_MAX_ITEMS, CACHE_TTL_SECONDS


def normalize(text: str) -> str:
    """'  What is  AI? ' and 'what is ai?' should hit the same cache entry."""
    return " ".join(text.lower().split())


def make_key(**parts) -> str:
    raw = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


class ResponseCache:
    def __init__(self, max_items: int = CACHE_MAX_ITEMS, ttl: int = CACHE_TTL_SECONDS):
        self.max_items, self.ttl = max_items, ttl
        self._data: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self.hits = self.misses = 0
        self.tokens_saved = 0

    def get(self, key: str):
        item = self._data.get(key)
        if item is None:
            self.misses += 1
            return None
        stored_at, value = item
        if time.time() - stored_at > self.ttl:           # expired
            del self._data[key]
            self.misses += 1
            return None
        self._data.move_to_end(key)                        # mark as recently used
        self.hits += 1
        self.tokens_saved += value.get("usage", {}).get("total_tokens", 0)
        return value

    def set(self, key: str, value: dict):
        self._data[key] = (time.time(), value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_items:            # drop least recently used
            self._data.popitem(last=False)

    def clear(self):
        self._data.clear()

    def __len__(self):
        return len(self._data)
