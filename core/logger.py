"""Logging: to the console (visible in Streamlit Cloud logs) and to an in-app log viewer."""

import logging
import sys
from collections import deque

from .errors import redact

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


class RedactingFormatter(logging.Formatter):
    def format(self, record):
        return redact(super().format(record))


class MemoryHandler(logging.Handler):
    """Keeps the last N log lines for one user session, shown in the Debug panel."""

    def __init__(self, capacity: int = 300):
        super().__init__()
        self.records: deque[str] = deque(maxlen=capacity)
        self.setFormatter(RedactingFormatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S"))

    def emit(self, record):
        try:
            self.records.append(self.format(record))
        except Exception:  # logging must never crash the app
            pass


def get_logger(session_id: str, memory_handler: MemoryHandler) -> logging.Logger:
    """One logger per session, so users never see each other's logs."""
    root = logging.getLogger("nova")
    if not root.handlers:
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(RedactingFormatter(LOG_FORMAT))
        root.addHandler(console)
        root.setLevel(logging.INFO)

    log = logging.getLogger(f"nova.{session_id}")
    log.setLevel(logging.DEBUG)
    if memory_handler not in log.handlers:
        log.handlers = [h for h in log.handlers if not isinstance(h, MemoryHandler)]
        log.addHandler(memory_handler)
    return log
