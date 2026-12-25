"""One logging setup for the whole project: console + rotating file."""

from __future__ import annotations

import logging
import threading
from logging.handlers import RotatingFileHandler

from common.config import path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_MAX_BYTES = 5_000_000
_BACKUPS = 3
_LOCK = threading.Lock()   # Streamlit runs each browser session in its own thread


def setup_logging(level: int = logging.INFO) -> None:
    """Configure the root logger once. Safe to call multiple times."""
    root = logging.getLogger()
    # Without the lock, two threads can both see "no handlers" and every line is then logged twice.
    with _LOCK:
        if root.handlers:
            return
        root.setLevel(level)
        log_file = path("app_log")
        log_file.parent.mkdir(parents=True, exist_ok=True)
        formatter = logging.Formatter(_FORMAT)
        for handler in (logging.StreamHandler(),
                        RotatingFileHandler(log_file, maxBytes=_MAX_BYTES, backupCount=_BACKUPS, encoding="utf-8")):
            handler.setFormatter(formatter)
            root.addHandler(handler)
