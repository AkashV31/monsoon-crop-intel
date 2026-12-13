"""One logging setup for the whole project: console + rotating file."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from common.config import path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_MAX_BYTES = 5_000_000
_BACKUPS = 3


def setup_logging(level: int = logging.INFO) -> None:
    """Configure the root logger once. Safe to call multiple times."""
    root = logging.getLogger()
    if root.handlers:
        return
    root.setLevel(level)
    log_file = path("app_log")
    log_file.parent.mkdir(parents=True, exist_ok=True)

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(_FORMAT))
    file_handler = RotatingFileHandler(
        log_file, maxBytes=_MAX_BYTES, backupCount=_BACKUPS, encoding="utf-8"
    )
    file_handler.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(console)
    root.addHandler(file_handler)
