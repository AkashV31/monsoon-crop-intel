"""Configuration loading.

All settings come from ``config/settings.yaml``; secrets come from ``.env``.
Paths in the YAML are relative to the project root and are resolved here,
so the rest of the code never builds paths by hand.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG_PATH: Path = PROJECT_ROOT / "config" / "settings.yaml"


@lru_cache(maxsize=1)
def get_settings() -> dict[str, Any]:
    """Load settings.yaml once (cached) and load .env into the environment."""
    load_dotenv(PROJECT_ROOT / ".env")
    with CONFIG_PATH.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def path(key: str) -> Path:
    """Return an absolute path for a key under ``paths:`` in settings.yaml."""
    return PROJECT_ROOT / get_settings()["paths"][key]


def raw_dir(source: str) -> Path:
    """Return (and create) the raw-data folder for a given source key."""
    folder = path("raw_dir") / get_settings()["sources"][source]["raw_subdir"]
    folder.mkdir(parents=True, exist_ok=True)
    return folder
