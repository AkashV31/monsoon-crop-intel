"""Shared download helpers: retries, atomic writes and a provenance manifest.

Every file landed in ``data/raw`` gets a line in ``data/raw/manifest.csv``
recording its source URL, download time, size and SHA-256, so any analysis
can be traced back to exactly which bytes it used.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from common.config import get_settings, path

log = logging.getLogger(__name__)
_CHUNK = 1 << 20  # 1 MiB streaming chunks


def _http_cfg() -> dict[str, Any]:
    return get_settings()["http"]


def sha256_of(file: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with file.open("rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def http_get(url: str, params: dict[str, Any] | None = None, stream: bool = False) -> requests.Response:
    """GET with retries and linear back-off. Raises after the final attempt."""
    cfg = _http_cfg()
    headers = {"User-Agent": cfg["user_agent"]}
    last_error: Exception | None = None
    for attempt in range(1, cfg["max_retries"] + 1):
        try:
            resp = requests.get(
                url, params=params, headers=headers, timeout=cfg["timeout_seconds"], stream=stream
            )
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_error = exc
            status = getattr(exc.response, "status_code", None)
            # 4xx (except 429 rate-limit) means our request is wrong: retrying won't help.
            if status is not None and 400 <= status < 500 and status != 429:
                body = exc.response.text[:300]
                log.error("GET %s returned HTTP %s (not retried): %s", url, status, body)
                raise RuntimeError(f"HTTP {status} for {url}: {body}") from exc
            log.warning("GET %s failed (attempt %d/%d): %s", url, attempt, cfg["max_retries"], exc)
            time.sleep(cfg["backoff_seconds"] * attempt)
    log.error("GET %s failed after %d attempts: %s", url, cfg["max_retries"], last_error)
    raise RuntimeError(f"Download failed after retries: {url}") from last_error


def download_file(url: str, dest: Path, force: bool = False) -> Path:
    """Stream a URL to ``dest`` atomically (via a .part file). Skips if present."""
    if dest.exists() and not force:
        log.info("Already present, skipping download: %s", dest.name)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("Downloading %s -> %s", url, dest)
    with http_get(url, stream=True) as resp, tmp.open("wb") as fh:
        for chunk in resp.iter_content(_CHUNK):
            fh.write(chunk)
    tmp.replace(dest)
    record_provenance(dest, url)
    return dest


def record_provenance(file: Path, source: str) -> None:
    """Append a provenance line for ``file`` to data/raw/manifest.csv."""
    manifest = path("raw_dir") / "manifest.csv"
    is_new = not manifest.exists()
    with manifest.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if is_new:
            writer.writerow(["file", "source", "downloaded_utc", "bytes", "sha256"])
        writer.writerow([
            file.relative_to(path("raw_dir")).as_posix(),
            source,
            datetime.now(UTC).isoformat(timespec="seconds"),
            file.stat().st_size,
            sha256_of(file),
        ])
