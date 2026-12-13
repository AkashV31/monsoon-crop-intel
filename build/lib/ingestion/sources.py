"""One ingestion function per data source. Each lands raw files in data/raw.

Raw files are never edited; all fixes happen in ``pipelines/cleaning``.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from common.config import PROJECT_ROOT, get_settings, raw_dir
from ingestion.base import download_file, http_get, record_provenance

log = logging.getLogger(__name__)


def _src(key: str) -> dict:
    return get_settings()["sources"][key]


def ingest_crop_apy(force: bool = False) -> Path:
    """Download the DES district-level crop area/production/yield CSV."""
    cfg = _src("crop_apy")
    return download_file(cfg["url"], raw_dir("crop_apy") / cfg["filename"], force=force)


def ingest_imd_state_daily(force: bool = False) -> Path:
    """Download the IMD daily state-level rainfall CSV (2009-2024)."""
    cfg = _src("imd_state_daily")
    return download_file(cfg["url"], raw_dir("imd_state_daily") / cfg["filename"], force=force)


def locate_imd_subdivision() -> Path | None:
    """Find the manually downloaded IMD sub-divisional rainfall CSV.

    data.gov.in requires a human to fill a short form, so this source is not
    downloaded automatically. Returns None (with instructions) if missing.
    """
    cfg = _src("imd_subdivision")
    files = sorted(raw_dir("imd_subdivision").glob(cfg["glob"]))
    if not files:
        log.warning(
            "IMD sub-divisional rainfall CSV not found in %s. Download it manually from %s "
            "and place the CSV there. Continuing with the UNCALIBRATED daily series only "
            "(no rainfall before 2009; all rainfall rows flagged low_confidence).",
            raw_dir("imd_subdivision"), cfg["page_url"],
        )
        return None
    if len(files) > 1:
        log.warning("Multiple CSVs in %s; using %s", raw_dir("imd_subdivision"), files[-1].name)
    return files[-1]


def ingest_cpi_mospi(force: bool = False) -> Path:
    """Page through the MoSPI CPI API and save the General Index rows to CSV."""
    cfg = _src("cpi_mospi")
    dest = raw_dir("cpi_mospi") / cfg["filename"]
    if dest.exists() and not force:
        log.info("Already present, skipping download: %s", dest.name)
        return dest
    frames: list[pd.DataFrame] = []
    page = 1
    while True:
        params = {"Format": "JSON", "limit": cfg["page_size"], "page": page, **cfg["query_params"]}
        payload = http_get(cfg["url"], params=params).json()
        rows = payload.get("data") or []
        frames.append(pd.DataFrame(rows))
        total_pages = payload.get("meta_data", {}).get("totalPages", page)
        log.info("CPI page %d/%d (%d rows)", page, total_pages, len(rows))
        if page >= total_pages or not rows:
            break
        page += 1
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(dest, index=False)
    record_provenance(dest, cfg["url"])
    return dest


def ingest_open_meteo(force: bool = True) -> Path:
    """Fetch recent daily weather for one representative point per state.

    Used by the weekly refresh. ``force`` defaults to True because this is
    a rolling window that should be refreshed every run.
    """
    cfg = _src("open_meteo")
    dest = raw_dir("open_meteo") / cfg["filename"]
    if dest.exists() and not force:
        return dest
    points = pd.read_csv(PROJECT_ROOT / cfg["locations_file"])
    # The archive API lags real time by a few days; stop a week back to be safe.
    end = date.today() - timedelta(days=7)
    start = end - timedelta(days=cfg["lookback_days"])
    frames = []
    for row in points.itertuples(index=False):
        params = {
            "latitude": row.latitude, "longitude": row.longitude,
            "start_date": start.isoformat(), "end_date": end.isoformat(),
            "daily": ",".join(cfg["daily_vars"]), "timezone": "Asia/Kolkata",
        }
        daily = http_get(cfg["url"], params=params).json()["daily"]
        frame = pd.DataFrame(daily).rename(columns={"time": "date"})
        frame.insert(0, "state", row.state)
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(dest, index=False)
    record_provenance(dest, cfg["url"])
    log.info("Open-Meteo: %d rows for %d states (%s to %s)", len(df), len(points), start, end)
    return dest
