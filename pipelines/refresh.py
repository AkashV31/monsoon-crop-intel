"""Weekly refresh: ``python -m pipelines.refresh [--retrain auto|always|never] [--skip-download] [--fail-on-alert]``.

1. Snapshot what the warehouse covers (newest rain day, CPI month, crop year, row counts).
2. Re-download the sources that change (``refresh.force_download``) plus the rolling Open-Meteo window.
   A failed download is logged and the previous file is kept: a source outage never wipes data.
3. Back up the warehouse, rebuild raw -> clean -> analytics with data-quality checks.
   If a check with severity "error" fails, the backup is restored and the refresh stops.
4. Compare coverage before/after. Retrain (Phase 3 + Phase 4 with the saved tuning) only when a new
   crop year or monsoon season arrived (``--retrain auto``), so a quiet week costs minutes, not half an hour.
5. Run monitoring, logging next-season forecasts *before* their actuals exist so live error can be
   measured honestly later. Append one line to data/monitoring/refresh_history.jsonl.

Exit codes: 0 refreshed (monitoring may still warn), 1 refresh failed and was rolled back,
3 refreshed but monitoring raised an alert and --fail-on-alert was given.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from common.config import PROJECT_ROOT, get_settings, path
from common.logging_setup import setup_logging

log = logging.getLogger("pipelines.refresh")

COVERAGE_SQL = {
    "rain_daily_max_date": "SELECT CAST(MAX(date) AS VARCHAR) FROM clean.rain_state_daily",
    "monsoon_max_year": "SELECT MAX(year) FROM analytics.state_monsoon_rain",
    "cpi_max_date": "SELECT CAST(MAX(date) AS VARCHAR) FROM clean.cpi_state_monthly",
    "crop_max_year": "SELECT MAX(crop_year) FROM analytics.state_crop_year",
    "crop_rows": "SELECT COUNT(*) FROM clean.crop_production",
    "rain_daily_rows": "SELECT COUNT(*) FROM clean.rain_state_daily",
    "cpi_rows": "SELECT COUNT(*) FROM clean.cpi_state_monthly",
    "weather_max_date": "SELECT CAST(MAX(date) AS VARCHAR) FROM clean.weather_recent",
}


def coverage() -> dict[str, Any]:
    """What the warehouse currently holds (empty dict if there is no warehouse yet)."""
    if not path("warehouse").exists():
        return {}
    con = duckdb.connect(str(path("warehouse")), read_only=True)
    out = {}
    try:
        for key, sql in COVERAGE_SQL.items():
            try:
                v = con.execute(sql).fetchone()[0]
                out[key] = int(v) if isinstance(v, int | float) and v is not None else v
            except duckdb.Error as e:   # table missing on a first run: coverage unknown, not fatal
                log.warning("Coverage query %s failed: %s", key, e)
                out[key] = None
    finally:
        con.close()
    return out


def needs_retrain(before: dict, after: dict, mode: str) -> tuple[bool, str]:
    """Decide whether models must be retrained after a refresh."""
    if mode == "always":
        return True, "forced (--retrain always)"
    if mode == "never":
        return False, "disabled (--retrain never)"
    for key, what in (("crop_max_year", "new crop year"), ("monsoon_max_year", "new monsoon season")):
        b, a = before.get(key), after.get(key)
        if a is not None and (b is None or a > b):
            return True, f"{what}: {b} -> {a}"
    return False, "no new crop year or monsoon season"


def data_version(cov: dict) -> str:
    """Short hash of the data coverage, so forecasts can be tied to the data they used."""
    return hashlib.sha256(json.dumps(cov, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _retry(fn: Callable[[], Any], what: str, attempts: int = 3, wait_s: float = 5.0) -> Any:
    """The API opens short read-only connections; a writer can collide with one. Retry briefly."""
    for i in range(1, attempts + 1):
        try:
            return fn()
        except duckdb.IOException as e:
            if i == attempts:
                raise
            log.warning("%s: warehouse busy (%s); retry %d/%d in %.0fs", what, e, i, attempts - 1, wait_s)
            time.sleep(wait_s)
    raise AssertionError("unreachable")


def backup_warehouse(keep: int) -> Path | None:
    """Copy the warehouse to the backups folder (keeping the newest `keep`); None if there is none yet."""
    db = path("warehouse")
    if not db.exists():
        return None
    bdir = PROJECT_ROOT / get_settings()["monitoring"]["dir"] / "backups"
    bdir.mkdir(parents=True, exist_ok=True)
    dest = bdir / f"warehouse_{datetime.now(UTC):%Y%m%dT%H%M%S}.duckdb"
    shutil.copy2(db, dest)
    for old in sorted(bdir.glob("warehouse_*.duckdb"))[:-keep]:
        old.unlink()
    log.info("Warehouse backed up to %s", dest.name)
    return dest


def restore_warehouse(backup: Path | None) -> None:
    """Put a backup back in place after a failed rebuild."""
    if backup is not None and backup.exists():
        shutil.copy2(backup, path("warehouse"))
        log.warning("Warehouse restored from %s", backup.name)


def download(force_sources: list[str], skip: bool) -> dict[str, str]:
    """Run each ingestion step independently; a failure keeps the previous raw file."""
    from ingestion import sources

    steps = {"crop_apy": sources.ingest_crop_apy, "imd_state_daily": sources.ingest_imd_state_daily,
             "cpi_mospi": sources.ingest_cpi_mospi, "open_meteo": sources.ingest_open_meteo}
    status = {}
    for name, fn in steps.items():
        if skip:
            status[name] = "skipped"
            continue
        try:
            fn(force=name in force_sources or name == "open_meteo")
            status[name] = "ok"
        except Exception as e:  # network / API outages must not abort the refresh
            log.error("Download of %s failed, keeping previous file: %s", name, e)
            status[name] = f"failed: {type(e).__name__}"
    return status


def retrain() -> list[str]:
    """Phase 3 and Phase 4 (saved tuning) in subprocesses, so each gets a clean interpreter."""
    steps = [["-m", "models.run_phase3"], ["-m", "models.run_phase4", "--reuse-tuning"]]
    done = []
    for args in steps:
        log.info("Retraining: python %s", " ".join(args))
        subprocess.run([sys.executable, *args], cwd=PROJECT_ROOT, check=True)
        done.append(args[1])
    return done


def run(retrain_mode: str | None = None, skip_download: bool = False) -> dict[str, Any]:
    """Download, rebuild (rolling back on failure), retrain if needed, then monitor. Returns the history record."""
    from pipelines import run_pipeline

    s = get_settings()
    rcfg, mdir = s["refresh"], PROJECT_ROOT / s["monitoring"]["dir"]
    mdir.mkdir(parents=True, exist_ok=True)
    lock = mdir / "refresh.lock"
    if lock.exists():
        raise RuntimeError(f"Another refresh seems to be running ({lock} exists). Delete it if it is stale.")
    lock.write_text(str(os.getpid()))
    record: dict[str, Any] = {"started_at": datetime.now(UTC).isoformat(timespec="seconds"), "status": "failed"}
    try:
        record["before"] = coverage()
        record["downloads"] = download(rcfg["force_download"], skip_download)
        backup = backup_warehouse(rcfg["keep_backups"])
        try:
            code = _retry(run_pipeline.main, "pipeline")
        except Exception as e:
            log.exception("Pipeline crashed; restoring the previous warehouse")
            restore_warehouse(backup)
            record["error"] = f"pipeline crashed: {e}"
            raise
        if code != 0:
            log.error("Data-quality checks failed (exit %d); restoring the previous warehouse", code)
            restore_warehouse(backup)
            record["error"] = "data-quality errors; previous warehouse restored"
            return record
        record["after"] = coverage()
        record["changes"] = {k: [record["before"].get(k), v] for k, v in record["after"].items()
                             if record["before"].get(k) != v}
        do_retrain, why = needs_retrain(record["before"], record["after"], retrain_mode or rcfg["retrain"])
        record["retrain"] = {"ran": do_retrain, "reason": why}
        if do_retrain:
            record["retrain"]["steps"] = retrain()

        from monitoring.run_monitoring import run as run_monitoring

        version = data_version(record["after"])
        summary = run_monitoring(log_new_forecasts=True, data_version=version)
        record.update(status="ok", data_version=version, monitoring=summary["status"],
                      monitoring_sections=summary["sections"], forecasts_logged=summary["forecasts_logged_now"])
        return record
    finally:
        record["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        with (mdir / "refresh_history.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
        lock.unlink(missing_ok=True)


def main() -> int:
    """CLI entry point. Exit 0 ok, 1 refresh failed (rolled back), 3 monitoring alert with --fail-on-alert."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--retrain", choices=["auto", "always", "never"], default=None,
                        help="override refresh.retrain from settings.yaml")
    parser.add_argument("--skip-download", action="store_true", help="rebuild from the raw files already on disk")
    parser.add_argument("--fail-on-alert", action="store_true", help="exit 3 if monitoring raises an alert")
    args = parser.parse_args()
    setup_logging()
    rec = run(args.retrain, args.skip_download)
    log.info("Refresh %s | changes: %s | retrain: %s | monitoring: %s", rec["status"], rec.get("changes"),
             rec.get("retrain"), rec.get("monitoring"))
    if rec["status"] != "ok":
        return 1
    return 3 if args.fail_on_alert and rec.get("monitoring") == "alert" else 0


if __name__ == "__main__":
    sys.exit(main())
