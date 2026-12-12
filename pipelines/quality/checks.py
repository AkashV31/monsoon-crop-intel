"""Data-quality checks run against the warehouse after every pipeline run.

Each check is a small SQL query returning a single number, compared with a
threshold from settings.yaml. ``error`` failures fail the pipeline;
``warn`` failures are reported but do not stop it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import duckdb
import pandas as pd

from common.config import get_settings

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one data-quality check."""

    check: str
    table: str
    severity: str
    observed: float
    threshold: str
    passed: bool


def _scalar(con: duckdb.DuckDBPyConnection, sql: str) -> float:
    value = con.execute(sql).fetchone()[0]
    return float(value) if value is not None else float("nan")


def table_exists(con: duckdb.DuckDBPyConnection, qualified: str) -> bool:
    """Return True if ``schema.table`` exists."""
    schema, table = qualified.split(".")
    return bool(_scalar(con, f"SELECT COUNT(*) FROM information_schema.tables "
                             f"WHERE table_schema = '{schema}' AND table_name = '{table}'"))


def check_min_rows(con, table: str, minimum: int, severity: str = "error") -> CheckResult:
    """Table must have at least ``minimum`` rows."""
    n = _scalar(con, f"SELECT COUNT(*) FROM {table}")
    return CheckResult("min_rows", table, severity, n, f">= {minimum}", n >= minimum)


def check_null_fraction(con, table: str, column: str, max_fraction: float, severity: str = "error",
                        where: str = "TRUE") -> CheckResult:
    """Share of NULLs in ``column`` (within ``where``) must not exceed ``max_fraction``."""
    frac = _scalar(con, f"SELECT AVG(CASE WHEN {column} IS NULL THEN 1.0 ELSE 0.0 END) FROM {table} WHERE {where}")
    return CheckResult(f"null_fraction:{column}", table, severity, round(frac, 4), f"<= {max_fraction}", frac <= max_fraction)


def check_range(con, table: str, column: str, low: float, high: float, severity: str = "error",
                where: str = "TRUE") -> CheckResult:
    """Count of non-null values outside [low, high] (within ``where``) must be zero."""
    n = _scalar(con, f"SELECT COUNT(*) FROM {table} WHERE ({where}) AND ({column} < {low} OR {column} > {high})")
    return CheckResult(f"range:{column}", table, severity, n, f"0 outside [{low}, {high}]", n == 0)


def check_unique(con, table: str, columns: list[str], severity: str = "error") -> CheckResult:
    """The column combination must be a unique key."""
    cols = ", ".join(columns)
    n = _scalar(con, f"SELECT COUNT(*) FROM (SELECT {cols} FROM {table} GROUP BY {cols} HAVING COUNT(*) > 1)")
    return CheckResult(f"unique:{cols}", table, severity, n, "0 duplicate keys", n == 0)


def check_states_known(con, table: str, column: str = "state", severity: str = "error") -> CheckResult:
    """Every state value must be in the canonical state dimension."""
    n = _scalar(con, f"SELECT COUNT(DISTINCT {column}) FROM {table} "
                     f"WHERE {column} NOT IN (SELECT state FROM clean.dim_state)")
    return CheckResult(f"known_states:{column}", table, severity, n, "0 unknown states", n == 0)


def run_all(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Run the full check suite and return the results as a DataFrame."""
    settings = get_settings()
    q, c = settings["quality"], settings["cleaning"]
    results: list[CheckResult] = []

    row_targets = {
        "raw.crop_apy": q["min_rows"]["raw_crop_apy"],
        "raw.imd_state_daily": q["min_rows"]["raw_imd_state_daily"],
        "raw.cpi_mospi": q["min_rows"]["raw_cpi"],
        "clean.crop_production": q["min_rows"]["clean_crop_yield"],
        "clean.rain_state_monthly": q["min_rows"]["clean_rain_state_monthly"],
        "analytics.state_crop_year": q["min_rows"]["analytics_state_crop_year"],
    }
    results += [check_min_rows(con, t, n) for t, n in row_targets.items()]

    table_alias = {"clean_crop_yield": "clean.crop_production", "clean_rain_state_monthly": "clean.rain_state_monthly",
                   "clean_cpi_state": "clean.cpi_state_monthly", "analytics_state_crop_year": "analytics.state_crop_year"}
    rain_years = "crop_year >= (SELECT MIN(year) FROM clean.rain_state_monthly)"
    for key, max_frac in q["max_null_fraction"].items():
        tbl, col = key.split(".")
        where = rain_years if tbl == "analytics_state_crop_year" else "TRUE"
        results.append(check_null_fraction(con, table_alias[tbl], col, max_frac, where=where))

    # Coverage: rainfall must start no later than the crop series (needs the manual IMD file).
    gap = _scalar(con, "SELECT (SELECT MIN(year) FROM clean.rain_state_monthly) "
                       "- (SELECT MIN(crop_year) FROM clean.crop_production)")
    results.append(CheckResult("rain_covers_crop_years", "clean.rain_state_monthly", "error", gap,
                               "rain start - crop start <= 0 (else add IMD subdivision CSV)", gap <= 0))

    # Share of modelling rows whose rainfall is low-confidence (uncalibrated or poorly calibrated).
    max_low = q["max_low_confidence_rain_share"]
    low = _scalar(con, "SELECT AVG(CASE WHEN rain_low_confidence THEN 1.0 ELSE 0.0 END) "
                       "FROM analytics.state_crop_year WHERE monsoon_rain_mm IS NOT NULL")
    results.append(CheckResult("low_confidence_rain_share", "analytics.state_crop_year", "warn", round(low, 4),
                               f"<= {max_low}", low <= max_low))

    results += [
        check_range(con, "clean.crop_production", "yield_t_ha", 0, c["max_yield_t_per_ha"],
                    where="crop NOT IN (" + ", ".join(f"'{x}'" for x in c["high_yield_crops_exempt"]) + ")"),
        check_range(con, "clean.crop_production", "area_ha", 0, 1e8),
        check_range(con, "clean.rain_state_monthly", "rain_mm", 0, c["max_monthly_rain_mm"]),
        check_range(con, "clean.cpi_state_monthly", "cpi_index", *c["cpi_index_range"]),
        check_range(con, "clean.cpi_state_monthly", "inflation_pct", *c["cpi_inflation_range_pct"]),
        check_unique(con, "clean.crop_production", ["crop_year", "district_code", "crop", "season"]),
        check_unique(con, "clean.rain_state_monthly", ["state", "year", "month"]),
        check_unique(con, "clean.cpi_state_monthly", ["state", "date", "sector"]),
        check_unique(con, "analytics.state_crop_year", ["state", "crop", "crop_year"]),
        check_states_known(con, "clean.crop_production"),
        check_states_known(con, "clean.rain_state_monthly"),
        check_states_known(con, "clean.cpi_state_monthly"),
    ]
    frame = pd.DataFrame([r.__dict__ for r in results])
    for r in results:
        (log.info if r.passed else log.warning)("DQ %-5s %-40s %-30s observed=%s (%s)",
                                                "PASS" if r.passed else "FAIL", r.check, r.table, r.observed, r.threshold)
    return frame
