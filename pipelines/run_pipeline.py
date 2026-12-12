"""Phase 1 pipeline: raw files -> DuckDB raw -> clean -> analytics -> data-quality checks.

Run with ``python -m pipelines.run_pipeline``. Exits with code 1 if any
``error``-severity data-quality check fails.
"""

from __future__ import annotations

import logging
import sys

import pandas as pd

from common.config import get_settings, path, raw_dir
from common.logging_setup import setup_logging
from ingestion.sources import locate_imd_subdivision
from pipelines import warehouse
from pipelines.cleaning import cpi, crops, rainfall
from pipelines.cleaning.cleaning_log import CleaningLog
from pipelines.quality import checks

log = logging.getLogger(__name__)


def _raw_file(source: str):
    return raw_dir(source) / get_settings()["sources"][source]["filename"]


def reference_tables() -> dict[str, pd.DataFrame]:
    """Small reference tables built from config and mapping files."""
    s = get_settings()
    mappings = path("mappings_dir")
    return {
        "dim_state": pd.read_csv(mappings / "states.csv"),
        "ref_state_aliases": pd.read_csv(mappings / "state_aliases.csv"),
        "ref_subdivision_to_state": pd.read_csv(mappings / "subdivision_to_state.csv"),
        "ref_monsoon_months": pd.DataFrame({"month": s["cleaning"]["monsoon_months"]}),
        "ref_rain_category": pd.DataFrame(s["rain_categories"]),
        "ref_params": pd.DataFrame(
            [("unit_error_log10_ratio", float(s["cleaning"]["unit_error_log10_ratio"]))], columns=["key", "value"]),
    }


def main() -> int:
    """Run the full Phase 1 pipeline. Returns a process exit code."""
    setup_logging()
    clog = CleaningLog()
    log.info("Pipeline run %s started", clog.run_id)
    con = warehouse.connect()

    # ---------------- RAW layer
    raw_files = {
        "crop_apy": _raw_file("crop_apy"),
        "imd_state_daily": _raw_file("imd_state_daily"),
        "cpi_mospi": _raw_file("cpi_mospi"),
    }
    open_meteo_file = _raw_file("open_meteo")
    if open_meteo_file.exists():
        raw_files["open_meteo"] = open_meteo_file
    sub_file = locate_imd_subdivision()
    if sub_file is not None:
        raw_files["imd_subdivision"] = sub_file
    for table, file in raw_files.items():
        warehouse.load_raw(con, table, file)

    # ---------------- CLEAN layer
    for name, frame in reference_tables().items():
        warehouse.write_table(con, "clean", name, frame)

    crop_clean, crop_audit = crops.clean_crops(pd.read_csv(raw_files["crop_apy"]), clog)
    warehouse.write_table(con, "clean", "crop_production", crop_clean)
    warehouse.write_table(con, "clean", "dim_district", crops.district_dimension(crop_clean, clog))

    daily, rain_audit = rainfall.clean_imd_state_daily(pd.read_csv(raw_files["imd_state_daily"]), clog)
    warehouse.write_table(con, "clean", "rain_state_daily", daily)
    daily_monthly = rainfall.monthly_from_daily(daily, clog)
    warehouse.write_table(con, "clean", "rain_state_monthly_daily_source", daily_monthly)

    subdiv_state = ratios = validation = None
    audits = [crop_audit, rain_audit]
    if sub_file is not None:
        sub_monthly, sub_audit = rainfall.clean_subdivision(pd.read_csv(sub_file), clog)
        audits.append(sub_audit)
        warehouse.write_table(con, "clean", "rain_subdivision_monthly", sub_monthly)
        subdiv_state = rainfall.state_from_subdivisions(sub_monthly, clog)
        ratios, validation = rainfall.fit_calibration(daily_monthly, subdiv_state, clog)
        warehouse.write_table(con, "clean", "rain_calibration_ratios", ratios)
        warehouse.write_table(con, "clean", "rain_calibration_validation", validation)
    stitched = rainfall.stitch_state_monthly(daily_monthly, subdiv_state, ratios, validation, clog)
    warehouse.write_table(con, "clean", "rain_state_monthly", stitched)

    cpi_clean, cpi_audit = cpi.clean_cpi(pd.read_csv(raw_files["cpi_mospi"]), clog)
    audits.append(cpi_audit)
    warehouse.write_table(con, "clean", "cpi_state_monthly", cpi_clean)

    if "open_meteo" in raw_files:
        warehouse.write_table(con, "clean", "weather_recent",
                              cpi.clean_open_meteo(pd.read_csv(raw_files["open_meteo"]), clog))

    # Every raw->canonical name pairing actually seen, so mismatches are documented.
    warehouse.write_table(con, "clean", "name_mapping_audit", pd.concat(audits, ignore_index=True))

    # ---------------- ANALYTICS layer (pure SQL)
    warehouse.run_sql_file(con, "03_analytics.sql")

    # ---------------- Data quality
    dq = checks.run_all(con)
    dq.insert(0, "run_id", clog.run_id)
    warehouse.write_table(con, "quality", "results", dq)
    dq.to_csv(path("quality_report"), index=False)
    clog.write(path("cleaning_log"))
    con.close()

    failed = dq[(~dq["passed"]) & (dq["severity"] == "error")]
    warned = dq[(~dq["passed"]) & (dq["severity"] == "warn")]
    log.info("Run %s finished: %d checks, %d errors, %d warnings. Cleaning rules logged: %d",
             clog.run_id, len(dq), len(failed), len(warned), len(clog.entries))
    return 1 if len(failed) else 0


if __name__ == "__main__":
    sys.exit(main())
