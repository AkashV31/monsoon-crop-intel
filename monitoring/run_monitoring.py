"""Monitoring run: ``python -m monitoring.run_monitoring [--log-forecasts]``.

Sections (each gets ok / warn / alert, the report status is the worst of them):
  1. Freshness   - age of the newest record of every source.
  2. Data quality - result of the pipeline's data-quality checks.
  3. Drift       - features the API will serve for the next season vs the training features.
  4. Performance - per-year backtest error vs the naive baseline, and live error of forecasts
                   logged before their actuals were published (``data/monitoring/forecast_log.csv``).
Writes docs/results/monitoring_report.md and monitoring_summary.json. Read-only on the warehouse.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import pandas as pd

from app.services import YieldService, query
from common.config import PROJECT_ROOT, get_settings
from common.logging_setup import setup_logging
from models.run_phase3 import markdown
from monitoring.drift import category_drift, feature_drift, season_anomaly
from monitoring.performance import degradation, live_performance, yearly_backtest
from pipelines.features import HISTORY_FEATURES, RAIN_FEATURES

log = logging.getLogger(__name__)
RANK = {"ok": 0, "n/a": 0, "warn": 1, "alert": 2}


def worst(statuses) -> str:
    """Most severe of a list of ok / warn / alert statuses (ok if empty)."""
    statuses = [s for s in statuses if s in RANK]
    return max(statuses, key=RANK.get) if statuses else "ok"


def mon_dir():
    """Monitoring output folder (created if missing)."""
    d = PROJECT_ROOT / get_settings()["monitoring"]["dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ sections
def freshness(today: date) -> pd.DataFrame:
    """Age of the newest row in each source, flagged when older than its limit."""
    lim = get_settings()["monitoring"]["freshness_days"]
    newest = {
        "rain_daily": query("SELECT MAX(date) FROM clean.rain_state_daily").iloc[0, 0],
        "cpi_monthly": query("SELECT MAX(date) FROM clean.cpi_state_monthly").iloc[0, 0],
        "weather_recent": query("SELECT MAX(date) FROM clean.weather_recent").iloc[0, 0],
        # a crop year's statistics describe a season ending the following June
        "crop_year": pd.Timestamp(int(query("SELECT MAX(crop_year) FROM analytics.state_crop_year").iloc[0, 0]) + 1, 6, 30),
    }
    rows = []
    for src, ts in newest.items():
        d = pd.Timestamp(ts).date() if ts is not None and not pd.isna(ts) else None
        age = (today - d).days if d else None
        rows.append({"source": src, "newest": d.isoformat() if d else None, "age_days": age,
                     "max_age_days": lim[src], "status": "alert" if d is None else "warn" if age > lim[src] else "ok"})
    return pd.DataFrame(rows)


def data_quality() -> tuple[pd.DataFrame, str]:
    """Failed data-quality checks from the last pipeline run and the overall status."""
    dq = query("SELECT * FROM quality.results")
    failed = dq[~dq.passed]
    status = "alert" if (failed.severity == "error").any() else "warn" if len(failed) else "ok"
    return failed, status


def drift_section(ys: YieldService, season: int, cfg: dict
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """History features: PSI/KS vs recent training rows. Rain features: season-level anomaly."""
    ref = query("SELECT * FROM analytics.model_features WHERE has_rain")
    recent = ref[ref.crop_year > ref.crop_year.max() - cfg["reference_years"]]
    preds, cur = ys.forecast_all(season)
    num = feature_drift(recent, cur, HISTORY_FEATURES, cfg)
    rain = season_anomaly(ref, cur, [f for f in RAIN_FEATURES if f != "deficit_flag"], "crop_year",
                          tuple(cfg["season_pct_warn"]))
    cat = category_drift(ref, cur, ["state", "crop"]) if len(cur) else pd.DataFrame()
    return num, rain, cat, preds


def performance_section(cfg: dict) -> dict[str, Any]:
    """Backtest error by year and live error on seasons forecast before their data arrived."""
    s = get_settings()
    model_col = s["serving"]["backtest_column"]
    bt = query(f"SELECT crop_year, yield_t_ha, {model_col}, pred_persistence FROM analytics.model_backtest_phase4")
    yearly = yearly_backtest(bt, model_col, "pred_persistence")
    overall = float(100 * np.mean(np.abs(bt.yield_t_ha - bt[model_col]) / bt.yield_t_ha))
    latest = yearly.iloc[-1]
    ratio, status = degradation(latest.model_mape, overall, cfg["degradation_ratio_warn"], cfg["degradation_ratio_alert"])

    flog_path = mon_dir() / "forecast_log.csv"
    flog = pd.read_csv(flog_path) if flog_path.exists() else pd.DataFrame()
    actuals = query("SELECT state, crop, crop_year, yield_t_ha FROM analytics.state_crop_year "
                    "WHERE NOT unit_suspect AND yield_t_ha > 0")
    live = live_performance(flog, actuals)
    live_mape = float(live.ape.mean()) if len(live) else float("nan")
    if len(live) >= cfg["min_rows_for_live"]:
        live_ratio, live_status = degradation(live_mape, overall, cfg["degradation_ratio_warn"],
                                              cfg["degradation_ratio_alert"])
    else:
        live_ratio, live_status = float("nan"), "n/a"
    return {"yearly": yearly, "backtest_mape": overall, "latest_year": int(latest.crop_year),
            "latest_ratio": ratio, "latest_status": status, "live": live, "live_mape": live_mape,
            "live_ratio": live_ratio, "live_status": live_status,
            "logged_forecasts": len(flog), "status": worst([status, live_status])}


def log_forecasts(preds: pd.DataFrame, data_version: str) -> int:
    """Append forecasts for state-crop-years not logged before (the first forecast is the one that counts)."""
    if preds.empty:
        return 0
    path = mon_dir() / "forecast_log.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["state", "crop", "crop_year"])
    keys = set(zip(old.state, old.crop, old.crop_year, strict=True))
    new = preds[[(r.state, r.crop, r.crop_year) not in keys for r in preds.itertuples()]].copy()
    if new.empty:
        return 0
    new = new[["state", "crop", "crop_year", "predicted_yield_t_ha", "trend_yield_t_ha", "monsoon_dep_pct",
               "rain_source", "model"]]
    new["data_version"], new["logged_at"] = data_version, datetime.now(UTC).isoformat(timespec="seconds")
    pd.concat([old, new], ignore_index=True).to_csv(path, index=False)
    return len(new)


# ------------------------------------------------------------------ report
def _fmt(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    if df.empty:
        return "_none_\n"
    return markdown(df, floatfmt) + "\n"


def run(log_new_forecasts: bool = False, data_version: str = "manual", today: date | None = None) -> dict[str, Any]:
    """Run every monitoring check, write the report files, and return the summary dict."""
    s = get_settings()
    mcfg = s["monitoring"]
    today = today or date.today()
    ys = YieldService()
    season = ys.next_season()

    fresh = freshness(today)
    dq_failed, dq_status = data_quality()
    num, rain, cat, preds = drift_section(ys, season, mcfg["drift"])
    perf = performance_section(mcfg["performance"])
    n_logged = log_forecasts(preds, data_version) if log_new_forecasts else 0
    if n_logged:   # recount, so the report includes the forecasts just logged
        perf = performance_section(mcfg["performance"])

    drift_status = worst(list(num.status) + list(rain.status) + (list(cat.status) if len(cat) else []))
    sections = {"freshness": worst(fresh.status), "data_quality": dq_status, "drift": drift_status,
                "performance": perf["status"]}
    summary = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"), "as_of": today.isoformat(),
        "status": worst(sections.values()), "sections": sections, "next_season": season,
        "series_scored": len(preds), "series_total": len(ys.series()),
        "stale_sources": fresh[fresh.status != "ok"].source.tolist(),
        "drifted_history_features": num[num.status != "ok"].feature.tolist(),
        "unusual_rain_features": rain[rain.status.isin(["warn", "alert"])].feature.tolist(),
        "max_psi": float(num.psi.replace(np.inf, np.nan).max()) if len(num) else None,
        "backtest_mape": round(perf["backtest_mape"], 2),
        "latest_backtest_year": perf["latest_year"],
        "latest_year_mape_ratio": round(perf["latest_ratio"], 2) if np.isfinite(perf["latest_ratio"]) else None,
        "live_pairs": int(len(perf["live"])), "live_mape": None if np.isnan(perf["live_mape"]) else round(perf["live_mape"], 2),
        "forecasts_logged_now": n_logged, "forecasts_logged_total": perf["logged_forecasts"],
        "data_quality_failures": dq_failed["check"].tolist() if len(dq_failed) else [],
        "data_version": data_version,
    }

    y = perf["yearly"].copy()
    md = [f"# Monitoring report — {summary['as_of']}\n",
          f"**Overall: {summary['status'].upper()}** · " + " · ".join(f"{k}: {v}" for k, v in sections.items()) + "\n",
          "Generated by `python -m monitoring.run_monitoring` (also run by the weekly refresh). "
          "Statuses: ok / warn / alert; thresholds in `config/settings.yaml → monitoring`.\n",
          "## 1. Freshness\n", _fmt(fresh, ".0f"),
          "## 2. Data quality (failed checks only)\n", _fmt(dq_failed),
          f"## 3. Drift — features served for crop year {season} vs training features\n",
          f"{summary['series_scored']} of {summary['series_total']} series can be scored for {season}.\n",
          f"**History features** vs the last {mcfg['drift']['reference_years']} training years "
          "(PSI ≥ 0.10 warn, ≥ 0.25 alert; KS test at α = 0.01):\n",
          _fmt(num.round(3)),
          "**Rainfall features — how unusual is this season?** All rows of one season share one monsoon, so the "
          "season mean is ranked among the training seasons (outside 5th-95th percentile = warn, beyond the "
          "training extremes = alert, i.e. the model must extrapolate).\n",
          _fmt(rain.round(2), ".2f"),
          "Unseen categories:\n", _fmt(cat) if len(cat) else "_none_\n",
          "## 4. Performance\n",
          f"Backtest MAPE (2015-2022, shipped model): **{perf['backtest_mape']:.2f} %**. "
          f"Latest test year {perf['latest_year']}: ratio to backtest {perf['latest_ratio']:.2f} ({perf['latest_status']}).\n",
          _fmt(y.round(2), ".2f"),
          f"Live forecasts: {perf['logged_forecasts']} logged, {len(perf['live'])} with published actuals"
          + (f", live MAPE {perf['live_mape']:.2f} % ({perf['live_status']})." if len(perf["live"])
             else " — waiting for the source to publish yields for the logged seasons.") + "\n"]
    (PROJECT_ROOT / mcfg["report_md"]).write_text("\n".join(md), encoding="utf-8")
    (PROJECT_ROOT / mcfg["report_json"]).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    num.to_csv(PROJECT_ROOT / s["modeling"]["results_dir"] / "monitoring_drift.csv", index=False)
    log.info("Monitoring %s | %s", summary["status"].upper(), sections)
    return summary


def main() -> int:
    """CLI entry point. Exit code 0 always; read the status in the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log-forecasts", action="store_true", help="append next-season forecasts to the log")
    args = parser.parse_args()
    setup_logging()
    summary = run(log_new_forecasts=args.log_forecasts)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
