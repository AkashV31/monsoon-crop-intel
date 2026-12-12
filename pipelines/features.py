"""Phase 3 feature engineering for state x crop x year kharif yield forecasting.

Forecast setting: at the end of the year-t monsoon (October) we know year-t rainfall
and every yield up to year t-1. Every feature below respects that, so a row's features
never change if *future* data changes (see tests/test_features.py).

Target: ``target_log_anom = log(yield_t) - log(trend_forecast_t)``, the yield's
deviation from a *causal* trend (fitted only on years before t). The trend forecast
itself is the "trend-only" baseline; models add a predicted anomaly on top of it.
This fixes the leak noted in the Phase 2 EDA, where trends were fitted on all years.
"""

from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd

from common.config import get_settings

log = logging.getLogger(__name__)

MONTHS = {6: "jun", 7: "jul", 8: "aug", 9: "sep"}
RAIN_FEATURES = ["monsoon_dep_pct", "jun_dep_pct", "jul_dep_pct", "aug_dep_pct", "sep_dep_pct",
                 "deficit_flag", "monsoon_dep_prev_pct"]
HISTORY_FEATURES = ["trend_slope", "lag1_gap", "lag2_gap", "hist_resid_sd", "n_history"]
NUMERIC_FEATURES = HISTORY_FEATURES + RAIN_FEATURES
CATEGORICAL_FEATURES = ["crop", "state"]
TARGET = "target_log_anom"


def causal_trend(years: np.ndarray, log_yield: np.ndarray, t: int, window: int, min_obs: int
                 ) -> tuple[float, float, float] | None:
    """Fit log-yield ~ year on observations strictly before ``t`` (last ``window`` years).

    Returns (forecast for year t, slope per year, residual SD) or None if fewer than
    ``min_obs`` usable prior observations exist.
    """
    mask = (years < t) & (years >= t - window) & np.isfinite(log_yield)
    if mask.sum() < min_obs:
        return None
    x, y = years[mask].astype(float), log_yield[mask]
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (intercept + slope * x)
    sd = float(np.std(resid, ddof=2)) if mask.sum() > 2 else float("nan")
    return float(intercept + slope * t), float(slope), sd


def history_features(series: pd.DataFrame, window: int, min_obs: int) -> pd.DataFrame:
    """Causal history features for one state-crop series (columns crop_year, yield_t_ha)."""
    series = series.sort_values("crop_year")
    years = series["crop_year"].to_numpy()
    logy = np.log(series["yield_t_ha"].to_numpy(dtype=float))
    by_year = dict(zip(years, logy, strict=True))
    rows = []
    for t in years:
        fit = causal_trend(years, logy, int(t), window, min_obs)
        if fit is None:
            continue
        log_trend, slope, sd = fit
        lag1, lag2 = by_year.get(t - 1, np.nan), by_year.get(t - 2, np.nan)
        rows.append({
            "crop_year": int(t),
            "log_trend_forecast": log_trend,
            "trend_slope": slope,
            # How far last year's yield sat from this year's trend line (persistence signal).
            "lag1_gap": lag1 - log_trend,
            "lag2_gap": lag2 - log_trend,
            "lag1_yield": float(np.exp(lag1)) if np.isfinite(lag1) else np.nan,
            "hist_resid_sd": sd,
            "n_history": int(((years < t) & (years >= t - window)).sum()),
        })
    return pd.DataFrame(rows)


def monthly_departures(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Jun-Sep rainfall departure (%) from each month's normal, one row per state-year."""
    monthly = con.execute(
        "SELECT state, year, month, rain_mm, normal_mm FROM clean.rain_state_monthly WHERE month BETWEEN 6 AND 9"
    ).df()
    monthly["dep"] = 100 * (monthly["rain_mm"] / monthly["normal_mm"].where(monthly["normal_mm"] > 0) - 1)
    wide = monthly.pivot_table(index=["state", "year"], columns="month", values="dep").reset_index()
    wide.columns = ["state", "year"] + [f"{MONTHS[m]}_dep_pct" for m in wide.columns[2:]]
    return wide


def load_base(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Kharif state-crop-years eligible for modelling (unit-suspect rows excluded)."""
    s = get_settings()
    crops = s["cleaning"]["kharif_crops"]
    placeholders = ", ".join("?" for _ in crops)
    base = con.execute(f"""
        SELECT state, crop, crop_year, area_ha, yield_t_ha, monsoon_departure_pct AS monsoon_dep_pct,
               rain_source, COALESCE(rain_low_confidence, FALSE) AS rain_low_confidence
        FROM analytics.state_crop_year
        WHERE crop IN ({placeholders}) AND NOT unit_suspect AND yield_t_ha > 0
    """, crops).df()
    big = base.groupby(["state", "crop"])["area_ha"].transform("mean") >= s["features"]["min_series_area_ha"]
    log.info("Base rows %d; %d in series averaging >= %s ha", len(base), int(big.sum()),
             s["features"]["min_series_area_ha"])
    return base[big].reset_index(drop=True)


def build_features(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Return the modelling table: one row per state-crop-year with features and target."""
    f = get_settings()["features"]
    base = load_base(con)

    hist = []
    for (state, crop), g in base.groupby(["state", "crop"]):
        h = history_features(g[["crop_year", "yield_t_ha"]], f["trend_window_years"], f["min_history_years"])
        h["state"], h["crop"] = state, crop
        hist.append(h)
    hist_df = pd.concat(hist, ignore_index=True)
    df = base.merge(hist_df, on=["state", "crop", "crop_year"], how="inner")

    df = df.merge(monthly_departures(con), left_on=["state", "crop_year"], right_on=["state", "year"],
                  how="left").drop(columns="year")
    prev = con.execute("SELECT state, year + 1 AS crop_year, monsoon_departure_pct AS monsoon_dep_prev_pct "
                       "FROM analytics.state_monsoon_rain").df()
    df = df.merge(prev, on=["state", "crop_year"], how="left")

    lo, hi = f["departure_clip_pct"]
    dep_cols = ["monsoon_dep_pct", "monsoon_dep_prev_pct"] + [f"{m}_dep_pct" for m in MONTHS.values()]
    df[dep_cols] = df[dep_cols].clip(lo, hi)
    df["deficit_flag"] = (df["monsoon_dep_pct"] <= f["deficit_threshold_pct"]).astype(float)
    df.loc[df["monsoon_dep_pct"].isna(), "deficit_flag"] = np.nan

    df["trend_forecast"] = np.exp(df["log_trend_forecast"])
    df[TARGET] = np.log(df["yield_t_ha"]) - df["log_trend_forecast"]
    # Only the current year's rainfall is required; a missing previous-year value (2020) is imputed.
    df["has_rain"] = df[[c for c in RAIN_FEATURES if c != "monsoon_dep_prev_pct"]].notna().all(axis=1)
    log.info("Feature table: %d rows (%d with complete rainfall features), %d series, years %d-%d",
             len(df), int(df["has_rain"].sum()), df.groupby(["state", "crop"]).ngroups,
             df["crop_year"].min(), df["crop_year"].max())
    return df.sort_values(["crop_year", "state", "crop"]).reset_index(drop=True)
