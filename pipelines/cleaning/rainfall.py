"""Rainfall cleaning and the stitched state-level monthly rainfall series ("Option C").

Two IMD sources are combined:

* **IMD sub-divisional monthly rainfall, 1901-2017** (official, area-weighted, 36 subdivisions).
  This is the primary, trusted series.
* **IMD daily state rainfall, 2009-2024**. Profiling showed its "actual" values are not on
  the same footing as IMD normals for many states (e.g. mean actual/normal = 0.38 for
  Meghalaya), so it is only used to *extend* the series past 2017, after calibration.

Steps
1. Subdivision -> state: equal-weighted mean of the subdivisions that cover a state
   (documented membership table; subdivision areas are not in the data, so equal weights
   are an explicit approximation). Normals = mean of the same months over 1961-2010.
2. Calibration: for each state and season group (monsoon / other months), fit a ratio
   ``subdivision_rain ~ b * daily_rain`` (least squares through the origin) on the overlap
   years. A ratio keeps zero rain at zero and can never produce negative rainfall.
3. Validation: fit on the overlap minus the last N years, score monsoon totals on those
   N held-out years (MAPE before vs after calibration). Poorly calibrated states are flagged.
4. Final series: subdivision-based years up to the last subdivision year, calibrated daily
   values afterwards. Every row carries ``source`` and ``low_confidence``.
"""

from __future__ import annotations

import calendar
import logging

import numpy as np
import pandas as pd

from common.config import get_settings, path
from pipelines.cleaning.cleaning_log import CleaningLog
from pipelines.cleaning.names import standardise_column, state_lookup, subdivision_lookup

log = logging.getLogger(__name__)
MONTHS = [m.upper() for m in calendar.month_abbr[1:]]  # JAN..DEC
SOURCE_SUBDIVISION = "imd_subdivision"
SOURCE_CALIBRATED = "imd_state_daily_calibrated"
SOURCE_UNCALIBRATED = "imd_state_daily_uncalibrated"
OUTPUT_COLUMNS = ["state", "year", "month", "rain_mm", "normal_mm", "source", "low_confidence"]


def _cfg() -> dict:
    return get_settings()["cleaning"]


def _stitch_cfg() -> dict:
    return get_settings()["rain_stitch"]


# --------------------------------------------------------------------------- daily state data
def clean_imd_state_daily(raw: pd.DataFrame, clog: CleaningLog) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean IMD daily state rainfall. Returns (clean daily frame, state-name audit)."""
    ds = "imd_state_daily"
    df = raw.rename(columns={"state_name": "state", "actual": "rain_mm", "normal": "normal_mm"}).copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    dup = df.duplicated(["state", "date", "rain_mm", "normal_mm"])
    clog.record(ds, "DROP_EXACT_DUPLICATES", "drop", "Removed exact duplicate state-day rows", int(dup.sum()))
    df = df.loc[~dup]

    clog.record(ds, "DROP_SOURCE_DEVIATION", "drop_column",
                "Dropped source % deviation: explodes when daily normal ~0 (max 362300%); "
                "deviation is recomputed from monthly totals", len(df))

    df, audit = standardise_column(df, "state", state_lookup(), ds, clog)

    for col in ("rain_mm", "normal_mm"):
        upper = _cfg()["max_daily_rain_mm"]
        bad = (df[col] < 0) | (df[col] > upper)
        clog.record(ds, f"RANGE_{col.upper()}", "set_null", f"{col} outside [0, {upper}] -> NULL", int(bad.sum()))
        df.loc[bad, col] = np.nan

    # Merged UTs (e.g. Dadra & Nagar Haveli + Daman & Diu) now share one name -> average per day.
    merged = df.duplicated(["state", "date"], keep=False)
    if merged.any():
        clog.record(ds, "MERGE_UT_SERIES", "aggregate",
                    "Averaged series of UTs merged in 2020 (DNH + Daman & Diu) per day", int(merged.sum()))
    df = df.groupby(["state", "date"], as_index=False)[["rain_mm", "normal_mm"]].mean()
    return df, audit


def monthly_from_daily(daily: pd.DataFrame, clog: CleaningLog) -> pd.DataFrame:
    """Aggregate daily state rainfall to months, handling missing days explicitly.

    A month is kept only if >= ``min_day_coverage`` of its days are observed; the observed
    total is scaled up to the full month (mean-daily imputation). Normals use the same rule.
    """
    min_cov = _cfg()["min_day_coverage"]
    d = daily.assign(year=daily["date"].dt.year, month=daily["date"].dt.month)
    out = (d.groupby(["state", "year", "month"])
           .agg(rain_obs=("rain_mm", "sum"), rain_days=("rain_mm", "count"),
                normal_obs=("normal_mm", "sum"), normal_days=("normal_mm", "count"))
           .reset_index())
    out["days_in_month"] = [calendar.monthrange(y, m)[1] for y, m in zip(out["year"], out["month"], strict=True)]
    out["day_coverage"] = out["rain_days"] / out["days_in_month"]

    low = out["day_coverage"] < min_cov
    clog.record("imd_state_daily", "MONTH_LOW_COVERAGE", "set_null",
                f"Months with < {min_cov:.0%} of days observed -> rain NULL", int(low.sum()))
    scaled = (out["day_coverage"] >= min_cov) & (out["day_coverage"] < 1)
    clog.record("imd_state_daily", "MONTH_SCALE_MISSING_DAYS", "impute",
                "Months with some missing days: total scaled by days_in_month / observed_days", int(scaled.sum()))

    out["rain_mm"] = np.where(low, np.nan, out["rain_obs"] * out["days_in_month"] / out["rain_days"].clip(lower=1))
    norm_ok = out["normal_days"] / out["days_in_month"] >= min_cov
    out["normal_mm"] = np.where(norm_ok, out["normal_obs"] * out["days_in_month"] / out["normal_days"].clip(lower=1),
                                np.nan)
    return out[["state", "year", "month", "rain_mm", "normal_mm", "day_coverage"]]


# --------------------------------------------------------------------------- subdivision data
def clean_subdivision(raw: pd.DataFrame, clog: CleaningLog) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reshape the wide sub-divisional file (JAN..DEC columns) to long monthly rows."""
    ds = "imd_subdivision"
    df = raw.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    sub_col = next((c for c in df.columns if c.startswith("SUBDIVISION") or c == "SUB_DIVISION"), None)
    missing = [c for c in ["YEAR", *MONTHS] if c not in df.columns]
    if sub_col is None or missing:
        raise ValueError(f"Unexpected subdivision file layout; missing {missing or 'SUBDIVISION'}: {list(df.columns)}")

    long = df.melt(id_vars=[sub_col, "YEAR"], value_vars=MONTHS, var_name="mon", value_name="rain_mm")
    long = long.rename(columns={sub_col: "subdivision", "YEAR": "year"})
    long["month"] = long["mon"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    long["year"] = pd.to_numeric(long["year"], errors="coerce").astype("Int64")
    long["rain_mm"] = pd.to_numeric(long["rain_mm"], errors="coerce")
    clog.record(ds, "RESHAPE_WIDE_TO_LONG", "reshape", "Melted JAN..DEC columns into (year, month) rows; "
                "seasonal/annual columns dropped (recomputed later)", len(long))

    long, audit = standardise_column(long, "subdivision", subdivision_lookup(), ds, clog, kind="subdivision")

    bad = (long["rain_mm"] < 0) | (long["rain_mm"] > _cfg()["max_monthly_rain_mm"])
    clog.record(ds, "RANGE_MONTHLY_RAIN", "set_null",
                f"Monthly rain outside [0, {_cfg()['max_monthly_rain_mm']}] mm -> NULL", int(bad.sum()))
    long.loc[bad, "rain_mm"] = np.nan
    clog.record(ds, "NULL_MONTHLY_RAIN", "keep_null", "Monthly rain values missing in source (left NULL)",
                int(long["rain_mm"].isna().sum()))
    return long[["subdivision", "year", "month", "rain_mm"]], audit


def subdivision_members() -> pd.DataFrame:
    """Subdivision -> state membership table (documented in pipelines/mappings)."""
    return pd.read_csv(path("mappings_dir") / "subdivision_to_state.csv")[["subdivision", "state"]]


def subdivision_normals(sub_monthly: pd.DataFrame) -> pd.DataFrame:
    """Monthly normal per subdivision = mean over the configured normal period (IMD uses 1961-2010)."""
    first, last = _stitch_cfg()["normal_period"]
    base = sub_monthly[sub_monthly["year"].between(first, last)]
    return base.groupby(["subdivision", "month"], as_index=False)["rain_mm"].mean().rename(
        columns={"rain_mm": "normal_mm"})


def state_from_subdivisions(sub_monthly: pd.DataFrame, clog: CleaningLog) -> pd.DataFrame:
    """State monthly rain and normal as the equal-weighted mean of member subdivisions.

    A state-month is produced only when *every* member subdivision has a value, so a
    missing subdivision never silently changes what the state average means.
    """
    members = subdivision_members()
    normals = subdivision_normals(sub_monthly)
    joined = (members.merge(sub_monthly, on="subdivision", how="inner")
              .merge(normals, on=["subdivision", "month"], how="left"))
    n_members = members.groupby("state")["subdivision"].nunique().rename("n_members")
    out = (joined.groupby(["state", "year", "month"])
           .agg(rain_mm=("rain_mm", "mean"), normal_mm=("normal_mm", "mean"), n_obs=("rain_mm", "count"))
           .reset_index().merge(n_members, on="state"))
    incomplete = out["n_obs"] < out["n_members"]
    clog.record("rain_stitch", "SUBDIV_STATE_INCOMPLETE", "set_null",
                "State-months where not every member subdivision has data -> NULL", int(incomplete.sum()))
    out.loc[incomplete, "rain_mm"] = np.nan
    # The state normal is fixed per month: mean of ALL member subdivisions' normals.
    state_normals = (members.merge(normals, on="subdivision")
                     .groupby(["state", "month"], as_index=False)["normal_mm"].mean())
    out = out.drop(columns="normal_mm").merge(state_normals, on=["state", "month"], how="left")
    clog.record("rain_stitch", "SUBDIV_TO_STATE_EQUAL_WEIGHT", "derive",
                "State rain = equal-weighted mean of member subdivisions (areas not available)", len(out))
    out["year"] = out["year"].astype(int)
    return out[["state", "year", "month", "rain_mm", "normal_mm"]]


# --------------------------------------------------------------------------- calibration
def fit_ratio(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope through the origin: argmin_b sum (y - b x)^2 = sum(xy) / sum(x^2)."""
    mask = np.isfinite(x) & np.isfinite(y)
    denom = float(np.sum(x[mask] ** 2))
    return float(np.sum(x[mask] * y[mask]) / denom) if denom > 0 else float("nan")


def _mape(actual: np.ndarray, pred: np.ndarray) -> float:
    mask = np.isfinite(actual) & np.isfinite(pred) & (actual > 0)
    return float(np.mean(np.abs(pred[mask] - actual[mask]) / actual[mask]) * 100) if mask.any() else float("nan")


def _season_group(month: pd.Series) -> pd.Series:
    return np.where(month.isin(_cfg()["monsoon_months"]), "monsoon", "other")


def fit_calibration(
    daily_monthly: pd.DataFrame, subdiv_state: pd.DataFrame, clog: CleaningLog
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit per-state ratios mapping daily-file rain onto the subdivision-based series.

    Returns (ratios: state, season_group, ratio, n_months) and
    (validation: state, holdout MAPE of monsoon totals raw vs calibrated, low_confidence).
    """
    cfg = _stitch_cfg()
    first, last = cfg["calibration_years"]
    holdout_start = last - cfg["calibration_holdout_years"] + 1
    pair = (daily_monthly[["state", "year", "month", "rain_mm"]].rename(columns={"rain_mm": "x"})
            .merge(subdiv_state[["state", "year", "month", "rain_mm"]].rename(columns={"rain_mm": "y"}),
                   on=["state", "year", "month"])
            .dropna(subset=["x", "y"]))
    pair = pair[pair["year"].between(first, last)].copy()
    pair["season_group"] = _season_group(pair["month"])

    ratio_rows, valid_rows = [], []
    for state, grp in pair.groupby("state"):
        train = grp[grp["year"] < holdout_start]
        test = grp[(grp["year"] >= holdout_start) & (grp["season_group"] == "monsoon")]
        train_mon = train[train["season_group"] == "monsoon"]
        if len(train_mon) < cfg["min_calibration_months"]:
            valid_rows.append((state, len(train_mon), np.nan, np.nan, np.nan, np.nan, True))
            continue
        b_holdout = fit_ratio(train_mon["x"].to_numpy(), train_mon["y"].to_numpy())
        seasonal = test.groupby("year")[["x", "y"]].sum(min_count=1)
        mape_raw = _mape(seasonal["y"].to_numpy(), seasonal["x"].to_numpy())
        mape_cal = _mape(seasonal["y"].to_numpy(), b_holdout * seasonal["x"].to_numpy())
        low = not (mape_cal <= cfg["max_holdout_mape_pct"])  # NaN counts as low confidence
        for group, sub in grp.groupby("season_group"):
            ratio_rows.append((state, group, fit_ratio(sub["x"].to_numpy(), sub["y"].to_numpy()), len(sub)))
        valid_rows.append((state, len(train_mon), b_holdout, len(seasonal), mape_raw, mape_cal, low))

    ratios = pd.DataFrame(ratio_rows, columns=["state", "season_group", "ratio", "n_months"])
    validation = pd.DataFrame(valid_rows, columns=[
        "state", "train_monsoon_months", "holdout_ratio", "holdout_years",
        "holdout_mape_raw_pct", "holdout_mape_calibrated_pct", "low_confidence"])
    clog.record("rain_stitch", "FIT_CALIBRATION_RATIOS", "derive",
                f"Per-state ratio (daily -> subdivision) fitted {first}-{holdout_start - 1}, scored on "
                f"{holdout_start}-{last} monsoon totals; final ratios refit on {first}-{last}", len(ratios))
    clog.record("rain_stitch", "FLAG_LOW_CONFIDENCE_CALIBRATION", "flag",
                f"States with holdout MAPE > {cfg['max_holdout_mape_pct']}% (or too little overlap)",
                int(validation["low_confidence"].sum()))
    return ratios, validation


def stitch_state_monthly(
    daily_monthly: pd.DataFrame,
    subdiv_state: pd.DataFrame | None,
    ratios: pd.DataFrame | None,
    validation: pd.DataFrame | None,
    clog: CleaningLog,
) -> pd.DataFrame:
    """Build the final state x year x month series with ``source`` and ``low_confidence``.

    Without the subdivision file, the daily series is returned as-is, marked uncalibrated
    and low-confidence, so nothing downstream can mistake it for the trusted series.
    """
    if subdiv_state is None or ratios is None:
        out = daily_monthly.assign(source=SOURCE_UNCALIBRATED, low_confidence=True)
        clog.record("rain_stitch", "STITCH_UNCALIBRATED", "flag",
                    "Subdivision file missing: daily series used uncalibrated, all rows low_confidence", len(out))
        return out[OUTPUT_COLUMNS].sort_values(["state", "year", "month"]).reset_index(drop=True)

    last_sub_year = int(subdiv_state.dropna(subset=["rain_mm"])["year"].max())
    early = subdiv_state[subdiv_state["year"] <= last_sub_year].assign(source=SOURCE_SUBDIVISION,
                                                                      low_confidence=False)
    late = daily_monthly[daily_monthly["year"] > last_sub_year].copy()
    late["season_group"] = _season_group(late["month"])
    late = late.merge(ratios, on=["state", "season_group"], how="left")
    no_ratio = late["ratio"].isna()
    clog.record("rain_stitch", "NO_CALIBRATION_RATIO", "drop",
                "Post-subdivision state-months with no calibration ratio (state not in overlap) dropped",
                int(no_ratio.sum()))
    late = late[~no_ratio]
    late["rain_mm"] = late["rain_mm"] * late["ratio"]
    state_normals = subdiv_state.groupby(["state", "month"], as_index=False)["normal_mm"].first()
    late = late.drop(columns=["normal_mm"]).merge(state_normals, on=["state", "month"], how="left")
    flags = validation.set_index("state")["low_confidence"] if validation is not None else pd.Series(dtype=bool)
    late["low_confidence"] = late["state"].map(flags).fillna(True).astype(bool)
    late["source"] = SOURCE_CALIBRATED
    clog.record("rain_stitch", "STITCH_CALIBRATED_YEARS", "derive",
                f"State-months after {last_sub_year} = daily value x calibration ratio; "
                "normals from the subdivision series", len(late))

    out = pd.concat([early[OUTPUT_COLUMNS], late[OUTPUT_COLUMNS]], ignore_index=True)
    out["year"] = out["year"].astype(int)
    return out.sort_values(["state", "year", "month"]).reset_index(drop=True)
