"""Cleaning rules for MoSPI CPI (base 2012) and Open-Meteo recent weather."""

from __future__ import annotations

import calendar

import numpy as np
import pandas as pd

from common.config import get_settings
from pipelines.cleaning.cleaning_log import CleaningLog
from pipelines.cleaning.names import standardise_column, state_lookup

_MONTH_NUM = {name: i for i, name in enumerate(calendar.month_name) if name}


def clean_cpi(raw: pd.DataFrame, clog: CleaningLog) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean headline CPI: one row per (state, year, month, sector)."""
    ds = "cpi_mospi"
    cfg = get_settings()["cleaning"]
    df = raw.copy()
    df["month_num"] = df["month"].astype(str).str.strip().map(_MONTH_NUM)
    df["index"] = pd.to_numeric(df["index"], errors="coerce")
    df["inflation"] = pd.to_numeric(df["inflation"], errors="coerce")
    df["date"] = pd.to_datetime(dict(year=df["year"], month=df["month_num"], day=1), errors="coerce")

    # Rule: the source publishes two versions of some months (Jan-May 2013). Keep the version
    # consistent with the series itself: index(t) closest to index(t+12) / (1 + inflation(t+12)).
    df = resolve_duplicate_versions(df, clog)

    df, audit = standardise_column(df, "state", state_lookup(), ds, clog)

    # Rule: merged UTs (DNH + Daman & Diu) now share a name -> simple average per month/sector.
    key = ["state", "date", "sector"]
    merged = df.duplicated(key, keep=False)
    if merged.any():
        clog.record(ds, "MERGE_UT_SERIES", "aggregate",
                    "Averaged CPI of UTs merged in 2020 (DNH + Daman & Diu); unweighted approximation",
                    int(merged.sum()))
        agg = {c: "first" for c in df.columns if c not in key}
        agg.update({"index": "mean", "inflation": "mean"})
        df = df.groupby(key, as_index=False).agg(agg)

    lo, hi = cfg["cpi_index_range"]
    bad_idx = df["index"].notna() & ~df["index"].between(lo, hi)
    clog.record(ds, "RANGE_CPI_INDEX", "set_null", f"CPI index outside [{lo}, {hi}] (e.g. 0.0) -> NULL", int(bad_idx.sum()))
    df.loc[bad_idx, "index"] = np.nan

    lo, hi = cfg["cpi_inflation_range_pct"]
    bad_inf = df["inflation"].notna() & ~df["inflation"].between(lo, hi)
    clog.record(ds, "RANGE_CPI_INFLATION", "set_null", f"Inflation outside [{lo}, {hi}]% -> NULL", int(bad_inf.sum()))
    df.loc[bad_inf, "inflation"] = np.nan

    # Inflation is year-on-year, so it is undefined for the first 12 months of the series.
    # Where it is missing but both index values exist, recompute it.
    # Join on the date one year earlier (robust to missing months, unlike a positional shift).
    df = df.sort_values(["state", "sector", "date"]).reset_index(drop=True)
    year_ago = df[["state", "sector", "date", "index"]].rename(columns={"index": "index_prev"})
    year_ago["date"] = year_ago["date"] + pd.DateOffset(years=1)
    prev = df[["state", "sector", "date"]].merge(year_ago, on=["state", "sector", "date"], how="left")["index_prev"]
    recomputed = (df["index"] / prev - 1) * 100
    fill = df["inflation"].isna() & recomputed.notna()
    clog.record(ds, "RECOMPUTE_YOY_INFLATION", "impute",
                "Missing YoY inflation recomputed from index(t)/index(t-12)", int(fill.sum()))
    df.loc[fill, "inflation"] = recomputed[fill].round(2)

    provisional = df["status"].astype(str).str.contains(r"\*")
    clog.record(ds, "FLAG_PROVISIONAL", "flag", "Rows with status 'F*' flagged as provisional", int(provisional.sum()))
    df["is_provisional"] = provisional

    out = df.rename(columns={"index": "cpi_index", "inflation": "inflation_pct", "baseyear": "base_year"})
    out["sector"] = out["sector"].str.lower()
    return out[["state", "date", "year", "month_num", "sector", "cpi_index", "inflation_pct",
                "base_year", "is_provisional"]].reset_index(drop=True), audit


def resolve_duplicate_versions(df: pd.DataFrame, clog: CleaningLog) -> pd.DataFrame:
    """Keep one row per (raw state, date, sector) when the source has several versions.

    The row kept is the one whose index best matches the value implied by the
    same month one year later: index(t+12) / (1 + inflation(t+12) / 100).
    """
    key = ["state", "date", "sector"]
    dup = df.duplicated(key, keep=False)
    if not dup.any():
        return df
    nxt = df[["state", "date", "sector", "index", "inflation"]].copy()
    nxt["date"] = nxt["date"] - pd.DateOffset(years=1)
    nxt = nxt.drop_duplicates(key).rename(columns={"index": "idx_next", "inflation": "inf_next"})
    cand = df.loc[dup].assign(_row=df.index[dup]).merge(nxt, on=key, how="left")
    implied = cand["idx_next"] / (1 + cand["inf_next"] / 100)
    cand["gap"] = (cand["index"] - implied).abs().fillna(np.inf)
    keep_rows = cand.sort_values("gap", kind="stable").drop_duplicates(key)["_row"]
    drop = df.index[dup].difference(pd.Index(keep_rows))
    clog.record("cpi_mospi", "RESOLVE_DUPLICATE_VERSIONS", "drop",
                "Duplicate month versions: kept the row consistent with index(t+12)/(1+inflation(t+12))",
                len(drop))
    return df.drop(index=drop)


def clean_open_meteo(raw: pd.DataFrame, clog: CleaningLog) -> pd.DataFrame:
    """Type-fix Open-Meteo daily weather (already uses canonical state names)."""
    df = raw.rename(columns={"precipitation_sum": "rain_mm", "temperature_2m_max": "tmax_c",
                             "temperature_2m_min": "tmin_c"}).copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    neg = df["rain_mm"] < 0
    clog.record("open_meteo", "RANGE_RAIN", "set_null", "Negative precipitation -> NULL", int(neg.sum()))
    df.loc[neg, "rain_mm"] = np.nan
    df["source_note"] = "Open-Meteo ERA5 reanalysis at state-capital point (not a state average)"
    return df
