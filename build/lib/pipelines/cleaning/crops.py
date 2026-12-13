"""Cleaning rules for the DES crop area / production / yield file.

Output grain: one row per (crop_year, state, district_code, crop, season).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common.config import get_settings
from pipelines.cleaning.cleaning_log import CleaningLog
from pipelines.cleaning.names import standardise_column, state_lookup, tidy_display_name

DATASET = "crop_apy"
_MAD_TO_SD = 1.4826  # scales the median absolute deviation to a std-dev for normal data


def parse_crop_year(year_label: pd.Series) -> pd.Series:
    """Convert an agricultural-year label like '1997-1998' to its start year (1997).

    The kharif crop of agricultural year 1997-98 is sown with the 1997 monsoon,
    so the start year is the one that joins to rainfall.
    """
    return pd.to_numeric(year_label.astype(str).str.slice(0, 4), errors="coerce").astype("Int64")


def robust_z(values: pd.Series) -> pd.Series:
    """Robust z-score using median and MAD (resistant to the outliers it detects)."""
    median = values.median()
    mad = (values - median).abs().median()
    if not mad or np.isnan(mad):
        return pd.Series(0.0, index=values.index)
    return (values - median) / (_MAD_TO_SD * mad)


def clean_crops(raw: pd.DataFrame, clog: CleaningLog) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply all crop cleaning rules. Returns (clean frame, state-name audit)."""
    cfg = get_settings()["cleaning"]
    df = raw.copy()

    # Rule: drop "Total" season rows (they are sums of the season rows -> double counting).
    is_total = df["season"].eq(cfg["aggregate_season_label"])
    clog.record(DATASET, "DROP_TOTAL_SEASON", "drop",
                "Removed 'Total' season rows: they duplicate the sum of the season rows", int(is_total.sum()))
    df = df.loc[~is_total]

    # Rule: types and canonical columns.
    df = df.rename(columns={"state_name": "state", "district_name": "district", "crop_name": "crop",
                            "area": "area_ha", "production": "production_t", "yield": "yield_reported"})
    df["crop_year"] = parse_crop_year(df["year"])
    df["district"] = df["district"].map(tidy_display_name)
    df["season"] = df["season"].astype(str).str.strip()
    df["crop"] = df["crop"].astype(str).str.strip()
    clog.record(DATASET, "TYPE_CROP_YEAR", "derive",
                "Parsed '1997-1998' style labels to integer crop_year = start year", len(df))

    df, audit = standardise_column(df, "state", state_lookup(), DATASET, clog)

    # Rule: fibre crops are in bales -> convert to tonnes.
    for crop, kg in cfg["bale_crops_kg_per_bale"].items():
        mask = df["crop"].eq(crop) & df["production_t"].notna()
        df.loc[mask, "production_t"] = df.loc[mask, "production_t"] * kg / 1000.0
        clog.record(DATASET, "BALES_TO_TONNES", "convert",
                    f"{crop}: production reported in bales of {kg} kg; converted to tonnes", int(mask.sum()))

    # Rule: missing production means unknown yield, not zero yield.
    no_prod = df["production_t"].isna()
    clog.record(DATASET, "NULL_PRODUCTION_YIELD", "set_null",
                "Production missing -> yield set to NULL (source stores 0)", int(no_prod.sum()))

    # Rule: recompute yield from production / area for consistency (incl. bale crops).
    valid_area = df["area_ha"] >= cfg["min_area_ha"]
    df["yield_t_ha"] = np.where(valid_area & ~no_prod, df["production_t"] / df["area_ha"], np.nan)
    clog.record(DATASET, "TINY_AREA", "set_null",
                f"Area below {cfg['min_area_ha']} ha -> yield set to NULL (ratio is noise)", int((~valid_area).sum()))

    # Rule: zero production on positive area is ambiguous (crop failure vs. non-reporting).
    df["zero_production"] = df["production_t"].eq(0) & valid_area
    clog.record(DATASET, "FLAG_ZERO_PRODUCTION", "flag",
                "Flagged production == 0 with positive area; excluded from yield aggregates", int(df["zero_production"].sum()))
    df.loc[df["zero_production"], "yield_t_ha"] = np.nan

    # Rule: physically impossible yields -> NULL.
    impossible = df["yield_t_ha"] > cfg["max_yield_t_per_ha"]
    impossible &= ~df["crop"].isin(cfg["high_yield_crops_exempt"])
    clog.record(DATASET, "IMPOSSIBLE_YIELD", "set_null",
                f"Yield above {cfg['max_yield_t_per_ha']} t/ha for field crops -> NULL", int(impossible.sum()))
    df.loc[impossible, "yield_t_ha"] = np.nan

    # Rule: robust outlier flag within crop x state (kept, not dropped -> investigated in EDA).
    z = df.groupby(["crop", "state"])["yield_t_ha"].transform(robust_z)
    df["yield_outlier"] = z.abs() > cfg["yield_outlier_robust_z"]
    clog.record(DATASET, "FLAG_YIELD_OUTLIER", "flag",
                f"Flagged |robust z| > {cfg['yield_outlier_robust_z']} within crop x state (kept)",
                int(df["yield_outlier"].sum()))

    df["is_monsoon_season"] = df["season"].isin(cfg["monsoon_seasons"])
    df["is_kharif_focus_crop"] = df["crop"].isin(cfg["kharif_crops"])

    cols = ["crop_year", "state", "state_code", "district_code", "district", "crop", "crop_code", "crop_type",
            "season", "is_monsoon_season", "is_kharif_focus_crop", "area_ha", "production_t", "yield_t_ha",
            "yield_reported", "zero_production", "yield_outlier"]
    return df[cols].reset_index(drop=True), audit


def district_dimension(clean: pd.DataFrame, clog: CleaningLog) -> pd.DataFrame:
    """Build the district dimension (LGD code -> name, state) and check it is 1:1."""
    dim = clean[["district_code", "district", "state"]].drop_duplicates()
    conflicts = dim["district_code"].duplicated(keep=False)
    clog.record(DATASET, "DISTRICT_CODE_NAME_1TO1", "check",
                "District codes mapping to >1 name/state (0 = names consistent across years)", int(conflicts.sum()))
    return dim.sort_values(["state", "district"]).reset_index(drop=True)
