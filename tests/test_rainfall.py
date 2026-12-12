"""Rainfall cleaning tests. All inputs are SYNTHETIC."""

import numpy as np
import pandas as pd

from pipelines.cleaning.rainfall import (
    MONTHS,
    SOURCE_CALIBRATED,
    SOURCE_SUBDIVISION,
    SOURCE_UNCALIBRATED,
    clean_imd_state_daily,
    clean_subdivision,
    fit_calibration,
    fit_ratio,
    monthly_from_daily,
    state_from_subdivisions,
    stitch_state_monthly,
)


def _daily(days: int, month: int = 7, value: float = 10.0) -> pd.DataFrame:
    dates = pd.date_range(f"2015-{month:02d}-01", periods=days, freq="D")
    return pd.DataFrame({"state": "Kerala", "date": dates, "rain_mm": value, "normal_mm": 5.0})


def test_monthly_full_coverage_sums(clog) -> None:
    out = monthly_from_daily(_daily(31), clog)
    assert np.isclose(out["rain_mm"].iloc[0], 310.0)
    assert np.isclose(out["normal_mm"].iloc[0], 155.0)


def test_monthly_partial_coverage_is_scaled(clog) -> None:
    out = monthly_from_daily(_daily(28), clog)          # 28/31 days >= 80%
    assert np.isclose(out["rain_mm"].iloc[0], 10.0 * 31)


def test_monthly_low_coverage_is_null(clog) -> None:
    out = monthly_from_daily(_daily(10), clog)          # 10/31 days < 80%
    assert np.isnan(out["rain_mm"].iloc[0])


def test_daily_drops_exact_duplicates_and_merges_uts(clog) -> None:
    raw = pd.DataFrame({
        "date": ["2015-07-01"] * 4,
        "state_name": ["Kerala", "Kerala", "Dadra And Nagar Haveli", "Daman And Diu"],
        "state_code": [1, 1, 2, 3], "id": [0, 1, 2, 3],
        "actual": [5.0, 5.0, 10.0, 20.0], "normal": [4.0, 4.0, 1.0, 1.0], "rfs": 0.0, "deviation": 0.0,
    })
    out, _ = clean_imd_state_daily(raw, clog)
    assert len(out) == 2
    merged = out[out["state"] == "Dadra and Nagar Haveli and Daman and Diu"]
    assert np.isclose(merged["rain_mm"].iloc[0], 15.0)


def test_subdivision_wide_to_long_with_typo(clog) -> None:
    wide = pd.DataFrame({"SUBDIVISION": ["MATATHWADA"], "YEAR": [2001],
                         **{m: [float(i)] for i, m in enumerate(MONTHS)}, "ANNUAL": [66.0]})
    wide.loc[0, "JUL"] = -5.0                            # impossible negative value
    out, _ = clean_subdivision(wide, clog)
    assert len(out) == 12 and set(out["subdivision"]) == {"Marathwada"}
    assert np.isnan(out.loc[out["month"] == 7, "rain_mm"].iloc[0])


def test_fit_ratio_recovers_scale_and_ignores_nan() -> None:
    x = np.array([10.0, 20.0, 30.0, np.nan])
    assert np.isclose(fit_ratio(x, 1.5 * x), 1.5)
    assert np.isnan(fit_ratio(np.zeros(3), np.ones(3)))


# ---------------------------------------------------------------- Option C stitching (SYNTHETIC)
def _synthetic_subdivisions() -> pd.DataFrame:
    """SYNTHETIC monthly rain for Rajasthan's two subdivisions, 1961-2017."""
    rows = []
    for year in range(1961, 2018):
        for month in range(1, 13):
            wet = 100.0 if month in (6, 7, 8, 9) else 10.0
            rows.append(("West Rajasthan", year, month, wet))
            rows.append(("East Rajasthan", year, month, 2 * wet))
    return pd.DataFrame(rows, columns=["subdivision", "year", "month", "rain_mm"])


def test_state_from_subdivisions_equal_weight_and_incomplete(clog) -> None:
    sub = _synthetic_subdivisions()
    sub = sub[~((sub["subdivision"] == "East Rajasthan") & (sub["year"] == 2000) & (sub["month"] == 7))]
    state = state_from_subdivisions(sub, clog)
    raj = state[state["state"] == "Rajasthan"].set_index(["year", "month"])
    assert np.isclose(raj.loc[(2001, 7), "rain_mm"], 150.0)        # mean of 100 and 200
    assert np.isclose(raj.loc[(2001, 7), "normal_mm"], 150.0)      # 1961-2010 mean
    assert np.isnan(raj.loc[(2000, 7), "rain_mm"])                  # one member missing -> NULL
    assert np.isclose(raj.loc[(2000, 7), "normal_mm"], 150.0)      # normal still defined


def _synthetic_daily_monthly(scale: float, years: range) -> pd.DataFrame:
    """SYNTHETIC daily-file monthly series = subdivision series / scale (i.e. biased low)."""
    rows = [("Rajasthan", y, m, (150.0 if m in (6, 7, 8, 9) else 15.0) / scale, 999.0, 1.0)
            for y in years for m in range(1, 13)]
    return pd.DataFrame(rows, columns=["state", "year", "month", "rain_mm", "normal_mm", "day_coverage"])


def test_calibration_corrects_biased_daily_series(clog) -> None:
    state = state_from_subdivisions(_synthetic_subdivisions(), clog)
    daily = _synthetic_daily_monthly(scale=2.0, years=range(2009, 2024))
    ratios, validation = fit_calibration(daily, state, clog)
    assert np.allclose(ratios["ratio"], 2.0)
    v = validation.iloc[0]
    assert v["holdout_mape_raw_pct"] > 40 and v["holdout_mape_calibrated_pct"] < 1e-6
    assert not v["low_confidence"]

    out = stitch_state_monthly(daily, state, ratios, validation, clog)
    raj = out[out["state"] == "Rajasthan"].set_index(["year", "month"])
    assert raj.loc[(2017, 7), "source"] == SOURCE_SUBDIVISION
    assert raj.loc[(2018, 7), "source"] == SOURCE_CALIBRATED
    assert np.isclose(raj.loc[(2018, 7), "rain_mm"], 150.0)        # bias removed
    assert np.isclose(raj.loc[(2018, 7), "normal_mm"], 150.0)      # subdivision normal, not 999
    assert not raj["low_confidence"].any()


def test_stitch_without_subdivision_is_marked_uncalibrated(clog) -> None:
    daily = _synthetic_daily_monthly(scale=2.0, years=range(2009, 2011))
    out = stitch_state_monthly(daily, None, None, None, clog)
    assert (out["source"] == SOURCE_UNCALIBRATED).all() and out["low_confidence"].all()
