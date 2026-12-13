"""Model performance over time: per-year backtest error and live error on logged forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from models.metrics import mape


def yearly_backtest(bt: pd.DataFrame, model_col: str, baseline_col: str) -> pd.DataFrame:
    """MAPE per test year for the shipped model and the naive baseline it must beat."""
    out = []
    for year, g in bt.groupby("crop_year"):
        out.append({"crop_year": int(year), "n": len(g),
                    "model_mape": mape(g.yield_t_ha, g[model_col]),
                    "baseline_mape": mape(g.yield_t_ha, g[baseline_col])})
    df = pd.DataFrame(out)
    df["beats_baseline"] = df.model_mape < df.baseline_mape
    return df


def degradation(current_mape: float, reference_mape: float, warn: float, alert: float) -> tuple[float, str]:
    """Ratio of current to reference error and its status."""
    if not (np.isfinite(current_mape) and np.isfinite(reference_mape) and reference_mape > 0):
        return float("nan"), "n/a"
    r = current_mape / reference_mape
    return r, "alert" if r >= alert else "warn" if r >= warn else "ok"


def live_performance(forecast_log: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    """Join logged forecasts (made before actuals existed) to actual yields published later.

    Only the *first* forecast logged for each state-crop-year is scored, so re-running the refresh
    after actuals arrive can never grade a forecast that already saw them.
    """
    if forecast_log.empty:
        return pd.DataFrame(columns=["state", "crop", "crop_year", "predicted_yield_t_ha", "yield_t_ha", "ape"])
    first = (forecast_log.sort_values("logged_at")
             .drop_duplicates(["state", "crop", "crop_year"], keep="first"))
    j = first.merge(actuals, on=["state", "crop", "crop_year"], how="inner")
    j["ape"] = 100 * (j.predicted_yield_t_ha - j.yield_t_ha).abs() / j.yield_t_ha
    return j
