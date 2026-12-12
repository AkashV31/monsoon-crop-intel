"""Per-series ARIMA / ARIMAX baselines on log yield (classical time-series comparison).

Each state-crop series is fitted separately on years before the forecast year, with the
order chosen by AIC from a small configured set (with drift). ARIMAX adds the year's
monsoon departure as an exogenous regressor. Series are short (<= 25 points), so this is
expected to be noisy; it is included because the spec asks for it and to show why pooled
models help.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

log = logging.getLogger(__name__)


def forecast_one(log_y: pd.Series, order: tuple[int, int, int], exog: pd.Series | None = None,
                 exog_next: float | None = None) -> tuple[float, float]:
    """Fit one ARIMA on a contiguous yearly series; return (one-step log forecast, AIC)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ARIMA(log_y.to_numpy(), order=order, trend="t",
                    exog=None if exog is None else exog.to_numpy()).fit()
        fc = res.forecast(1, exog=None if exog is None else np.array([[exog_next]]))
    return float(fc[0]), float(res.aic)


def arima_forecasts(df: pd.DataFrame, test_years: list[int], orders: list[list[int]], min_obs: int,
                    all_years: pd.DataFrame) -> pd.DataFrame:
    """One-step forecasts for every (series, test year) in ``df``.

    ``all_years`` holds every observed yield of each series (including rows without full
    features), so the ARIMA history matches what was known at forecast time. Missing
    years inside the history break contiguity: only the most recent contiguous run is used.
    Missing exogenous rainfall (2020) is set to 0 % departure (normal) and documented.
    """
    out = []
    hist_all = all_years.sort_values("crop_year")
    for (state, crop), test_rows in df[df["crop_year"].isin(test_years)].groupby(["state", "crop"]):
        series = hist_all[(hist_all["state"] == state) & (hist_all["crop"] == crop)].set_index("crop_year")
        for _, row in test_rows.iterrows():
            t = int(row["crop_year"])
            h = series[series.index < t]
            # keep the trailing contiguous block of years
            years = h.index.to_numpy()
            if len(years) == 0:
                continue
            breaks = np.where(np.diff(years) != 1)[0]
            h = h.iloc[breaks[-1] + 1:] if len(breaks) else h
            if len(h) < min_obs or h.index.max() != t - 1:
                continue
            log_y = np.log(h["yield_t_ha"])
            exog = h["monsoon_dep_pct"].fillna(0.0) / 100
            best: dict[str, tuple[float, float]] = {}
            for order in orders:
                for kind in ("arima", "arimax"):
                    try:
                        if kind == "arima":
                            fc, aic = forecast_one(log_y, tuple(order))
                        else:
                            if pd.isna(row["monsoon_dep_pct"]):
                                continue
                            fc, aic = forecast_one(log_y, tuple(order), exog, row["monsoon_dep_pct"] / 100)
                    except Exception as exc:  # noqa: BLE001 - a failed fit just skips that order
                        log.debug("ARIMA %s %s %s %s failed: %s", state, crop, t, order, exc)
                        continue
                    if kind not in best or aic < best[kind][1]:
                        best[kind] = (fc, aic)
            out.append({"state": state, "crop": crop, "crop_year": t,
                        "pred_arima": np.exp(best["arima"][0]) if "arima" in best else np.nan,
                        "pred_arimax": np.exp(best["arimax"][0]) if "arimax" in best else np.nan})
    return pd.DataFrame(out)
