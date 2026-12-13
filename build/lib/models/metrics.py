"""Forecast error metrics and a paired cluster bootstrap for model-vs-baseline comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y: np.ndarray, p: np.ndarray) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mape(y: np.ndarray, p: np.ndarray) -> float:
    """Mean absolute percentage error (%). Assumes y > 0 (yields are filtered to > 0)."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return float(100 * np.mean(np.abs(y - p) / y))


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """MAE, RMSE (t/ha) and MAPE (%) in one dict."""
    return {"MAE": mae(y, p), "RMSE": rmse(y, p), "MAPE": mape(y, p)}


def bootstrap_mape_diff(frame: pd.DataFrame, model_col: str, base_col: str, cluster_col: str,
                        reps: int, seed: int) -> tuple[float, float, float]:
    """Paired bootstrap of MAPE(model) - MAPE(baseline), resampling whole clusters
    (state-crop series) so correlated errors within a series are not treated as independent.

    Returns (point estimate, 2.5th percentile, 97.5th percentile) in percentage points.
    Negative = model better.
    """
    ape_m = (frame[model_col] - frame["yield_t_ha"]).abs() / frame["yield_t_ha"]
    ape_b = (frame[base_col] - frame["yield_t_ha"]).abs() / frame["yield_t_ha"]
    diff = pd.DataFrame({"c": frame[cluster_col].to_numpy(), "d": (ape_m - ape_b).to_numpy(), "n": 1})
    per = diff.groupby("c").agg(d=("d", "sum"), n=("n", "sum"))
    d, n = per["d"].to_numpy(), per["n"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(reps, len(per)))
    boots = 100 * d[idx].sum(axis=1) / n[idx].sum(axis=1)
    point = 100 * d.sum() / n.sum()
    return float(point), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def mdape(y: np.ndarray, p: np.ndarray) -> float:
    """Median absolute percentage error (%), robust to a few crop-failure years."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return float(100 * np.median(np.abs(y - p) / y))


def area_wape(y: np.ndarray, p: np.ndarray, area: np.ndarray) -> float:
    """Area-weighted absolute percentage error (%): sum(area*|y-p|) / sum(area*y).
    Equals the production error as a share of production, so big states count more."""
    y, p, a = (np.asarray(v, dtype=float) for v in (y, p, area))
    return float(100 * np.sum(a * np.abs(y - p)) / np.sum(a * y))


def full_score(frame: pd.DataFrame, pred_col: str) -> dict[str, float]:
    """All reported metrics for one prediction column of a backtest frame."""
    y, p = frame["yield_t_ha"], frame[pred_col]
    return {**score(y, p), "MdAPE": mdape(y, p), "Area-WAPE": area_wape(y, p, frame["area_ha"])}
