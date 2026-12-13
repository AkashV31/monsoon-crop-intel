"""Distribution drift between the training features and the features the API serves next.

* PSI (population stability index) on reference deciles - the usual credit-risk/ML-ops drift score.
* Two-sample Kolmogorov-Smirnov test - is the shape different, with a p-value.
* Share of serving rows outside the training min-max - where the model must extrapolate
  (tree models cannot extrapolate: they flatten at the edge of what they saw).
* Season anomaly for rainfall features. Every row of one season shares the same monsoon, so the rows are
  not independent draws and a row-level PSI flags almost any season. Instead the season's mean is ranked
  among the training seasons' means (percentile, z-score); beyond the training extremes = alert.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index of ``current`` against ``reference`` using reference quantile bins."""
    ref, cur = reference[np.isfinite(reference)], current[np.isfinite(current)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:                      # constant reference: any change is total drift
        return 0.0 if np.all(cur == ref[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def level(value: float, warn: float, alert: float) -> str:
    """Map a drift statistic to ok / warn / alert using the two thresholds."""
    if not np.isfinite(value):
        return "alert" if value == np.inf else "n/a"
    return "alert" if value >= alert else "warn" if value >= warn else "ok"


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame, features: list[str],
                  cfg: dict) -> pd.DataFrame:
    """One row per feature: PSI, KS statistic / p-value, out-of-range share, missing rates, status."""
    rows = []
    for f in features:
        ref = reference[f].to_numpy(dtype=float)
        cur = current[f].to_numpy(dtype=float)
        rf, cf = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
        p = psi(ref, cur, cfg["bins"])
        ks, pval = ks_2samp(rf, cf) if len(rf) and len(cf) else (np.nan, np.nan)
        lo, hi = (rf.min(), rf.max()) if len(rf) else (np.nan, np.nan)
        oor = float(np.mean((cf < lo) | (cf > hi))) if len(cf) else np.nan
        status = level(p, cfg["psi_warn"], cfg["psi_alert"])
        if status == "ok" and np.isfinite(oor) and oor >= cfg["out_of_range_warn"]:
            status = "warn"
        rows.append({"feature": f, "psi": p, "ks_stat": ks, "ks_pvalue": pval,
                     "ks_significant": bool(np.isfinite(pval) and pval < cfg["ks_alpha"]),
                     "ref_mean": float(np.mean(rf)) if len(rf) else np.nan,
                     "cur_mean": float(np.mean(cf)) if len(cf) else np.nan,
                     "out_of_range_share": oor,
                     "ref_missing": float(np.mean(~np.isfinite(ref))), "cur_missing": float(np.mean(~np.isfinite(cur))),
                     "n_ref": len(rf), "n_cur": len(cf), "status": status})
    return pd.DataFrame(rows)


def category_drift(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Unseen categories in serving data (the one-hot encoder would silently zero them)."""
    rows = []
    for c in columns:
        unseen = sorted(set(current[c].dropna()) - set(reference[c].dropna()))
        rows.append({"column": c, "unseen": unseen, "status": "alert" if unseen else "ok"})
    return pd.DataFrame(rows)


def season_anomaly(reference: pd.DataFrame, current: pd.DataFrame, features: list[str], year_col: str,
                   pct_warn: tuple[float, float]) -> pd.DataFrame:
    """Rank the current season's mean of each feature among the per-season means of the reference."""
    lo_p, hi_p = pct_warn
    rows = []
    for f in features:
        per_season = reference.groupby(year_col)[f].mean().dropna()
        cur = float(current[f].mean())
        if per_season.empty or not np.isfinite(cur):
            rows.append({"feature": f, "season_mean": cur, "status": "n/a"})
            continue
        pct = float(100 * (per_season < cur).mean())
        z = float((cur - per_season.mean()) / per_season.std(ddof=1)) if len(per_season) > 1 else float("nan")
        beyond = cur < per_season.min() or cur > per_season.max()
        status = "alert" if beyond else "warn" if (pct <= lo_p or pct >= hi_p) else "ok"
        rows.append({"feature": f, "season_mean": cur, "train_season_mean": float(per_season.mean()),
                     "train_min": float(per_season.min()), "train_max": float(per_season.max()),
                     "percentile": pct, "z": z, "n_seasons": len(per_season), "status": status})
    return pd.DataFrame(rows)
