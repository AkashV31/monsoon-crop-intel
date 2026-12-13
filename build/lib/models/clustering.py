"""K-Means clustering of states on rainfall climate, crop mix and yield behaviour."""

from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from common.config import get_settings

log = logging.getLogger(__name__)

CROP_GROUPS = {"Rice": "rice", "Maize": "coarse_cereals", "Bajra": "coarse_cereals", "Jowar": "coarse_cereals",
               "Arhar/Tur": "pulses", "Soyabean": "oilseeds", "Groundnut": "oilseeds", "Cotton(Lint)": "cotton"}


def state_profiles(con: duckdb.DuckDBPyConnection, features: pd.DataFrame) -> pd.DataFrame:
    """One row per state: climate, crop mix and yield-behaviour descriptors.

    ``features`` is the Phase 3 modelling table (its causal anomalies feed the sensitivity
    and volatility columns).
    """
    c = get_settings()["clustering"]
    lo, hi = c["recent_years"]
    rain = con.execute("""
        SELECT state, AVG(monsoon_normal_mm) AS monsoon_normal_mm,
               STDDEV_SAMP(monsoon_rain_mm) / AVG(monsoon_rain_mm) AS monsoon_cv
        FROM analytics.state_monsoon_rain WHERE source = 'imd_subdivision' GROUP BY state
    """).df()
    area = features[features["crop_year"].between(lo, hi)].copy()
    area["group"] = area["crop"].map(CROP_GROUPS)
    mix = area.groupby(["state", "group"])["area_ha"].mean().unstack(fill_value=0)
    mix = mix.div(mix.sum(axis=1), axis=0).add_prefix("share_")
    mix["log_kharif_area"] = np.log10(area.groupby(["state", "crop"])["area_ha"].mean().groupby("state").sum())

    beh = []
    for state, g in features[features["has_rain"]].groupby("state"):
        rho = spearmanr(g["monsoon_dep_pct"], g["target_log_anom"]).statistic if len(g) >= 15 else np.nan
        beh.append({"state": state, "rain_sensitivity_rho": rho, "yield_volatility": g["target_log_anom"].std()})
    prof = rain.merge(mix.reset_index(), on="state").merge(pd.DataFrame(beh), on="state")
    prof["log_monsoon_normal"] = np.log10(prof.pop("monsoon_normal_mm"))
    return prof.dropna().reset_index(drop=True)


def cluster_states(profiles: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler, KMeans]:
    """Fit K-Means for each k in the configured range, keep the best silhouette.

    Returns (profiles with ``cluster`` column, silhouette-by-k table, fitted scaler, fitted model).
    """
    c = get_settings()["clustering"]
    seed = get_settings()["modeling"]["random_seed"]
    cols = [col for col in profiles.columns if col != "state"]
    scaler = StandardScaler().fit(profiles[cols])
    x = scaler.transform(profiles[cols])
    scores, fits = [], {}
    for k in range(c["k_range"][0], min(c["k_range"][1], len(profiles) - 1) + 1):
        km = KMeans(n_clusters=k, n_init=c["n_init"], random_state=seed).fit(x)
        scores.append({"k": k, "silhouette": silhouette_score(x, km.labels_), "inertia": km.inertia_})
        fits[k] = km
    table = pd.DataFrame(scores)
    best_k = int(table.loc[table["silhouette"].idxmax(), "k"])
    log.info("Silhouette by k: %s -> best k=%d", table.round(3).to_dict("records"), best_k)
    out = profiles.copy()
    out["cluster"] = fits[best_k].labels_
    return out, table, scaler, fits[best_k]
