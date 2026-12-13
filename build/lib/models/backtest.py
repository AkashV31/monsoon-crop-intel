"""Expanding-window (rolling-origin) backtest.

For each test year T: fit every model on rows with crop_year < T, predict year T.
This mimics issuing a forecast each October with only the data available then.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from models.estimators import make_model
from pipelines.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET

log = logging.getLogger(__name__)

ML_MODELS = ["ridge", "random_forest", "xgboost"]


def eligible(df: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for training / testing: complete rainfall features and a known lag-1 yield."""
    return df[df["has_rain"] & df["lag1_yield"].notna()]


def to_yield(frame: pd.DataFrame, log_anom: np.ndarray) -> np.ndarray:
    """Convert a predicted log anomaly back to a yield forecast (t/ha)."""
    return frame["trend_forecast"].to_numpy() * np.exp(log_anom)


def backtest(df: pd.DataFrame, test_years: list[int], models: list[str] | None = None,
             params: dict[str, dict] | None = None, numeric_features: list[str] | None = None,
             suffix: str = "") -> pd.DataFrame:
    """Return test rows with one ``pred_<name><suffix>`` column per model plus the two naive baselines.

    ``numeric_features`` restricts the numeric inputs (for ablations such as "no rainfall")."""
    models = models or ML_MODELS
    data = eligible(df)
    feats = (numeric_features or NUMERIC_FEATURES) + CATEGORICAL_FEATURES
    folds = []
    for t in test_years:
        train, test = data[data["crop_year"] < t], data[data["crop_year"] == t].copy()
        if test.empty:
            log.warning("No eligible test rows for %d (no rainfall data for that year) - skipped", t)
            continue
        test["pred_persistence"] = test["lag1_yield"]
        test["pred_trend"] = test["trend_forecast"]
        for name in models:
            model = make_model(name, (params or {}).get(name), numeric_features)
            model.fit(train[feats], train[TARGET])
            test[f"pred_{name}{suffix}"] = to_yield(test, model.predict(test[feats]))
        log.info("Fold %d: train %d rows (%d-%d), test %d rows", t, len(train),
                 train["crop_year"].min(), train["crop_year"].max(), len(test))
        folds.append(test)
    return pd.concat(folds, ignore_index=True)
