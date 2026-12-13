"""Model factories. Every model predicts the log anomaly vs the causal trend; the yield
forecast is ``trend_forecast * exp(predicted anomaly)``. Hyper-parameters come from config."""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from common.config import get_settings
from pipelines.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def _preprocessor(scale: bool, numeric_features: list[str]) -> ColumnTransformer:
    numeric = [SimpleImputer(strategy="median", add_indicator=True)]
    if scale:
        numeric.append(StandardScaler())
    return ColumnTransformer([
        ("num", make_pipeline(*numeric), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    ])


def make_model(name: str, params: dict[str, Any] | None = None, numeric_features: list[str] | None = None) -> Pipeline:
    """Build a fresh, unfitted model pipeline by name: ridge | random_forest | xgboost.

    ``numeric_features`` defaults to every numeric feature; pass a subset for ablations."""
    numeric_features = numeric_features or NUMERIC_FEATURES
    m = get_settings()["modeling"]
    seed = m["random_seed"]
    if name == "ridge":
        est = Ridge(alpha=(params or {}).get("alpha", m["ridge_alpha"]))
        return Pipeline([("prep", _preprocessor(scale=True, numeric_features=numeric_features)), ("model", est)])
    if name == "random_forest":
        est = RandomForestRegressor(**{**m["random_forest"], **(params or {})}, random_state=seed, n_jobs=-1)
        return Pipeline([("prep", _preprocessor(scale=False, numeric_features=numeric_features)), ("model", est)])
    if name == "xgboost":
        est = XGBRegressor(**{**m["xgboost"], **(params or {})}, random_state=seed, n_jobs=-1,
                           objective="reg:squarederror")
        return Pipeline([("prep", _preprocessor(scale=False, numeric_features=numeric_features)), ("model", est)])
    raise ValueError(f"Unknown model {name!r}")
