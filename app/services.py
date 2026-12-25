"""Read-only serving layer shared by the API: yield forecasts, drought risk, clusters, KPIs.

Everything is read from the DuckDB warehouse (read-only connection) and the Phase 3/4 model
artifacts. Features for a forecast are rebuilt with the *same* causal rules as training
(pipelines.features): the trend is fitted only on years before the forecast year.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd

from common.config import PROJECT_ROOT, get_settings, path
from models.fuzzy_drought import FuzzyDroughtModel, risk_band
from pipelines.features import MONTHS, NUMERIC_FEATURES, causal_trend, load_base

log = logging.getLogger(__name__)


class NotFoundError(LookupError):
    """Requested state / crop / year is not in the data. Message is safe to show."""


class BadRequestError(ValueError):
    """Inputs are out of range or inconsistent. Message is safe to show."""


def connect() -> duckdb.DuckDBPyConnection:
    """Open a read-only warehouse connection with file/network access disabled."""
    return duckdb.connect(str(path("warehouse")), read_only=True,
                          config={"enable_external_access": False})


def query(sql: str, params: list | None = None) -> pd.DataFrame:
    """Run one parameterised query on a short-lived read-only connection."""
    con = connect()
    try:
        return con.execute(sql, params or []).df()
    finally:
        con.close()


@dataclass
class Forecast:
    """One yield forecast as returned by the API (see YieldResponse)."""
    state: str
    crop: str
    crop_year: int
    predicted_yield_t_ha: float
    trend_yield_t_ha: float
    last_year_yield_t_ha: float | None
    actual_yield_t_ha: float | None
    monsoon_dep_pct: float
    rain_source: str                 # observed | scenario
    in_training_data: bool
    model: str
    backtest_mape_pct: float | None  # this model's out-of-sample MAPE for this crop, 2015-2022
    notes: list[str]


class YieldService:
    """Loads the shipped model once and answers forecast requests."""

    def __init__(self) -> None:
        s = get_settings()
        self.cfg, self.fcfg = s["serving"], s["features"]
        art = PROJECT_ROOT / s["modeling"]["artifacts_dir"]
        self.model = joblib.load(art / self.cfg["yield_model"])
        cols = self.cfg["backtest_column"]
        # Full yield history (same source and filters as training); only series that were modelled.
        con = connect()
        try:
            base = load_base(con)[["state", "crop", "crop_year", "yield_t_ha"]]
        finally:
            con.close()
        modelled = query("SELECT DISTINCT state, crop FROM analytics.model_features")
        self.history = base.merge(modelled, on=["state", "crop"])
        self.train_max_year = int(query("SELECT MAX(crop_year) FROM analytics.model_features").iloc[0, 0])
        bt = query(f"SELECT crop, yield_t_ha, {cols} AS pred FROM analytics.model_backtest_phase4")
        self.crop_mape = (100 * (bt["pred"] - bt["yield_t_ha"]).abs() / bt["yield_t_ha"]).groupby(bt["crop"]).mean()
        dep = query("SELECT state, year, month, rain_mm, normal_mm FROM clean.rain_state_monthly "
                    "WHERE month BETWEEN 6 AND 9")
        dep["dep"] = 100 * (dep["rain_mm"] / dep["normal_mm"].where(dep["normal_mm"] > 0) - 1)
        self.monthly = dep.pivot_table(index=["state", "year"], columns="month", values="dep")
        self.seasonal = query("SELECT state, year, monsoon_departure_pct FROM analytics.state_monsoon_rain") \
            .set_index(["state", "year"])["monsoon_departure_pct"]

    def series(self) -> pd.DataFrame:
        """State-crop pairs the model can forecast, with their year range."""
        return (self.history.groupby(["state", "crop"])["crop_year"].agg(["min", "max"])
                .reset_index().rename(columns={"min": "first_year", "max": "last_year"}))

    def yield_history(self, state: str, crop: str) -> pd.DataFrame:
        """Observed yields for one state-crop series, oldest first."""
        g = self.history[(self.history.state == state) & (self.history.crop == crop)]
        if g.empty:
            raise NotFoundError(f"No modelled series for {crop} in {state}.")
        return g[["crop_year", "yield_t_ha"]].sort_values("crop_year").round(3)

    def _observed_rain(self, state: str, year: int) -> dict[str, float] | None:
        if (state, year) not in self.seasonal.index or pd.isna(self.seasonal.loc[(state, year)]):
            return None
        out = {"monsoon_dep_pct": float(self.seasonal.loc[(state, year)])}
        months = self.monthly.loc[(state, year)] if (state, year) in self.monthly.index else pd.Series(dtype=float)
        for m, name in MONTHS.items():
            out[f"{name}_dep_pct"] = float(months.get(m, np.nan))
        return out

    def feature_row(self, state: str, crop: str, crop_year: int,
                    monsoon_dep_pct: float | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Model input row for one state-crop-year, built with the training rules, plus context.

        Shared by :meth:`forecast` and the drift monitor, so what is monitored is exactly what is served.
        """
        f = self.fcfg
        g = self.history[(self.history.state == state) & (self.history.crop == crop)].sort_values("crop_year")
        if g.empty:
            raise NotFoundError(f"No modelled series for {crop} in {state}. See /meta/series for valid pairs.")
        first, last = int(g.crop_year.min()), int(g.crop_year.max())
        horizon = last + self.cfg["forecast_horizon_years"]
        if not first < crop_year <= horizon:
            raise BadRequestError(f"crop_year must be between {first + 1} and {horizon} for {crop} in {state}.")

        # Yield history: the trend and lags see only years before crop_year, exactly as in training.
        years, logy = g.crop_year.to_numpy(), np.log(g.yield_t_ha.to_numpy(dtype=float))
        fit = causal_trend(years, logy, crop_year, f["trend_window_years"], f["min_history_years"])
        if fit is None:
            raise BadRequestError(f"Fewer than {f['min_history_years']} prior years of yield for this series.")
        log_trend, slope, sd = fit
        by_year = dict(zip(years.tolist(), logy.tolist(), strict=True))
        lag1, lag2 = by_year.get(crop_year - 1, np.nan), by_year.get(crop_year - 2, np.nan)

        # Rainfall: a what-if value wins over observed rain; with neither there is nothing to forecast from.
        notes: list[str] = []
        lo, hi = f["departure_clip_pct"]
        observed = self._observed_rain(state, crop_year)
        if monsoon_dep_pct is not None:
            slo, shi = self.cfg["scenario_departure_range"]
            if not slo <= monsoon_dep_pct <= shi:
                raise BadRequestError(f"monsoon_dep_pct must be between {slo} and {shi}.")
            rain = {"monsoon_dep_pct": float(monsoon_dep_pct)}
            rain.update({f"{m}_dep_pct": float(monsoon_dep_pct) for m in MONTHS.values()})
            source = "scenario"
            notes.append("Scenario: every Jun-Sep month is assumed to have the same departure as the season.")
        elif observed is not None:
            rain, source = observed, "observed"
        else:
            raise BadRequestError(f"No observed monsoon rainfall for {state} in {crop_year}; "
                                  "pass monsoon_dep_pct for a scenario.")
        # Assemble the row in training column order. Missing values stay NaN: the model pipeline imputes them.
        prev = self.seasonal.get((state, crop_year - 1), np.nan)
        x = {"trend_slope": slope, "lag1_gap": lag1 - log_trend, "lag2_gap": lag2 - log_trend,
             "hist_resid_sd": sd,
             "n_history": int(((years < crop_year) & (years >= crop_year - f["trend_window_years"])).sum()),
             **{k: float(np.clip(v, lo, hi)) for k, v in rain.items()},
             "monsoon_dep_prev_pct": float(np.clip(prev, lo, hi)) if pd.notna(prev) else np.nan,
             "crop": crop, "state": state}
        x["deficit_flag"] = float(x["monsoon_dep_pct"] <= f["deficit_threshold_pct"])
        row = pd.DataFrame([x])[NUMERIC_FEATURES + ["crop", "state"]]
        ctx = {"log_trend": log_trend, "lag1": lag1, "actual": by_year.get(crop_year), "rain_source": source,
               "monsoon_dep_pct": rain["monsoon_dep_pct"], "notes": notes}
        return row, ctx

    def forecast(self, state: str, crop: str, crop_year: int,
                 monsoon_dep_pct: float | None = None) -> Forecast:
        """Forecast yield for one state-crop-year. ``monsoon_dep_pct`` overrides observed rain (what-if)."""
        row, c = self.feature_row(state, crop, crop_year, monsoon_dep_pct)
        anomaly = float(self.model.predict(row)[0])   # predicted log(yield / trend), so yield = trend * exp(anomaly)
        lag1, actual, notes = c["lag1"], c["actual"], c["notes"]
        in_train = crop_year <= self.train_max_year and actual is not None
        if in_train:
            notes.append("This year was in the model's training data, so the prediction is in-sample "
                         "(optimistic). Out-of-sample accuracy is the backtest MAPE.")
        mape = self.crop_mape.get(crop)
        return Forecast(
            state=state, crop=crop, crop_year=crop_year,
            predicted_yield_t_ha=round(float(np.exp(c["log_trend"] + anomaly)), 3),
            trend_yield_t_ha=round(float(np.exp(c["log_trend"])), 3),
            last_year_yield_t_ha=round(float(np.exp(lag1)), 3) if np.isfinite(lag1) else None,
            actual_yield_t_ha=round(float(np.exp(actual)), 3) if actual is not None else None,
            monsoon_dep_pct=round(c["monsoon_dep_pct"], 1), rain_source=c["rain_source"], in_training_data=in_train,
            model=self.cfg["yield_model_label"],
            backtest_mape_pct=round(float(mape), 1) if mape is not None and np.isfinite(mape) else None,
            notes=notes)

    def next_season(self) -> int:
        """First crop year with no observed yield yet (the season the service forecasts ahead)."""
        return int(self.history["crop_year"].max()) + self.cfg["forecast_horizon_years"]

    def forecast_all(self, crop_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Forecasts and feature rows for every modelled series in ``crop_year`` (skips series that can't be scored)."""
        preds, feats = [], []
        for r in self.series().itertuples(index=False):
            try:
                row, _ = self.feature_row(r.state, r.crop, crop_year)
                fc = self.forecast(r.state, r.crop, crop_year)
            except (BadRequestError, NotFoundError) as e:
                log.debug("skip %s/%s %d: %s", r.state, r.crop, crop_year, e)
                continue
            feats.append(row)
            preds.append(fc.__dict__)
        cols = list(Forecast.__dataclass_fields__)
        return (pd.DataFrame(preds, columns=cols),
                pd.concat(feats, ignore_index=True) if feats else pd.DataFrame(columns=NUMERIC_FEATURES))


# ------------------------------------------------------------------ drought risk & clusters
@lru_cache(maxsize=1)
def fuzzy_model() -> FuzzyDroughtModel:
    """Build the fuzzy drought model from settings.yaml."""
    return FuzzyDroughtModel.from_config()


def drought_risk(state: str | None, year: int | None) -> pd.DataFrame:
    """Stored drought-risk scores, optionally filtered by state and/or year."""
    filters = {"state = ?": state, "year = ?": year}
    active = {clause: value for clause, value in filters.items() if value is not None}
    where = f"WHERE {' AND '.join(active)}" if active else ""   # fixed text only; values go in as parameters
    df = query(f"SELECT * FROM analytics.drought_risk {where} ORDER BY year DESC, risk_score DESC", list(active.values()))
    if df.empty:
        raise NotFoundError("No drought-risk rows for that state / year.")
    return df


def drought_scenario(seasonal_dep: float, worst_month_dep: float, sensitivity: float | None,
                     state: str | None) -> dict[str, Any]:
    """Score a what-if rainfall scenario with the fuzzy model. Sensitivity can come from the state."""
    if sensitivity is None:
        if not state:
            raise BadRequestError("Give either sensitivity or state.")
        s = query("SELECT sensitivity FROM analytics.drought_risk WHERE state = ? ORDER BY year DESC LIMIT 1", [state])
        if s.empty:
            raise NotFoundError(f"Unknown state '{state}'.")
        sensitivity = float(s.iloc[0, 0])
    m = fuzzy_model()
    score = float(m.score(seasonal_dep, worst_month_dep, sensitivity))
    return {"seasonal_dep": seasonal_dep, "worst_month_dep": worst_month_dep, "sensitivity": round(sensitivity, 3),
            "risk_score": round(score, 1), "risk_band": risk_band(score),
            "memberships": {n: m.fuzzify(n, v) for n, v in
                            (("seasonal_departure", seasonal_dep), ("worst_month_departure", worst_month_dep),
                             ("sensitivity", sensitivity))}}


def clusters(state: str | None = None) -> pd.DataFrame:
    """State clusters; with a state, only the members of that state's cluster."""
    df = query("SELECT * FROM analytics.state_clusters ORDER BY cluster, state")
    if state:
        hit = df[df.state == state]
        if hit.empty:
            raise NotFoundError(f"'{state}' was not clustered (too little kharif data).")
        return df[df.cluster == int(hit.cluster.iloc[0])]
    return df


# ------------------------------------------------------------------ dashboard data
def kpis() -> dict[str, Any]:
    """Latest-season counts and model error for the dashboard header."""
    latest = int(query("SELECT MAX(year) FROM analytics.state_monsoon_rain").iloc[0, 0])
    rain = query("SELECT imd_category, COUNT(*) n FROM analytics.state_monsoon_rain WHERE year = ? GROUP BY 1",
                 [latest]).set_index("imd_category")["n"]
    risk = query("SELECT risk_band, COUNT(*) n FROM analytics.drought_risk WHERE year = ? GROUP BY 1",
                 [latest]).set_index("risk_band")["n"]
    crop_year = int(query("SELECT MAX(crop_year) FROM analytics.national_crop_totals").iloc[0, 0])
    rice = query("SELECT crop_year, yield_t_ha FROM analytics.national_crop_totals WHERE crop = 'Rice' "
                 "AND crop_year IN (?, ?) ORDER BY 1", [crop_year - 1, crop_year])
    return {
        "latest_rain_year": latest,
        "states_deficient": int(rain.get("Deficient", 0) + rain.get("Large Deficient", 0)),
        "states_with_rain": int(rain.sum()),
        "states_high_or_severe_risk": int(risk.get("high", 0) + risk.get("severe", 0)),
        "latest_crop_year": crop_year,
        "rice_yield_t_ha": round(float(rice.yield_t_ha.iloc[-1]), 2) if len(rice) else None,
        "rice_yield_change_pct": round(float(100 * (rice.yield_t_ha.iloc[-1] / rice.yield_t_ha.iloc[0] - 1)), 1)
        if len(rice) == 2 else None,
    }


def rainfall(state: str | None) -> pd.DataFrame:
    """Monsoon rainfall by year for one state, or the all-state mean when state is None."""
    if state:
        return query("SELECT year, monsoon_rain_mm, monsoon_normal_mm, monsoon_departure_pct, imd_category, "
                     "source AS rain_source FROM analytics.state_monsoon_rain WHERE state = ? ORDER BY year", [state])
    return query("SELECT year, ROUND(AVG(monsoon_departure_pct), 2) AS mean_departure_pct, "
                 "COUNT(*) FILTER (WHERE imd_category IN ('Deficient','Large Deficient')) AS states_deficient, "
                 "COUNT(*) AS states FROM analytics.state_monsoon_rain GROUP BY year ORDER BY year")


def model_comparison() -> pd.DataFrame:
    """Out-of-sample 2015-2022 metrics of every model, read from the Phase 3/4 results files."""
    res = PROJECT_ROOT / get_settings()["modeling"]["results_dir"]
    df = pd.read_csv(res / "phase4_results.csv")   # Phase 4 table includes every Phase 3 model too
    return df[["model", "MAE", "RMSE", "MAPE", "MdAPE", "Area-WAPE"]].round(3)


def states() -> list[str]:
    """All states and union territories, sorted. Leaves out the 'All India' row that only CPI uses."""
    return query("SELECT state FROM clean.dim_state WHERE type <> 'Aggregate' ORDER BY 1")["state"].tolist()
