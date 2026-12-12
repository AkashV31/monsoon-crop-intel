"""Monitoring and refresh logic. All data here is SYNTHETIC (random numbers / tiny frames)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from monitoring.drift import category_drift, feature_drift, psi, season_anomaly
from monitoring.performance import degradation, live_performance, yearly_backtest
from pipelines import refresh

CFG = {"bins": 10, "psi_warn": 0.1, "psi_alert": 0.25, "ks_alpha": 0.01, "out_of_range_warn": 0.1}


# ------------------------------------------------------------------ drift
def test_psi_same_distribution_is_near_zero_and_shift_is_large():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 5000)) < 0.02
    assert psi(ref, rng.normal(1.0, 1, 5000)) > 0.25


def test_psi_handles_missing_values_and_constant_reference():
    assert np.isnan(psi(np.array([np.nan]), np.array([1.0])))
    assert psi(np.ones(10), np.ones(5)) == 0.0
    assert psi(np.ones(10), np.array([2.0])) == np.inf


def test_feature_drift_flags_shift_and_out_of_range():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 2000), "b": rng.normal(0, 1, 2000)})
    cur = pd.DataFrame({"a": rng.normal(0, 1, 300), "b": rng.normal(3, 1, 300)})
    out = feature_drift(ref, cur, ["a", "b"], CFG).set_index("feature")
    assert out.loc["a", "status"] == "ok"
    assert out.loc["b", "status"] == "alert" and out.loc["b", "ks_significant"]
    assert out.loc["b", "out_of_range_share"] > 0.05


def test_season_anomaly_ranks_season_mean_among_training_seasons():
    ref = pd.DataFrame({"year": np.repeat(range(2000, 2020), 5),
                        "rain": np.repeat(np.linspace(-20, 20, 20), 5)})
    def status(v):
        return season_anomaly(ref, pd.DataFrame({"rain": [v] * 5}), ["rain"], "year", (5, 95)).status.iloc[0]
    assert status(0.0) == "ok"
    assert status(-19.0) == "warn"      # inside the range but below the 5th percentile
    assert status(-45.0) == "alert"     # beyond anything seen in training


def test_unseen_category_is_an_alert():
    out = category_drift(pd.DataFrame({"crop": ["Rice"]}), pd.DataFrame({"crop": ["Rice", "Wheat"]}), ["crop"])
    assert out.status.iloc[0] == "alert" and out.unseen.iloc[0] == ["Wheat"]


# ------------------------------------------------------------------ performance
def test_degradation_thresholds():
    assert degradation(18, 18, 1.25, 1.5) == (1.0, "ok")
    assert degradation(23, 18, 1.25, 1.5)[1] == "warn"
    assert degradation(30, 18, 1.25, 1.5)[1] == "alert"
    assert degradation(np.nan, 18, 1.25, 1.5)[1] == "n/a"


def test_yearly_backtest_compares_to_baseline():
    bt = pd.DataFrame({"crop_year": [2020, 2020, 2021], "yield_t_ha": [2.0, 4.0, 1.0],
                       "m": [2.0, 4.0, 2.0], "naive": [1.0, 4.0, 1.0]})
    y = yearly_backtest(bt, "m", "naive").set_index("crop_year")
    assert y.loc[2020, "beats_baseline"] and not y.loc[2021, "beats_baseline"]


def test_live_performance_scores_only_the_first_logged_forecast():
    flog = pd.DataFrame({"state": ["A", "A"], "crop": ["Rice", "Rice"], "crop_year": [2023, 2023],
                         "predicted_yield_t_ha": [2.0, 3.0], "logged_at": ["2024-01-01", "2025-06-01"]})
    actual = pd.DataFrame({"state": ["A"], "crop": ["Rice"], "crop_year": [2023], "yield_t_ha": [2.5]})
    live = live_performance(flog, actual)
    assert len(live) == 1 and live.predicted_yield_t_ha.iloc[0] == 2.0
    assert live.ape.iloc[0] == pytest.approx(20.0)
    assert live_performance(pd.DataFrame(), actual).empty


# ------------------------------------------------------------------ refresh
@pytest.mark.parametrize("before,after,mode,expected", [
    ({"crop_max_year": 2022, "monsoon_max_year": 2023}, {"crop_max_year": 2022, "monsoon_max_year": 2023}, "auto", False),
    ({"crop_max_year": 2022, "monsoon_max_year": 2023}, {"crop_max_year": 2023, "monsoon_max_year": 2023}, "auto", True),
    ({"crop_max_year": 2022, "monsoon_max_year": 2023}, {"crop_max_year": 2022, "monsoon_max_year": 2024}, "auto", True),
    ({}, {"crop_max_year": 2022, "monsoon_max_year": 2023}, "auto", True),
    ({"crop_max_year": 2022}, {"crop_max_year": 2023}, "never", False),
    ({"crop_max_year": 2022}, {"crop_max_year": 2022}, "always", True),
])
def test_retrain_decision(before, after, mode, expected):
    assert refresh.needs_retrain(before, after, mode)[0] is expected


def test_failed_quality_checks_restore_the_previous_warehouse(tmp_path, monkeypatch):
    """SYNTHETIC warehouse file: the pipeline 'fails' its checks after corrupting it; refresh must roll back."""
    import duckdb

    from common.config import get_settings
    from pipelines import run_pipeline

    db = tmp_path / "wh.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE t AS SELECT 42 AS v")
    con.close()
    s = get_settings()
    monkeypatch.setattr(refresh, "path", lambda key: db)
    monkeypatch.setitem(s, "monitoring", {**s["monitoring"], "dir": str(tmp_path / "mon")})

    def bad_pipeline():
        c = duckdb.connect(str(db))
        c.execute("UPDATE t SET v = -1")
        c.close()
        return 1                                   # = data-quality error
    monkeypatch.setattr(run_pipeline, "main", bad_pipeline)
    monkeypatch.setattr(refresh, "coverage", lambda: {"crop_max_year": 2022})

    rec = refresh.run(retrain_mode="never", skip_download=True)
    assert rec["status"] == "failed" and "restored" in rec["error"]
    c = duckdb.connect(str(db), read_only=True)
    assert c.execute("SELECT v FROM t").fetchone()[0] == 42
    c.close()
    assert (tmp_path / "mon" / "refresh_history.jsonl").exists()
    assert not (tmp_path / "mon" / "refresh.lock").exists()
