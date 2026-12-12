"""Metric tests on SYNTHETIC hand-made numbers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.metrics import area_wape, bootstrap_mape_diff, mae, mape, mdape, rmse


def test_basic_metrics():
    y, p = np.array([1.0, 2.0, 4.0]), np.array([1.5, 2.0, 3.0])
    assert mae(y, p) == pytest.approx(0.5)
    assert rmse(y, p) == pytest.approx(np.sqrt((0.25 + 0 + 1) / 3))
    assert mape(y, p) == pytest.approx(100 * (0.5 + 0 + 0.25) / 3)
    assert mdape(y, p) == pytest.approx(25.0)


def test_area_wape_weights_big_states():
    y, p = np.array([1.0, 1.0]), np.array([2.0, 1.0])
    assert area_wape(y, p, np.array([1.0, 99.0])) == pytest.approx(1.0)
    assert area_wape(y, p, np.array([99.0, 1.0])) == pytest.approx(99.0)


def test_bootstrap_sign_and_ci():
    rng = np.random.default_rng(0)
    n = 200
    y = rng.uniform(1, 2, n)
    frame = pd.DataFrame({"yield_t_ha": y, "good": y * 1.05, "bad": y * 1.20,
                          "series": np.repeat(np.arange(20), 10)})
    d, lo, hi = bootstrap_mape_diff(frame, "good", "bad", "series", reps=500, seed=1)
    assert d == pytest.approx(-15.0)
    assert lo <= d <= hi
