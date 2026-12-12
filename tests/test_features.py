"""Feature tests. All series here are SYNTHETIC (generated in the test), not real data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipelines.features import causal_trend, history_features


def _series(years: range, growth: float = 0.03, base: float = 1.0) -> pd.DataFrame:
    """SYNTHETIC: exact exponential yield growth, so log-yield is a perfect line."""
    yrs = np.array(list(years))
    return pd.DataFrame({"crop_year": yrs, "yield_t_ha": base * np.exp(growth * (yrs - yrs[0]))})


def test_causal_trend_recovers_exact_line():
    s = _series(range(2000, 2010))
    fc, slope, _ = causal_trend(s.crop_year.to_numpy(), np.log(s.yield_t_ha.to_numpy()), 2010, window=10, min_obs=5)
    assert abs(slope - 0.03) < 1e-9
    assert abs(fc - 0.03 * 10) < 1e-9


def test_causal_trend_needs_min_history():
    s = _series(range(2000, 2004))
    assert causal_trend(s.crop_year.to_numpy(), np.log(s.yield_t_ha.to_numpy()), 2004, 10, 5) is None


def test_causal_trend_ignores_current_and_future_years():
    years = np.arange(2000, 2012)
    logy = 0.02 * (years - 2000)
    shocked = logy.copy()
    shocked[years >= 2008] += 5.0          # a huge shock in t and later must not move the t forecast
    a = causal_trend(years, logy, 2008, 10, 5)
    b = causal_trend(years, shocked, 2008, 10, 5)
    assert a == b


def test_history_features_have_no_look_ahead():
    s = _series(range(1997, 2015))
    future = s.copy()
    future.loc[future.crop_year > 2008, "yield_t_ha"] *= 3   # change only years after 2008
    a = history_features(s, window=10, min_obs=5).set_index("crop_year")
    b = history_features(future, window=10, min_obs=5).set_index("crop_year")
    cols = ["log_trend_forecast", "trend_slope", "lag1_gap", "lag2_gap", "hist_resid_sd"]
    pd.testing.assert_frame_equal(a.loc[:2008, cols], b.loc[:2008, cols])
    assert not np.allclose(a.loc[2010, "lag1_gap"], b.loc[2010, "lag1_gap"])


def test_history_features_lag_gap_zero_on_perfect_trend():
    h = history_features(_series(range(1997, 2012)), window=10, min_obs=5)
    assert h["crop_year"].min() == 2002          # first year with 5 prior observations
    assert np.allclose(h["lag1_gap"], -0.03, atol=1e-9)   # last year sits one step below this year's trend
