"""Fuzzy drought-risk tests. Inputs are SYNTHETIC values, not observations."""

from __future__ import annotations

import numpy as np
import pytest

from models.fuzzy_drought import FuzzyDroughtModel, membership, risk_band


@pytest.fixture(scope="module")
def model() -> FuzzyDroughtModel:
    return FuzzyDroughtModel.from_config()


def test_triangle_and_trapezoid():
    assert membership(5, [0, 5, 10]) == pytest.approx(1.0)
    assert membership(2.5, [0, 5, 10]) == pytest.approx(0.5)
    assert membership(-1, [0, 5, 10]) == pytest.approx(0.0)
    assert membership(15, [0, 10, 20, 30]) == pytest.approx(1.0)
    assert membership(25, [0, 10, 20, 30]) == pytest.approx(0.5)


def test_shoulders():
    # left shoulder: full membership at and below b
    assert membership(-100, [-100, -100, -45, -25]) == pytest.approx(1.0)
    assert membership(-35, [-100, -100, -45, -25]) == pytest.approx(0.5)
    # right shoulder
    assert membership(150, [5, 25, 150, 150]) == pytest.approx(1.0)


def test_every_input_value_is_covered(model):
    """No gap in any input universe: some term always has membership > 0."""
    for name, xs in (("seasonal_departure", np.linspace(-100, 150, 251)),
                     ("worst_month_departure", np.linspace(-100, 150, 251)),
                     ("sensitivity", np.linspace(-1, 1, 101))):
        for x in xs:
            assert max(model.fuzzify(name, x).values()) > 0, (name, x)


def test_input_sets_form_a_partition_of_unity(model):
    """Ruspini partition: memberships of each input sum to 1, so no input region is under-weighted."""
    for name, xs in (("seasonal_departure", np.linspace(-100, 150, 251)),
                     ("worst_month_departure", np.linspace(-100, 150, 251)),
                     ("sensitivity", np.linspace(-1, 1, 101))):
        for x in xs:
            assert sum(model.fuzzify(name, x).values()) == pytest.approx(1.0), (name, x)


def test_rule_base_is_complete(model):
    """Every input combination is covered by exactly one rule (weights sum to 1 under sum_product)."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        w = model.rule_strengths(rng.uniform(-100, 150), rng.uniform(-100, 150), rng.uniform(-1, 1))
        assert sum(w) == pytest.approx(1.0)


def test_scores_are_bounded(model):
    rng = np.random.default_rng(0)
    for _ in range(300):
        s = model.score(rng.uniform(-100, 150), rng.uniform(-100, 150), rng.uniform(-1, 1))
        assert 0 <= s <= 100


def test_risk_decreases_as_rain_increases(model):
    xs = np.linspace(-80, 60, 57)
    ys = model.score_many(xs, np.minimum(xs, 0), np.full_like(xs, 0.4))
    assert np.all(np.diff(ys) <= 1e-6)


def test_min_max_variant_runs(model):
    from dataclasses import replace
    classic = replace(model, inference="min_max")
    assert 0 <= classic.score(-30, -50, 0.5) <= 100


def test_sensitivity_and_dry_spells_raise_risk(model):
    assert model.score(-30, -50, 0.5) > model.score(-30, -50, 0.0)
    assert model.score(0, -70, 0.4) > model.score(0, 0, 0.4)


def test_extreme_cases(model):
    assert risk_band(model.score(-60, -90, 0.6)) == "severe"
    assert risk_band(model.score(10, 5, 0.3)) == "low"


def test_missing_input_gives_nan(model):
    assert np.isnan(model.score(float("nan"), 0, 0.3))
    assert risk_band(float("nan")) == "unknown"
