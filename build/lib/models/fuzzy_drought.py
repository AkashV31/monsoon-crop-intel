"""Hand-written fuzzy-logic drought risk score (0-100), no fuzzy library.

Inputs (per state-season):
  * seasonal rainfall departure (%)               - how much rain the monsoon delivered
  * worst-month departure (%) among Jun-Sep        - dry spells hidden by a normal season total
  * the state's historical yield sensitivity to rain (Spearman rho) - how much rain matters there
Rules, membership functions and the output universe all live in config/settings.yaml.

Inference (``inference`` in config):
  * ``sum_product`` (default): rule strength = product of antecedent memberships ("any" = 1),
    each rule's output set is *scaled* by its strength, sets are *summed*, then centroid.
    With partition-of-unity inputs this is smooth and monotone.
  * ``min_max`` (classic Mamdani): strength = min, output set *clipped*, aggregated by max, centroid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.config import get_settings

INPUTS = ("seasonal_departure", "worst_month_departure", "sensitivity")


def membership(x: np.ndarray | float, pts: list[float]) -> np.ndarray:
    """Triangular (3 points) or trapezoidal (4 points) membership; shoulders allowed (a == b or c == d)."""
    x = np.asarray(x, dtype=float)
    if len(pts) == 3:
        a, b, c = pts
        pts = [a, b, b, c]
    a, b, c, d = pts
    rise = np.where(b > a, (x - a) / (b - a if b > a else 1), (x >= a).astype(float))
    fall = np.where(d > c, (d - x) / (d - c if d > c else 1), (x <= d).astype(float))
    return np.clip(np.minimum(np.minimum(rise, 1.0), fall), 0.0, 1.0)


@dataclass
class FuzzyDroughtModel:
    """Fuzzy system built from the ``fuzzy_drought`` config section."""

    sets: dict[str, dict[str, list[float]]]
    risk_sets: dict[str, list[float]]
    rules: list[list[str]]
    universe: np.ndarray
    inference: str = "sum_product"

    @classmethod
    def from_config(cls) -> FuzzyDroughtModel:
        """Build the model from the fuzzy_drought section of settings.yaml."""
        c = get_settings()["fuzzy_drought"]
        return cls(sets={k: c[k] for k in INPUTS}, risk_sets=c["risk"], rules=c["rules"],
                   universe=np.linspace(0, 100, c["universe_points"]), inference=c.get("inference", "sum_product"))

    def fuzzify(self, name: str, value: float) -> dict[str, float]:
        """Membership degree of ``value`` in every linguistic term of input ``name``."""
        return {term: float(membership(value, pts)) for term, pts in self.sets[name].items()}

    def rule_strengths(self, seasonal: float, worst_month: float, sensitivity: float) -> list[float]:
        """Firing strength of every rule (product or min over antecedents; 'any' matches fully)."""
        mu = {"seasonal_departure": self.fuzzify("seasonal_departure", seasonal),
              "worst_month_departure": self.fuzzify("worst_month_departure", worst_month),
              "sensitivity": self.fuzzify("sensitivity", sensitivity)}
        out = []
        for *antecedents, _ in self.rules:
            degrees = [1.0 if term == "any" else mu[name][term] for name, term in zip(INPUTS, antecedents, strict=True)]
            out.append(float(np.prod(degrees)) if self.inference == "sum_product" else min(degrees))
        return out

    def score(self, seasonal: float, worst_month: float, sensitivity: float) -> float:
        """Crisp drought risk in [0, 100] (centroid of the aggregated output set); NaN if inputs are missing."""
        if any(np.isnan(v) for v in (seasonal, worst_month, sensitivity)):
            return float("nan")
        aggregated = np.zeros_like(self.universe)
        for strength, rule in zip(self.rule_strengths(seasonal, worst_month, sensitivity), self.rules, strict=True):
            if strength <= 0:
                continue
            out_set = membership(self.universe, self.risk_sets[rule[-1]])
            if self.inference == "sum_product":
                aggregated = aggregated + strength * out_set
            else:
                aggregated = np.maximum(aggregated, np.minimum(strength, out_set))
        area = aggregated.sum()
        return float((aggregated * self.universe).sum() / area) if area > 0 else float("nan")

    def score_many(self, seasonal, worst_month, sensitivity) -> np.ndarray:
        """Vector version of :meth:`score`."""
        return np.array([self.score(a, b, c) for a, b, c in zip(seasonal, worst_month, sensitivity, strict=True)])


def risk_band(score: float) -> str:
    """Label a crisp score with the output term it belongs to most."""
    if np.isnan(score):
        return "unknown"
    sets = get_settings()["fuzzy_drought"]["risk"]
    return max(sets, key=lambda term: float(membership(score, sets[term])))
