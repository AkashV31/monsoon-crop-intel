"""XGBoost hyper-parameter search: hand-written GA vs grid search vs random search.

All three get the same budget of unique evaluations. One evaluation = an expanding-window
backtest of XGBoost over the validation years (2011-2014), scored by MAPE. The test years
(2015-2022) are never touched here, so the winners can be compared honestly afterwards.
"""

from __future__ import annotations

import itertools
import logging

import numpy as np
import pandas as pd

from common.config import get_settings
from models.backtest import backtest
from models.genetic import GeneticAlgorithm, Param, decode, space_from_config
from models.metrics import full_score

log = logging.getLogger(__name__)

# Parameters not in the grid are held at the Phase 3 defaults.
INT_PARAMS = {"n_estimators", "max_depth"}


def _clean(params: dict) -> dict:
    return {k: int(v) if k in INT_PARAMS else float(v) for k, v in params.items()}


def make_objective(df: pd.DataFrame, years: list[int], metric: str = "MAPE"):
    """Return ``f(params) -> validation error`` for XGBoost on the given validation years."""
    def objective(params: dict) -> float:
        pred = backtest(df, years, models=["xgboost"], params={"xgboost": _clean(params)})
        return full_score(pred, "pred_xgboost")[metric]
    return objective


def _history_row(i: int, score: float, best: float, params: dict) -> dict:
    return {"evaluation": i, "score": score, "best_so_far": best, **params}


def grid_search(objective, grid: dict[str, list], budget: int, seed: int) -> pd.DataFrame:
    """Evaluate grid points (seeded shuffle, truncated to ``budget`` if the grid is larger)."""
    names = list(grid)
    points = list(itertools.product(*(grid[n] for n in names)))
    np.random.default_rng(seed).shuffle(points)
    rows, best = [], np.inf
    for i, values in enumerate(points[:budget], start=1):
        params = dict(zip(names, values, strict=True))
        score = objective(params)
        best = min(best, score)
        rows.append(_history_row(i, score, best, params))
        if i % 20 == 0:
            log.info("Grid %d/%d: best %.4f", i, min(budget, len(points)), best)
    return pd.DataFrame(rows)


def random_search(objective, space: list[Param], budget: int, seed: int) -> pd.DataFrame:
    """Uniform sampling in the (scaled) search space."""
    rng = np.random.default_rng(seed)
    rows, best = [], np.inf
    for i in range(1, budget + 1):
        params = decode(rng.random(len(space)), space)
        score = objective(params)
        best = min(best, score)
        rows.append(_history_row(i, score, best, params))
        if i % 20 == 0:
            log.info("Random %d/%d: best %.4f", i, budget, best)
    return pd.DataFrame(rows)


def genetic_search(objective, space: list[Param], budget: int, seed: int) -> pd.DataFrame:
    """Run the hand-written GA with config hyper-parameters."""
    g = get_settings()["tuning"]["genetic"]
    ga = GeneticAlgorithm(space, objective, population=g["population"], elite=g["elite"],
                          tournament_size=g["tournament_size"], crossover_rate=g["crossover_rate"],
                          blend_alpha=g["blend_alpha"], mutation_rate=g["mutation_rate"],
                          mutation_sd=g["mutation_sd"], seed=seed)
    return pd.DataFrame(ga.run(budget).history)


def run_all(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Run the three searches with equal budgets; return their histories keyed by method."""
    s = get_settings()
    t, m = s["tuning"], s["modeling"]
    years = list(range(m["validation_years"][0], m["validation_years"][1] + 1))
    objective = make_objective(df, years, t["objective"])
    space = space_from_config(t["search_space"])
    seed = m["random_seed"]
    default = objective(m["xgboost"])
    log.info("Validation %s of Phase 3 default XGBoost: %.4f", t["objective"], default)
    out = {"grid": grid_search(objective, t["grid"], t["budget"], seed),
           "random": random_search(objective, space, t["budget"], seed),
           "genetic": genetic_search(objective, space, t["budget"], seed)}
    for k, h in out.items():
        h["method"] = k
    out["default"] = pd.DataFrame([{"method": "default", "evaluation": 1, "score": default,
                                    "best_so_far": default, **m["xgboost"]}])
    return out


def best_params(history: pd.DataFrame) -> dict:
    """Parameters of the lowest-scoring evaluation in a search history."""
    row = history.loc[history["score"].idxmin()]
    cols = [c for c in history.columns if c not in ("evaluation", "generation", "score", "best_so_far", "method")]
    return _clean({c: row[c] for c in cols if pd.notna(row[c])})
