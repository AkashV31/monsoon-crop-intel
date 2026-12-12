"""Genetic algorithm tests on SYNTHETIC objective functions (no real data)."""

from __future__ import annotations

import numpy as np
import pytest

from models.genetic import GeneticAlgorithm, Param, decode

SPACE = [Param("x", -5, 5), Param("y", -5, 5), Param("lr", 1e-3, 1.0, "log"), Param("n", 1, 10, "int")]


def sphere(p: dict) -> float:
    """SYNTHETIC test function with its minimum 0 at x=1, y=-2, lr=0.1, n=7."""
    return (p["x"] - 1) ** 2 + (p["y"] + 2) ** 2 + (np.log10(p["lr"]) + 1) ** 2 + (p["n"] - 7) ** 2


def test_decode_respects_bounds_and_scales():
    lo = decode(np.zeros(4), SPACE)
    hi = decode(np.ones(4), SPACE)
    assert lo == {"x": -5.0, "y": -5.0, "lr": pytest.approx(1e-3), "n": 1}
    assert hi == {"x": 5.0, "y": 5.0, "lr": pytest.approx(1.0), "n": 10}
    assert decode(np.full(4, 0.5), SPACE)["lr"] == pytest.approx(np.sqrt(1e-3))   # log midpoint
    assert isinstance(decode(np.full(4, 0.37), SPACE)["n"], int)


def test_operators_keep_genes_in_unit_interval():
    ga = GeneticAlgorithm(SPACE, sphere, seed=0, mutation_rate=1.0, mutation_sd=5.0, blend_alpha=3.0)
    rng = np.random.default_rng(1)
    for _ in range(200):
        a, b = rng.random(4), rng.random(4)
        child = ga.mutate(ga.crossover(a, b))
        assert child.min() >= 0.0 and child.max() <= 1.0


def test_tournament_picks_best_of_sample():
    ga = GeneticAlgorithm(SPACE, sphere, seed=0, tournament_size=5)
    pop = np.arange(20).reshape(5, 4) / 20
    scores = np.array([5.0, 1.0, 3.0, 4.0, 2.0])
    assert np.array_equal(ga.tournament(pop, scores), pop[1])   # k = population -> always the best


def test_ga_respects_budget_and_beats_random_search():
    budget = 150
    ga_scores, rnd_scores = [], []
    for seed in range(5):
        res = GeneticAlgorithm(SPACE, sphere, population=15, seed=seed).run(budget)
        assert len(res.history) <= budget
        ga_scores.append(res.best_score)
        rng = np.random.default_rng(seed)
        rnd_scores.append(min(sphere(decode(rng.random(4), SPACE)) for _ in range(budget)))
    assert np.median(ga_scores) < np.median(rnd_scores)
    assert np.median(ga_scores) < 0.5


def test_ga_is_deterministic_for_a_seed():
    a = GeneticAlgorithm(SPACE, sphere, seed=3).run(60)
    b = GeneticAlgorithm(SPACE, sphere, seed=3).run(60)
    assert a.best_params == b.best_params and a.best_score == b.best_score


def test_cache_never_counts_duplicates():
    calls = []
    def f(p):
        calls.append(p)
        return 0.0
    ga = GeneticAlgorithm([Param("n", 1, 2, "int")], f, population=4, elite=1, seed=0)
    res = ga.run(budget=10, max_stale_generations=3)
    assert len(calls) == len(res.history) <= 2   # only two distinct decoded values exist


def test_elite_must_be_smaller_than_population():
    with pytest.raises(ValueError):
        GeneticAlgorithm(SPACE, sphere, population=3, elite=3)
