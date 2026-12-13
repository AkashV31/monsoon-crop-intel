"""A small, hand-written real-coded genetic algorithm (no GA library).

Each individual is a vector of genes in [0, 1]; ``decode`` maps genes to real parameter
values using a per-parameter scale (linear, log or int). The GA *minimises* a fitness
function under a fixed budget of unique evaluations, so it can be compared fairly with
grid and random search given the same budget.

Operators:
  * selection  - tournament (best of k random individuals)
  * crossover  - BLX-alpha blend: child gene ~ U[min - a*d, max + a*d], d = |p1 - p2|
  * mutation   - Gaussian noise on each gene with probability ``mutation_rate``
  * elitism    - the best ``elite`` individuals survive unchanged
Genes are clipped to [0, 1] after every operator, so decoded values always stay in bounds.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Param:
    """One searchable parameter: bounds plus scale ('linear', 'log' or 'int')."""

    name: str
    low: float
    high: float
    scale: str = "linear"

    def decode(self, gene: float) -> float | int:
        """Map a gene in [0, 1] to a parameter value within [low, high]."""
        g = min(max(float(gene), 0.0), 1.0)
        if self.scale == "log":
            return float(math.exp(math.log(self.low) + g * (math.log(self.high) - math.log(self.low))))
        if self.scale == "int":
            return int(round(self.low + g * (self.high - self.low)))
        return float(self.low + g * (self.high - self.low))


def space_from_config(cfg: dict[str, list]) -> list[Param]:
    """Build a search space from ``{name: [low, high, scale]}``."""
    return [Param(name, float(lo), float(hi), str(scale)) for name, (lo, hi, scale) in cfg.items()]


def decode(genes: np.ndarray, space: list[Param]) -> dict[str, float | int]:
    """Decode a gene vector into a parameter dict."""
    return {p.name: p.decode(g) for p, g in zip(space, genes, strict=True)}


@dataclass
class GAResult:
    """Best parameters found plus the full evaluation history."""

    best_params: dict[str, float | int]
    best_score: float
    history: list[dict] = field(default_factory=list)   # one row per unique evaluation


class GeneticAlgorithm:
    """Real-coded GA minimising ``fitness(params) -> float`` within an evaluation budget."""

    def __init__(self, space: list[Param], fitness: Callable[[dict], float], population: int = 20, elite: int = 2,
                 tournament_size: int = 3, crossover_rate: float = 0.9, blend_alpha: float = 0.3,
                 mutation_rate: float = 0.2, mutation_sd: float = 0.15, seed: int = 0) -> None:
        if elite >= population:
            raise ValueError("elite must be smaller than population")
        self.space, self.fitness = space, fitness
        self.population, self.elite, self.k = population, elite, tournament_size
        self.cx_rate, self.alpha = crossover_rate, blend_alpha
        self.mut_rate, self.mut_sd = mutation_rate, mutation_sd
        self.rng = np.random.default_rng(seed)
        self._cache: dict[tuple, float] = {}
        self.history: list[dict] = []

    # ---- operators -------------------------------------------------------------
    def tournament(self, pop: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """Return a copy of the best of ``k`` randomly drawn individuals."""
        idx = self.rng.choice(len(pop), size=min(self.k, len(pop)), replace=False)
        return pop[idx[np.argmin(scores[idx])]].copy()

    def crossover(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """BLX-alpha blend crossover (applied with probability ``crossover_rate``)."""
        if self.rng.random() > self.cx_rate:
            return a.copy()
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        d = hi - lo
        return np.clip(self.rng.uniform(lo - self.alpha * d, hi + self.alpha * d), 0.0, 1.0)

    def mutate(self, genes: np.ndarray) -> np.ndarray:
        """Gaussian mutation per gene with probability ``mutation_rate``; clipped to [0, 1]."""
        mask = self.rng.random(len(genes)) < self.mut_rate
        noise = self.rng.normal(0.0, self.mut_sd, len(genes))
        return np.clip(genes + mask * noise, 0.0, 1.0)

    # ---- evaluation --------------------------------------------------------------
    def _key(self, params: dict) -> tuple:
        return tuple(round(v, 6) if isinstance(v, float) else v for v in params.values())

    def evaluate(self, genes: np.ndarray, generation: int) -> float:
        """Fitness with a cache: identical decoded parameters are never re-evaluated or re-counted."""
        params = decode(genes, self.space)
        key = self._key(params)
        if key not in self._cache:
            score = float(self.fitness(params))
            self._cache[key] = score
            best = min(score, self.history[-1]["best_so_far"]) if self.history else score
            self.history.append({"evaluation": len(self.history) + 1, "generation": generation,
                                 "score": score, "best_so_far": best, **params})
        return self._cache[key]

    def run(self, budget: int, max_stale_generations: int = 50) -> GAResult:
        """Evolve until ``budget`` unique evaluations are spent (or the population stops producing new points)."""
        pop = self.rng.random((self.population, len(self.space)))
        scores = np.array([self.evaluate(g, 0) for g in pop])
        generation, stale = 0, 0
        while len(self.history) < budget and stale < max_stale_generations:
            generation += 1
            before = len(self.history)
            order = np.argsort(scores)
            children = [pop[i].copy() for i in order[: self.elite]]
            child_scores = [scores[i] for i in order[: self.elite]]
            while len(children) < self.population and len(self.history) < budget:
                child = self.mutate(self.crossover(self.tournament(pop, scores), self.tournament(pop, scores)))
                children.append(child)
                child_scores.append(self.evaluate(child, generation))
            pop, scores = np.array(children), np.array(child_scores)
            stale = stale + 1 if len(self.history) == before else 0
            log.info("GA generation %d: best %.4f, evaluations %d/%d", generation, scores.min(),
                     len(self.history), budget)
        best = min(self.history, key=lambda r: r["score"])
        return GAResult({p.name: best[p.name] for p in self.space}, best["score"], self.history)
