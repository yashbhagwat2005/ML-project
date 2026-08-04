"""
FAS-MOEA genetic algorithm operators and NSGA-II implementation.
Reference: Khaitan & Shrivastava (2026), IPM 104604, Section 4.4.

Implements:
  - Non-dominated sorting
  - Crowding distance
  - Tournament selection
  - Per-user list crossover (swap entire user recommendation sub-lists)
  - Targeted novelty-injection mutation
  - Hypervolume evolution tracking
  - Weighted utility selection (Eq. 22)
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .fasmoea_model import FASMOEAObjectives


# Type alias: a "chromosome" is {user_id -> [item_id, ...]}
Chromosome = Dict[int, List[int]]
Fitness = Tuple[float, float, float]   # (accuracy, fairness, serendipity)


# ---------------------------------------------------------------------------
# NSGA-II core
# ---------------------------------------------------------------------------

def dominates(a: Fitness, b: Fitness) -> bool:
    """True if a weakly dominates b in all objectives and strictly in at least one."""
    return (
        a[0] >= b[0] and a[1] >= b[1] and a[2] >= b[2]
        and (a[0] > b[0] or a[1] > b[1] or a[2] > b[2])
    )


def fast_non_dominated_sort(fitnesses: List[Fitness]) -> List[List[int]]:
    """Return list of fronts (each front is a list of population indices)."""
    n = len(fitnesses)
    dom_count = [0] * n
    dominated_by: List[List[int]] = [[] for _ in range(n)]
    fronts: List[List[int]] = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if dominates(fitnesses[i], fitnesses[j]):
                dominated_by[i].append(j)
            elif dominates(fitnesses[j], fitnesses[i]):
                dom_count[i] += 1
        if dom_count[i] == 0:
            fronts[0].append(i)

    f = 0
    while fronts[f]:
        next_front: List[int] = []
        for i in fronts[f]:
            for j in dominated_by[i]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    next_front.append(j)
        f += 1
        fronts.append(next_front)

    return [fr for fr in fronts if fr]


def crowding_distance(
    indices: List[int],
    fitnesses: List[Fitness],
) -> Dict[int, float]:
    """Compute crowding distance for solutions in one front."""
    dist = {i: 0.0 for i in indices}
    n_obj = 3
    for obj in range(n_obj):
        srt = sorted(indices, key=lambda x: fitnesses[x][obj])
        dist[srt[0]] = float("inf")
        dist[srt[-1]] = float("inf")
        f_min = fitnesses[srt[0]][obj]
        f_max = fitnesses[srt[-1]][obj]
        f_range = (f_max - f_min) or 1.0
        for k in range(1, len(srt) - 1):
            dist[srt[k]] += (
                fitnesses[srt[k + 1]][obj] - fitnesses[srt[k - 1]][obj]
            ) / f_range
    return dist


def hypervolume(fitnesses: List[Fitness], ref: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> float:
    """
    Approximate hypervolume dominated by a Pareto front relative to a reference point.
    Uses Monte-Carlo sampling for 3-D (fast enough for monitoring).
    """
    if not fitnesses:
        return 0.0
    n_samples = 500
    ub = (1.0, 1.0, 1.0)
    rng = np.random.default_rng(0)
    points = rng.uniform(
        low=ref, high=ub, size=(n_samples, 3)
    )
    F = np.array(fitnesses)
    dominated = np.any(
        np.all(F[None, :, :] >= points[:, None, :], axis=2), axis=1
    )
    vol = float(dominated.mean()) * math.prod(ub[d] - ref[d] for d in range(3))
    return vol


# ---------------------------------------------------------------------------
# Genetic operators (Section 4.4)
# ---------------------------------------------------------------------------

def crossover(
    parent1: Chromosome,
    parent2: Chromosome,
    crossover_point: int,
    user_order: List[int],
) -> Tuple[Chromosome, Chromosome]:
    """
    Per-user list crossover (Section 4.4):
    Split after ``crossover_point`` in the user axis.
    Child C1 = parent1[:pt] + parent2[pt:]
    Child C2 = parent2[:pt] + parent1[pt:]
    """
    child1: Chromosome = {}
    child2: Chromosome = {}
    for k, uid in enumerate(user_order):
        if k < crossover_point:
            child1[uid] = parent1[uid].copy()
            child2[uid] = parent2[uid].copy()
        else:
            child1[uid] = parent2[uid].copy()
            child2[uid] = parent1[uid].copy()
    return child1, child2


def mutate(
    chrom: Chromosome,
    item_novelty: Dict[int, float],
    all_items: List[int],
    exclude_per_user: Dict[int, Set[int]],
    mutation_prob: float = 0.2,
    rng: Optional[random.Random] = None,
) -> Chromosome:
    """
    Targeted novelty-injection mutation (Section 4.4):
    For each user with probability `mutation_prob`, replace the item with the
    lowest predicted score in the user's list with the highest-novelty unseen item
    from the candidate pool.
    """
    rng = rng or random.Random()
    mutated: Chromosome = {}
    for uid, recs in chrom.items():
        if not recs or rng.random() > mutation_prob:
            mutated[uid] = recs.copy()
            continue
        # Find lowest-novelty (most popular) item to replace
        swap_idx = int(np.argmin([item_novelty.get(i, 0.0) for i in recs]))
        exclude = exclude_per_user.get(uid, set()) | set(recs)
        # Novel candidates sorted by novelty descending
        novel_cands = sorted(
            [i for i in all_items if i not in exclude],
            key=lambda i: -item_novelty.get(i, 0.0),
        )
        new_recs = recs.copy()
        if novel_cands:
            new_recs[swap_idx] = novel_cands[0]
        mutated[uid] = new_recs
    return mutated


def tournament_select(
    population: List[Chromosome],
    fitnesses: List[Fitness],
    front_ranks: Dict[int, int],
    crowd_dists: Dict[int, float],
    rng: random.Random,
    k: int = 2,
) -> Chromosome:
    """Binary (or k-way) tournament selection."""
    candidates = rng.sample(range(len(population)), min(k, len(population)))
    best = min(
        candidates,
        key=lambda i: (front_ranks.get(i, 999), -crowd_dists.get(i, 0.0)),
    )
    return population[best]


# ---------------------------------------------------------------------------
# Weighted utility selection (Eq. 22)
# ---------------------------------------------------------------------------

def select_operating_point(
    pareto_front: List[Chromosome],
    pareto_fits: List[Fitness],
    weights: Tuple[float, float, float] = (0.5, 0.3, 0.2),
) -> Chromosome:
    """
    Eq. 22: x* = argmin_{x in P} (w1*f1 + w2*f2 + w3*f3)
    Since we maximise, argmax here.
    """
    if not pareto_front:
        raise ValueError("Empty Pareto front.")
    w1, w2, w3 = weights
    scores = [w1 * f[0] + w2 * f[1] + w3 * f[2] for f in pareto_fits]
    best_idx = int(np.argmax(scores))
    return pareto_front[best_idx]
