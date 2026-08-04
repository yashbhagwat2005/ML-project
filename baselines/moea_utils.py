"""
Shared multi-objective evolutionary machinery for the baseline recommenders.

Every routine here assumes **maximisation** of all objectives (each baseline
reports objectives in [0, 1] where higher is better) and converts internally
where a published algorithm is stated for minimisation.

Contents
--------
Pareto core
    dominates, fast_non_dominated_sort, crowding_distance, front_ranks
NSGA-II
    crowded_tournament, nsga2_survival
NSGA-III (Deb & Jain, 2014)
    das_dennis, nsga3_survival
Indicator
    exclusive_hypervolume_contributions
Decision rule
    compromise_index

``compromise_index`` is the single a-posteriori rule used to collapse a Pareto
front to one recommendation list. Every baseline and MSRS use it, so the models
are compared on their search behaviour rather than on differing hand-set
scalarisation weights.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


Fitness = Sequence[float]


# ---------------------------------------------------------------------------
# Pareto core
# ---------------------------------------------------------------------------

def dominates(a: Fitness, b: Fitness) -> bool:
    """True if ``a`` Pareto-dominates ``b`` under maximisation of every objective."""
    better = False
    for x, y in zip(a, b):
        if x < y:
            return False
        if x > y:
            better = True
    return better


def fast_non_dominated_sort(fits: List[Fitness]) -> List[List[int]]:
    """Deb's fast non-dominated sort. Returns a list of fronts (lists of indices)."""
    n = len(fits)
    if n == 0:
        return []

    dom_count = [0] * n
    dominated: List[List[int]] = [[] for _ in range(n)]
    fronts: List[List[int]] = [[]]

    for i in range(n):
        for j in range(i + 1, n):
            if dominates(fits[i], fits[j]):
                dominated[i].append(j)
                dom_count[j] += 1
            elif dominates(fits[j], fits[i]):
                dominated[j].append(i)
                dom_count[i] += 1

    for i in range(n):
        if dom_count[i] == 0:
            fronts[0].append(i)

    f = 0
    while fronts[f]:
        nxt: List[int] = []
        for i in fronts[f]:
            for j in dominated[i]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    nxt.append(j)
        f += 1
        fronts.append(nxt)

    return [fr for fr in fronts if fr]


def crowding_distance(indices: List[int], fits: List[Fitness]) -> Dict[int, float]:
    """Deb's crowding distance over one front."""
    dist = {i: 0.0 for i in indices}
    if not indices:
        return dist
    n_obj = len(fits[indices[0]])

    for obj in range(n_obj):
        srt = sorted(indices, key=lambda x: fits[x][obj])
        dist[srt[0]] = float("inf")
        dist[srt[-1]] = float("inf")
        f_range = fits[srt[-1]][obj] - fits[srt[0]][obj]
        if f_range <= 0:
            continue
        for k in range(1, len(srt) - 1):
            if dist[srt[k]] != float("inf"):
                dist[srt[k]] += (fits[srt[k + 1]][obj] - fits[srt[k - 1]][obj]) / f_range
    return dist


def front_ranks(fronts: List[List[int]]) -> Dict[int, int]:
    """{individual index -> front rank (0 = best)}."""
    return {idx: r for r, fr in enumerate(fronts) for idx in fr}


# ---------------------------------------------------------------------------
# NSGA-II
# ---------------------------------------------------------------------------

def crowded_tournament(
    rng: random.Random,
    pop_size: int,
    ranks: Dict[int, int],
    crowd: Dict[int, float],
) -> int:
    """
    Binary tournament using the crowded-comparison operator: lower front rank
    wins; ties are broken by larger crowding distance.
    """
    a, b = rng.randrange(pop_size), rng.randrange(pop_size)
    ra, rb = ranks.get(a, 1 << 30), ranks.get(b, 1 << 30)
    if ra != rb:
        return a if ra < rb else b
    return a if crowd.get(a, 0.0) >= crowd.get(b, 0.0) else b


def nsga2_survival(fits: List[Fitness], pop_size: int) -> List[int]:
    """(mu + lambda) environmental selection: fill by front, truncate by crowding."""
    fronts = fast_non_dominated_sort(fits)
    survivors: List[int] = []
    for fr in fronts:
        if len(survivors) + len(fr) <= pop_size:
            survivors.extend(fr)
            continue
        need = pop_size - len(survivors)
        cd = crowding_distance(fr, fits)
        survivors.extend(sorted(fr, key=lambda i: -cd.get(i, 0.0))[:need])
        break
    return survivors[:pop_size]


# ---------------------------------------------------------------------------
# Constrained NSGA-II (Deb's constraint-domination principle)
# ---------------------------------------------------------------------------

def constrained_dominates(
    a: Fitness, b: Fitness, cv_a: float, cv_b: float,
) -> bool:
    """
    Constraint-domination: a feasible solution always beats an infeasible one;
    two infeasible solutions are ordered by total constraint violation; two
    feasible solutions fall back to ordinary Pareto dominance.
    """
    fa, fb = cv_a <= 0.0, cv_b <= 0.0
    if fa and fb:
        return dominates(a, b)
    if fa:
        return True
    if fb:
        return False
    return cv_a < cv_b


def constrained_non_dominated_sort(
    fits: List[Fitness], cvs: Sequence[float],
) -> List[List[int]]:
    """Fast non-dominated sort using the constraint-domination principle."""
    n = len(fits)
    if n == 0:
        return []

    dom_count = [0] * n
    dominated: List[List[int]] = [[] for _ in range(n)]
    fronts: List[List[int]] = [[]]

    for i in range(n):
        for j in range(i + 1, n):
            if constrained_dominates(fits[i], fits[j], cvs[i], cvs[j]):
                dominated[i].append(j)
                dom_count[j] += 1
            elif constrained_dominates(fits[j], fits[i], cvs[j], cvs[i]):
                dominated[j].append(i)
                dom_count[i] += 1

    for i in range(n):
        if dom_count[i] == 0:
            fronts[0].append(i)

    f = 0
    while fronts[f]:
        nxt: List[int] = []
        for i in fronts[f]:
            for j in dominated[i]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    nxt.append(j)
        f += 1
        fronts.append(nxt)

    return [fr for fr in fronts if fr]


def constrained_nsga2_survival(
    fits: List[Fitness], cvs: Sequence[float], pop_size: int,
) -> List[int]:
    """(mu + lambda) selection under the constraint-domination principle."""
    fronts = constrained_non_dominated_sort(fits, cvs)
    survivors: List[int] = []
    for fr in fronts:
        if len(survivors) + len(fr) <= pop_size:
            survivors.extend(fr)
            continue
        need = pop_size - len(survivors)
        cd = crowding_distance(fr, fits)
        survivors.extend(sorted(fr, key=lambda i: -cd.get(i, 0.0))[:need])
        break
    return survivors[:pop_size]


# ---------------------------------------------------------------------------
# NSGA-III  (Deb & Jain, IEEE TEVC 2014)
# ---------------------------------------------------------------------------

def das_dennis(n_obj: int, n_partitions: int) -> np.ndarray:
    """Structured reference points on the unit simplex (Das & Dennis, 1998)."""
    points: List[List[float]] = []

    def _gen(left: int, depth: int, current: List[float]) -> None:
        if depth == n_obj - 1:
            current[depth] = left / n_partitions
            points.append(current.copy())
            return
        for i in range(left + 1):
            current[depth] = i / n_partitions
            _gen(left - i, depth + 1, current)

    _gen(n_partitions, 0, [0.0] * n_obj)
    return np.asarray(points, dtype=np.float64)


def _normalise(F: np.ndarray, ref_dirs: np.ndarray) -> np.ndarray:
    """Adaptive normalisation via ideal point + extreme-point hyperplane intercepts."""
    n_obj = F.shape[1]
    ideal = F.min(axis=0)
    Fp = F - ideal

    # Extreme points via the achievement scalarising function.
    extremes = np.empty((n_obj, n_obj), dtype=np.float64)
    for j in range(n_obj):
        w = np.full(n_obj, 1e-6)
        w[j] = 1.0
        asf = (Fp / w).max(axis=1)
        extremes[j] = Fp[int(np.argmin(asf))]

    intercepts = Fp.max(axis=0)
    try:
        b = np.linalg.solve(extremes, np.ones(n_obj))
        if np.all(b > 1e-12):
            candidate = 1.0 / b
            if np.all(np.isfinite(candidate)) and np.all(candidate > 1e-12):
                intercepts = candidate
    except np.linalg.LinAlgError:
        pass

    intercepts = np.where(intercepts > 1e-12, intercepts, 1.0)
    return Fp / intercepts


def _associate(Fn: np.ndarray, ref_dirs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Associate each point with its nearest reference direction (perpendicular distance)."""
    norms = np.linalg.norm(ref_dirs, axis=1)
    norms = np.where(norms > 1e-12, norms, 1.0)
    unit = ref_dirs / norms[:, None]

    proj_len = Fn @ unit.T                      # (n_points, n_refs)
    # || f - (f . u) u ||
    d = np.sqrt(
        np.maximum(
            (Fn ** 2).sum(axis=1)[:, None] - proj_len ** 2,
            0.0,
        )
    )
    niche = d.argmin(axis=1)
    return niche, d[np.arange(len(Fn)), niche]


def nsga3_survival(
    fits: List[Fitness],
    pop_size: int,
    ref_dirs: np.ndarray,
    rng: random.Random,
) -> List[int]:
    """
    NSGA-III environmental selection: front filling, adaptive normalisation,
    reference-point association, then niche-preserving selection on the
    splitting front.
    """
    fronts = fast_non_dominated_sort(fits)
    survivors: List[int] = []
    last: Optional[List[int]] = None

    for fr in fronts:
        if len(survivors) + len(fr) <= pop_size:
            survivors.extend(fr)
        else:
            last = fr
            break

    if last is None or len(survivors) >= pop_size:
        return survivors[:pop_size]

    # Objectives are maximised here; NSGA-III is stated for minimisation.
    pool = survivors + last
    F = -np.asarray([fits[i] for i in pool], dtype=np.float64)
    Fn = _normalise(F, ref_dirs)
    niche, dist = _associate(Fn, ref_dirs)

    n_kept = len(survivors)
    niche_count = np.zeros(len(ref_dirs), dtype=np.int64)
    for pos in range(n_kept):
        niche_count[niche[pos]] += 1

    # Candidates from the splitting front, grouped by their associated niche.
    remaining = {pos for pos in range(n_kept, len(pool))}
    exhausted = np.zeros(len(ref_dirs), dtype=bool)

    while len(survivors) < pop_size and remaining:
        masked = np.where(exhausted, np.iinfo(np.int64).max, niche_count)
        min_count = masked.min()
        if min_count == np.iinfo(np.int64).max:
            break
        candidate_refs = np.flatnonzero(masked == min_count)
        j = int(candidate_refs[rng.randrange(len(candidate_refs))])

        members = [pos for pos in remaining if niche[pos] == j]
        if not members:
            exhausted[j] = True
            continue

        if niche_count[j] == 0:
            chosen = min(members, key=lambda pos: dist[pos])
        else:
            chosen = members[rng.randrange(len(members))]

        survivors.append(pool[chosen])
        remaining.discard(chosen)
        niche_count[j] += 1

    # Pad if reference-point niching ran dry (degenerate fronts).
    if len(survivors) < pop_size:
        for pos in sorted(remaining, key=lambda p: dist[p]):
            survivors.append(pool[pos])
            if len(survivors) >= pop_size:
                break

    return survivors[:pop_size]


# ---------------------------------------------------------------------------
# Hypervolume
# ---------------------------------------------------------------------------

def exclusive_hypervolume_contributions(
    fits: List[Fitness],
    n_samples: int = 8192,
    seed: int = 0,
    upper: float = 1.0,
) -> List[float]:
    """
    Monte-Carlo estimate of each solution's **exclusive** hypervolume
    contribution with the reference point at the origin.

    The exclusive contribution of s is the volume dominated by s and by no
    other member of the set — i.e. HV(S) - HV(S \\ {s}). This is the quantity
    an indicator-based sub-population should maximise; the product of a
    solution's objective values is a scalarisation, not a contribution.
    """
    n = len(fits)
    if n == 0:
        return []
    F = np.asarray(fits, dtype=np.float64)
    n_obj = F.shape[1]

    rng = np.random.default_rng(seed)
    X = rng.random((n_samples, n_obj)) * upper

    # D[m, i] = sample m is dominated by solution i (origin reference point).
    D = np.all(X[:, None, :] <= F[None, :, :], axis=2)
    counts = D.sum(axis=1)

    exclusive = np.zeros(n, dtype=np.float64)
    solo = counts == 1
    if solo.any():
        owner = D[solo].argmax(axis=1)
        np.add.at(exclusive, owner, 1.0)

    volume = float(upper) ** n_obj
    return (exclusive / n_samples * volume).tolist()


# ---------------------------------------------------------------------------
# Shared a-posteriori decision rule
# ---------------------------------------------------------------------------

def compromise_index(fits: List[Fitness]) -> int:
    """
    Pick the compromise solution: the point closest (Euclidean) to the ideal
    point after min-max normalising each objective across the front.

    Using one rule for every model keeps the comparison about search quality
    rather than about differing hand-tuned scalarisation weights.
    """
    if not fits:
        raise ValueError("compromise_index() requires a non-empty front")

    F = np.asarray(fits, dtype=np.float64)
    lo = F.min(axis=0)
    hi = F.max(axis=0)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    Fn = (F - lo) / span                     # 1.0 == best on that objective
    distances = np.linalg.norm(1.0 - Fn, axis=1)
    return int(np.argmin(distances))


def pareto_front_indices(fits: List[Fitness]) -> List[int]:
    """Indices of the non-dominated set."""
    fronts = fast_non_dominated_sort(fits)
    return fronts[0] if fronts else []


# ---------------------------------------------------------------------------
# Genetic operators for fixed-length subset chromosomes
# ---------------------------------------------------------------------------

def subset_crossover(
    rng: random.Random,
    p1: List[int],
    p2: List[int],
    n: int,
    pool: Optional[Sequence[int]] = None,
) -> List[int]:
    """
    Uniform crossover for chromosomes that are *size-n subsets* of a candidate
    pool (rather than permutations of a shared gene set).

    A one-point splice of two different item subsets can silently under-fill the
    child when the parents overlap heavily; drawing the child from the parents'
    union and topping up from the pool keeps every chromosome exactly length n
    with no duplicates.
    """
    union = list(dict.fromkeys(list(p1) + list(p2)))
    if len(union) >= n:
        return rng.sample(union, n)

    child = list(union)
    if pool:
        filler = [i for i in pool if i not in set(child)]
        rng.shuffle(filler)
        child.extend(filler[: n - len(child)])
    return child[:n]


def guided_mutation(
    rng: random.Random,
    sol: List[int],
    ranked_pool: Sequence[int],
    prob: float,
    top_bias: int = 20,
) -> List[int]:
    """
    Replacement mutation that samples from the top of a *ranked* candidate pool
    instead of always taking its single best element.

    Deterministically injecting ``ranked_pool[0]`` makes every mutation in every
    generation insert the same item, which collapses population diversity; the
    ``top_bias`` window restores stochastic exploration while keeping the
    operator's intended bias (novelty-, accuracy-, or topic-guided).
    """
    if not sol or rng.random() >= prob:
        return sol

    current = set(sol)
    window = [i for i in ranked_pool[: max(top_bias, 1)] if i not in current]
    if not window:
        window = [i for i in ranked_pool if i not in current][: max(top_bias, 1)]
    if not window:
        return sol

    mutated = list(sol)
    mutated[rng.randrange(len(mutated))] = window[rng.randrange(len(window))]
    return mutated
