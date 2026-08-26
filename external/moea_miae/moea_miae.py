"""MOEA-MIAE -- multi-population auxiliary evolution for multi-objective recommendation.

    Liang Chu, Ye Tian. "Multi-objective recommendation system utilizing a
    multi-population knowledge migration framework."
    Complex & Intelligent Systems (2025) 11:255.
    https://doi.org/10.1007/s40747-025-01891-z

!! THIS IS A REIMPLEMENTATION FROM THE PAPER, NOT OFFICIAL CODE. !!

Every other vendored baseline in ``external/`` is the authors' own release.
This one is not, because none exists -- the paper appears in Complex &
Intelligent Systems, which does not require an artefact release, and no public
repository accompanies it. Each routine below cites the paper equation or
algorithm number it implements so the transcription can be audited.

Structure (Algorithm 1)
-----------------------
Three populations evolve in parallel over the same candidate pool:

  P1  main       -- probabilistic two-parent crossover
  P2  auxiliary  -- multi-parent crossover that always retains the parent with
                    the largest hypervolume contribution (Algorithm 2)
  P3  auxiliary  -- multi-parent crossover biased toward novel genes via
                    frequency-based retention (Algorithm 3)

Each generation: crossover -> mutation -> merge with parent -> environmental
selection (non-dominated sorting; HV-based for P2). When the migration
condition fires, the three populations are pooled, sorted, and redistributed.

Objectives (Eq. 3), both maximised
----------------------------------
  f_acc(L) = |L n T_u| / |L|                            (Eq. 1)
  f_nov(L) = (1/|L|) * sum_{i in L} log2(|U|/(N_i+1))   (Eq. 2)

DEVIATION -- f_acc and the base recommender. See ``accuracy_mode`` in
``baselines/moea_miae.py``. Eq. 1 measures the list against T_u, "the items set
accepted by user u". The paper reports only hypervolume and spread over the
objective space and never runs a held-out evaluation, so T_u is not
disambiguated in the text. Reading it as the held-out set makes the accuracy
objective identical to the evaluation metric, so both readings are implemented
and the non-leaking one is the default.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


# ---------------------------------------------------------------------------
# Objectives (Eq. 1, Eq. 2)
# ---------------------------------------------------------------------------

def novelty_of_items(n_users_total: int, rating_counts: np.ndarray) -> np.ndarray:
    """Per-item novelty term of Eq. 2: log2(|U| / (N_i + 1)).

    Returned per item, so a list's novelty is the mean over its genes.
    """
    return np.log2(float(n_users_total) / (rating_counts.astype(np.float64) + 1.0))


def evaluate(pop: np.ndarray, acc_item: np.ndarray, nov_item: np.ndarray) -> np.ndarray:
    """Objective values for a population of lists. Shape (pop_size, 2), maximised.

    ``acc_item`` and ``nov_item`` are per-candidate vectors, so both objectives
    are means over each list's genes -- Eq. 1 reduces to a mean when the
    per-item accuracy term is an indicator of membership in T_u.
    """
    return np.column_stack([acc_item[pop].mean(axis=1), nov_item[pop].mean(axis=1)])


# ---------------------------------------------------------------------------
# Non-dominated sorting and the two environmental selections
# ---------------------------------------------------------------------------

def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """True if a dominates b under maximisation of every component."""
    return bool(np.all(a >= b) and np.any(a > b))


def fast_non_dominated_sort(F: np.ndarray) -> list:
    """Fast non-dominated sort (Deb et al.). F is maximised; returns fronts.

    The pairwise domination test is vectorised: ``ge`` and ``gt`` are computed
    once as (n, n) boolean matrices instead of looping over n(n-1)/2 pairs in
    Python. Identical semantics to ``_dominates`` -- a dominates b iff every
    component is >= and at least one is > -- just evaluated in one shot. This
    is the hot path (three populations x 400 generations per user).
    """
    n = len(F)
    counts = np.zeros(n, dtype=int)
    fronts: list = [[]]

    # dom[p, q] is True iff p dominates q.
    ge = np.all(F[:, None, :] >= F[None, :, :], axis=2)
    gt = np.any(F[:, None, :] > F[None, :, :], axis=2)
    dom = ge & gt
    counts = dom.sum(axis=0)
    dominated = [np.flatnonzero(dom[p]).tolist() for p in range(n)]

    for i in range(n):
        if counts[i] == 0:
            fronts[0].append(i)

    k = 0
    while fronts[k]:
        nxt = []
        for p in fronts[k]:
            for q in dominated[p]:
                counts[q] -= 1
                if counts[q] == 0:
                    nxt.append(q)
        k += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(F: np.ndarray) -> np.ndarray:
    """Standard NSGA-II crowding distance over one front."""
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for j in range(m):
        order = np.argsort(F[:, j])
        d[order[0]] = d[order[-1]] = np.inf
        span = F[order[-1], j] - F[order[0], j]
        if span < EPS:
            continue
        d[order[1:-1]] += (F[order[2:], j] - F[order[:-2], j]) / span
    return d


def hv_2d(F: np.ndarray, ref: np.ndarray) -> float:
    """Hypervolume of a maximised 2-objective set with respect to ``ref``.

    The paper takes "the origin of the coordinate system" as the reference
    point, so ref is (0, 0).
    """
    pts = F[np.all(F > ref, axis=1)]
    if len(pts) == 0:
        return 0.0
    pts = pts[np.argsort(-pts[:, 0])]          # first objective descending

    # Vectorised sweep. Walking the points in descending f1, only those whose
    # f2 exceeds every f2 seen so far contribute a slab; each such point adds
    # (x - ref_x) * (y - previous running maximum). np.maximum.accumulate gives
    # that running maximum in one pass, so the Python loop disappears.
    y = pts[:, 1]
    run = np.maximum.accumulate(y)
    prev = np.empty_like(run)
    prev[0] = ref[1]
    prev[1:] = np.maximum(run[:-1], ref[1])
    step = y - prev
    keep = step > 0
    if not keep.any():
        return 0.0
    return float(np.sum((pts[keep, 0] - ref[0]) * step[keep]))


def hv_contributions(F: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per-solution HV contribution: HV(all) - HV(all without i).

    Used by Algorithm 2 to pick the retained parent, and by the HV-based
    environmental selection that replaces crowding distance for P2.

    Two branches, both exact.

    Fast path -- when every point is mutually non-dominated and distinct, the
    union of dominated regions is a staircase and the area covered by point i
    ALONE is one rectangle:

        (x_i - x_{i+1}) * (y_i - y_{i-1})

    sorting by f1 descending (which puts f2 ascending), with x past the last
    point clamped to ref_x and y before the first clamped to ref_y. That is
    O(n log n) instead of n leave-one-out hypervolume evaluations.

    General path -- the rectangle identity FAILS as soon as the input holds a
    dominated point or a duplicate. Removing a front point then exposes points
    that were previously hidden underneath it, and that exposed area is part of
    HV(all) - HV(all without i); a duplicate likewise contributes nothing
    because its twin still covers the region. Both cases fall back to the
    explicit leave-one-out computation.

    ``environmental_selection`` always passes a single front, so it takes the
    fast path; ``crossover_hv`` passes a whole population and generally does not.
    """
    n = len(F)
    out = np.zeros(n)
    valid = np.flatnonzero(np.all(F > ref, axis=1))
    if len(valid) == 0:
        return out

    order = np.lexsort((-F[:, 1], -F[:, 0]))     # f1 desc, ties by f2 desc
    Fs = F[order]
    on_front = Fs[:, 1] > np.maximum.accumulate(
        np.concatenate(([-np.inf], Fs[:-1, 1]))
    )
    distinct = n == len(np.unique(F, axis=0))

    if not (on_front.all() and distinct and len(valid) == n):
        total = hv_2d(F, ref)
        for i in range(n):
            out[i] = total - hv_2d(np.delete(F, i, axis=0), ref)
        return out

    x, y = Fs[:, 0], Fs[:, 1]
    x_next = np.empty_like(x)
    x_next[:-1], x_next[-1] = x[1:], ref[0]
    y_prev = np.empty_like(y)
    y_prev[0], y_prev[1:] = ref[1], y[:-1]
    out[order] = (x - x_next) * (y - y_prev)
    return out


def environmental_selection(pop, F, n_keep, rng, use_hv=False, ref=None):
    """Truncate to ``n_keep`` by non-dominated sorting (Algorithm 1, lines 15-17).

    ``use_hv`` swaps crowding distance for the hypervolume contribution, which
    is the P2 selection the paper describes as "replacing the crowding distance
    metric with the HV indicator selection mechanism".
    """
    chosen: list = []
    for front in fast_non_dominated_sort(F):
        if len(chosen) + len(front) <= n_keep:
            chosen.extend(front)
            continue
        idx = np.array(front)
        score = hv_contributions(F[idx], ref) if use_hv else crowding_distance(F[idx])
        chosen.extend(idx[np.argsort(-score)][: n_keep - len(chosen)].tolist())
        break
    chosen = np.array(chosen[:n_keep], dtype=int)
    return pop[chosen], F[chosen]


# ---------------------------------------------------------------------------
# Crossover operators
# ---------------------------------------------------------------------------

def _repair(child: list, pool_size: int, rng, fill_order: np.ndarray) -> np.ndarray:
    """Make a child a valid list: unique genes, exact length.

    Duplicates are dropped and the shortfall is filled from ``fill_order``
    (candidates ranked by the accuracy term), keeping repair deterministic
    rather than injecting noise into the search.
    """
    seen, out = set(), []
    for g in child:
        g = int(g)
        if g not in seen:
            seen.add(g)
            out.append(g)
    need = len(child) - len(out)
    if need > 0:
        for g in fill_order:
            g = int(g)
            if g not in seen:
                out.append(g)
                seen.add(g)
                need -= 1
                if need == 0:
                    break
    while len(out) < len(child):
        g = int(rng.integers(pool_size))
        if g not in seen:
            seen.add(g)
            out.append(g)
    return np.array(out, dtype=int)


def crossover_probabilistic(pop, n_off, rng, alpha, pool_size, fill_order):
    """Main path (Fig. 2): shared genes kept, differing genes by coin flip.

    "Initially, the same genes from the two parent populations are retained in
    the offspring population. For the differing genes between the parent
    populations, a probabilistic approach is adopted ... when this number is
    less than the threshold alpha, child 1 inherits a gene from parent 1,
    otherwise it inherits a gene from parent 2."
    """
    L = pop.shape[1]
    out = []
    while len(out) < n_off:
        a = pop[rng.integers(len(pop))]
        b = pop[rng.integers(len(pop))]
        bset = set(b.tolist())
        shared = [int(g) for g in a if int(g) in bset]
        sset = set(shared)
        rest_a = [int(g) for g in a if int(g) not in sset]
        rest_b = [int(g) for g in b if int(g) not in sset]
        for first, second in ((rest_a, rest_b), (rest_b, rest_a)):
            child = list(shared)
            i = j = 0
            while len(child) < L:
                if rng.random() < alpha and i < len(first):
                    child.append(first[i])
                    i += 1
                elif j < len(second):
                    child.append(second[j])
                    j += 1
                elif i < len(first):
                    child.append(first[i])
                    i += 1
                else:
                    break
            out.append(_repair(child, pool_size, rng, fill_order))
            if len(out) >= n_off:
                break
    return np.array(out[:n_off], dtype=int)


def _multi_parent_probabilistic(parents, L, rng, pool_size, fill_order, bias=None):
    """Shared body of Algorithms 2 and 3: frequency-based multi-parent crossover.

    Genes appearing in at least ceil(n/2) parents (n odd) or n/2 (n even) are
    candidates for retention, each kept with probability

        P(gene) = (n_gene - 1) / n                                  (Eq. 4)

    Remaining slots are filled from the parent gene pool. ``bias``, when given,
    weights that fill toward novel items -- the only difference between the HV
    path and the novelty path.
    """
    n = len(parents)
    freq: dict = {}
    for p in parents:
        for g in p:
            g = int(g)
            freq[g] = freq.get(g, 0) + 1

    threshold = (n + 1) // 2 if n % 2 else n // 2
    child = [g for g, c in freq.items()
             if c >= threshold and rng.random() < (c - 1) / float(n)]

    if len(child) > L:
        child = child[:L]
    if len(child) < L:
        chosen = set(child)
        pool = [g for g in freq if g not in chosen]
        if pool:
            if bias is None:
                rng.shuffle(pool)
            else:
                w = bias[np.array(pool)].astype(np.float64)
                w = w - w.min() + EPS
                order = rng.choice(len(pool), size=len(pool), replace=False,
                                   p=w / w.sum())
                pool = [pool[i] for i in order]
            child.extend(pool[: L - len(child)])
    return _repair(child, pool_size, rng, fill_order)


def crossover_hv(pop, F, n_off, rng, n_parents, ref, pool_size, fill_order):
    """Algorithm 2 -- always retain the maximum-HV-contribution parent."""
    L = pop.shape[1]
    best = int(np.argmax(hv_contributions(F, ref)))
    others = [i for i in range(len(pop)) if i != best]
    out = []
    for _ in range(n_off):
        take = min(n_parents - 1, len(others))
        pick = rng.choice(others, size=take, replace=False) if take > 0 else []
        parents = [pop[best]] + [pop[i] for i in pick]
        out.append(_multi_parent_probabilistic(parents, L, rng, pool_size, fill_order))
    return np.array(out, dtype=int)


def crossover_novelty(pop, n_off, rng, n_parents, nov_item, pool_size, fill_order):
    """Algorithm 3 -- multi-parent crossover biased toward highly novel genes."""
    L = pop.shape[1]
    out = []
    for _ in range(n_off):
        pick = rng.choice(len(pop), size=min(n_parents, len(pop)), replace=False)
        out.append(_multi_parent_probabilistic(
            [pop[i] for i in pick], L, rng, pool_size, fill_order, bias=nov_item))
    return np.array(out, dtype=int)


# ---------------------------------------------------------------------------
# Mutation (Eq. 6, Algorithm 4)
# ---------------------------------------------------------------------------

def mutation_probability(n_mutated: int, n_pop: int, theta: float, eta: float) -> float:
    """Eq. 6 -- improved logistic-exponential decay.

        f(p) = [ 1 / (1 + e^(-theta * (1 - n_mut/n_pop))) - e^(-theta) ]
               * e^(-eta * n_mut/n_pop)

    The probability falls as more individuals in the round have already
    mutated, so early individuals explore and later ones are left alone.
    """
    r = n_mutated / float(max(n_pop, 1))
    return float((1.0 / (1.0 + np.exp(-theta * (1.0 - r))) - np.exp(-theta))
                 * np.exp(-eta * r))


def mutate(pop, rng, theta, eta, pool_size):
    """Algorithm 4 -- single-point mutation gated by Eq. 6."""
    out = pop.copy()
    n_mut = 0
    for i in range(len(out)):
        if rng.random() < mutation_probability(n_mut, len(out), theta, eta):
            present = set(out[i].tolist())
            for _ in range(20):
                g = int(rng.integers(pool_size))
                if g not in present:
                    out[i, rng.integers(out.shape[1])] = g
                    n_mut += 1
                    break
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

class MOEAMIAE:
    """MOEA-MIAE over one user's candidate pool.

    Defaults follow the paper's "Parameter settings": recommendation list
    length 10, 30 solutions, 5 crossover parents, 400 generations, theta 0.5,
    eta 1.
    """

    def __init__(self, list_size=10, n_solutions=30, n_parents=5, generations=400,
                 theta=0.5, eta=1.0, alpha=0.5, migration_interval=10, seed=42):
        self.L = list_size
        self.n = n_solutions
        self.n_parents = n_parents
        self.generations = generations
        self.theta = theta
        self.eta = eta
        self.alpha = alpha
        self.migration_interval = migration_interval
        self.seed = seed

    def _initialise(self, acc_item, nov_item, pool_size, rng):
        """Extreme-point-guided initialisation.

        "For user's objective value, we sort all the items corresponding to
        each objective. During the initialization of the population, we select
        the top n items in each objective dimension as the extreme value points
        for initialization."
        """
        by_acc = np.argsort(-acc_item)
        by_nov = np.argsort(-nov_item)
        pop = [by_acc[: self.L].copy(), by_nov[: self.L].copy()]
        cand = np.unique(np.concatenate([by_acc[: self.L * 2], by_nov[: self.L * 2]]))
        while len(pop) < self.n:
            pop.append(rng.choice(cand, size=min(self.L, len(cand)), replace=False))
        return np.array([_repair(list(p), pool_size, rng, by_acc) for p in pop[: self.n]])

    def run(self, acc_item: np.ndarray, nov_item: np.ndarray):
        """Evolve the three populations; return (final population, objectives)."""
        rng = np.random.default_rng(self.seed)
        pool_size = len(acc_item)
        if pool_size <= self.L:
            pop = np.arange(pool_size)[: self.L].reshape(1, -1)
            return pop, evaluate(pop, acc_item, nov_item)

        fill_order = np.argsort(-acc_item)
        ref = np.zeros(2)

        pops = [self._initialise(acc_item, nov_item, pool_size, rng) for _ in range(3)]
        Fs = [evaluate(p, acc_item, nov_item) for p in pops]

        for gen in range(self.generations):
            offs = [
                crossover_probabilistic(
                    pops[0], self.n, rng, self.alpha, pool_size, fill_order),
                crossover_hv(
                    pops[1], Fs[1], self.n, rng, self.n_parents, ref, pool_size, fill_order),
                crossover_novelty(
                    pops[2], self.n, rng, self.n_parents, nov_item, pool_size, fill_order),
            ]
            for k in range(3):
                child = mutate(offs[k], rng, self.theta, self.eta, pool_size)
                merged = np.vstack([child, pops[k]])                  # lines 11-13
                Fm = evaluate(merged, acc_item, nov_item)
                pops[k], Fs[k] = environmental_selection(
                    merged, Fm, self.n, rng, use_hv=(k == 1), ref=ref)

            # Migration (lines 18-22): pool all three, sort, redistribute.
            if self.migration_interval and (gen + 1) % self.migration_interval == 0:
                merged = np.vstack(pops)
                Fm = evaluate(merged, acc_item, nov_item)
                sel, Fsel = environmental_selection(merged, Fm, self.n, rng, ref=ref)
                pops = [sel.copy() for _ in range(3)]
                Fs = [Fsel.copy() for _ in range(3)]

        return pops[0], Fs[0]                                         # line 25
