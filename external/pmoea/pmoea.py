"""PMOEA -- probabilistic multi-objective evolutionary algorithm for recommendation.

    Laizhong Cui, Peng Ou, Xianghua Fu, Zhenkun Wen, Nan Lu.
    "A novel multi-objective evolutionary algorithm for recommendation systems."
    J. Parallel Distrib. Comput. 103 (2017) 53-63.
    http://dx.doi.org/10.1016/j.jpdc.2016.10.014

!! THIS IS A REIMPLEMENTATION FROM THE PAPER, NOT OFFICIAL CODE. !!

No public repository accompanies the paper. Every routine cites the equation or
section it implements so the transcription can be audited.

Structure
---------
One chromosome encodes the recommendation lists for ALL users at once
(Section 3.3.1, Fig. 3): length = |U| x L, each gene an item, an item appearing
at most once within a user's own sub-list. Crossover and mutation act on each
user's sub-list independently ("the initialization, and crossover are operated
for each corresponding recommendation list"), while the two objectives are
aggregates over every user, so selection is global NSGA-II over the population.

Objectives (Eq. 16), both maximised
-----------------------------------
  f1 = PR = sum_u sum_{i in L_u} r_{u,i} / (|U| * |L|)              (Eq. 10)
  f2 = D  = mean_u diversity(L_u)                                    (Eq. 15)

with the topic-diversity chain

  q_j            = |s_{Lu,j} n z_Lu| / |z_Lu|                        (Eq. 12)
  H(L_u)         = -sum_j q_j log q_j                                (Eq. 11)
  Div(L_u)       = (|s_Lu| / N_t) * H(L_u)                           (Eq. 13)
  diversity(L_u) = -(sum_i (|t_xi|/|z_Lu|) log(|t_xi|/|z_Lu|)) * Div(L_u)  (Eq. 14)

where z_Lu is the multiset of topics over the list, s_Lu the distinct topics,
|t_xi| the number of topics on item x_i, and N_t the number of topic kinds in
the whole system (19 genres for MovieLens).

r_{u,i} is the EVALUATED (predicted) rating, per Section 3.2.1 -- "our objective
function of accuracy is also based on the evaluated rating of items" -- so no
ground truth enters the objective. That is the main structural difference from
MOEA-MIAE, whose Eq. 1 is ambiguous on this point.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


# ---------------------------------------------------------------------------
# Objectives
# ---------------------------------------------------------------------------

def accuracy_objective(pop: np.ndarray, pool_ratings: np.ndarray) -> np.ndarray:
    """f1 = PR, Eq. 10 -- mean evaluated rating over every recommended slot.

    ``pop``          : (NP, n_users, L) pool-local gene indices
    ``pool_ratings`` : (n_users, pool_size) predicted rating of each pool item
    """
    rows = np.arange(pop.shape[1])[None, :, None]
    return pool_ratings[rows, pop].mean(axis=(1, 2))


def diversity_objective(pop: np.ndarray, pool_topics: np.ndarray,
                        n_topic_kinds: int) -> np.ndarray:
    """f2 = D, Eq. 15 -- mean of the Eq. 14 topic diversity over users.

    ``pool_topics`` : (n_users, pool_size, n_topics) 0/1 topic membership.

    Vectorised over the whole population: the per-list topic counts are one
    gather plus a sum, so the Eq. 11-14 chain becomes array arithmetic.
    """
    NP, n_users, L = pop.shape
    rows = np.arange(n_users)[None, :, None]

    # (NP, n_users, L, n_topics) -> per-list topic counts
    sel = pool_topics[rows, pop]
    counts = sel.sum(axis=2)                       # (NP, n_users, n_topics)
    z = counts.sum(axis=2, keepdims=True)          # |z_Lu|: total topic slots
    z = np.maximum(z, EPS)

    # Eq. 12 + Eq. 11 -- entropy of the topic distribution.
    q = counts / z
    H = -np.sum(np.where(q > 0, q * np.log(np.maximum(q, EPS)), 0.0), axis=2)

    # Eq. 13 -- scaled by the share of the catalogue's topic kinds present.
    s = (counts > 0).sum(axis=2)                   # |s_Lu|
    Div = (s / float(max(n_topic_kinds, 1))) * H

    # Eq. 14 -- weighted by how many topics each individual item carries.
    t = sel.sum(axis=3)                            # (NP, n_users, L) = |t_xi|
    p = t / z                                      # z broadcasts over L
    inner = -np.sum(np.where(p > 0, p * np.log(np.maximum(p, EPS)), 0.0), axis=2)

    return (inner * Div).mean(axis=1)              # Eq. 15


def evaluate(pop, pool_ratings, pool_topics, n_topic_kinds) -> np.ndarray:
    """Both objectives, shape (NP, 2), maximised (Eq. 16)."""
    return np.column_stack([
        accuracy_objective(pop, pool_ratings),
        diversity_objective(pop, pool_topics, n_topic_kinds),
    ])


# ---------------------------------------------------------------------------
# NSGA-II machinery (Section 3.1: "based on NSGA-II")
# ---------------------------------------------------------------------------

def fast_non_dominated_sort(F: np.ndarray) -> list:
    """Fronts of a maximised objective array, vectorised domination test."""
    n = len(F)
    ge = np.all(F[:, None, :] >= F[None, :, :], axis=2)
    gt = np.any(F[:, None, :] > F[None, :, :], axis=2)
    dom = ge & gt
    counts = dom.sum(axis=0)
    dominated = [np.flatnonzero(dom[p]).tolist() for p in range(n)]

    fronts = [[i for i in range(n) if counts[i] == 0]]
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
    n, m = F.shape
    if n <= 2:
        return np.full(n, np.inf)
    d = np.zeros(n)
    for j in range(m):
        order = np.argsort(F[:, j])
        d[order[0]] = d[order[-1]] = np.inf
        span = F[order[-1], j] - F[order[0], j]
        if span < EPS:
            continue
        d[order[1:-1]] += (F[order[2:], j] - F[order[:-2], j]) / span
    return d


def environmental_selection(pop, F, n_keep):
    """Step 4 -- keep the best ``n_keep`` by front rank then crowding."""
    chosen: list = []
    for front in fast_non_dominated_sort(F):
        if len(chosen) + len(front) <= n_keep:
            chosen.extend(front)
            continue
        idx = np.array(front)
        cd = crowding_distance(F[idx])
        chosen.extend(idx[np.argsort(-cd)][: n_keep - len(chosen)].tolist())
        break
    sel = np.array(chosen[:n_keep], dtype=int)
    return pop[sel], F[sel]


# ---------------------------------------------------------------------------
# Multi-parent probability genetic operator (Section 3.3.2 A, Eq. 17)
# ---------------------------------------------------------------------------

def multi_parent_crossover(parents: np.ndarray, L: int, pool_size: int,
                           rng) -> np.ndarray:
    """One offspring sub-list from ``pn`` parent sub-lists.

    Counts how often each gene occurs across the parents, converts that to an
    inheritance probability

        p_i = (k_i - 1) / max(K)                                    (Eq. 17)

    and accepts gene i when a fresh uniform beta < p_i. Rejected genes and any
    with p_i = 0 go to the candidate set; if the child is short, it is topped up
    at random from that set, then from the wider pool -- "when the length of a
    new solution is less than the length of the solution space, we can randomly
    select some genes that are not selected in the parent solutions".
    """
    genes, k = np.unique(parents, return_counts=True)
    kmax = float(k.max())
    p = (k - 1) / kmax if kmax > 0 else np.zeros_like(k, dtype=float)

    accept = rng.random(len(genes)) < p
    child = genes[accept].tolist()
    candidates = genes[~accept].tolist()

    if len(child) > L:
        child = rng.permutation(child)[:L].tolist()
    if len(child) < L:
        rng.shuffle(candidates)
        for g in candidates:
            if len(child) >= L:
                break
            child.append(int(g))
    if len(child) < L:
        chosen = set(child)
        extra = [g for g in rng.permutation(pool_size).tolist() if g not in chosen]
        child.extend(extra[: L - len(child)])
    return np.array(child[:L], dtype=np.int64)


def crossover_population(pop, n_parents, rng, pool_size):
    """Apply the operator to every user's sub-list of every solution."""
    NP, n_users, L = pop.shape
    out = np.empty_like(pop)
    for s in range(NP):
        picks = rng.choice(NP, size=min(n_parents, NP), replace=False)
        for u in range(n_users):
            out[s, u] = multi_parent_crossover(pop[picks, u], L, pool_size, rng)
    return out


def mutate(pop, rng, pm, pool_size):
    """Section 3.3.2 B -- single-point mutation, gate ``pm`` (Table 1: 0.5).

    "For each solution, we randomly select a gene, and generate a random number.
    If the generated random number is larger than 0.5, we will give the gene a
    mutation operator." The replacement must differ from the genes already in
    that same recommendation list.
    """
    out = pop.copy()
    NP, n_users, L = out.shape
    for s in range(NP):
        for u in range(n_users):
            if rng.random() <= pm:
                continue
            present = set(out[s, u].tolist())
            for _ in range(20):
                g = int(rng.integers(pool_size))
                if g not in present:
                    out[s, u, rng.integers(L)] = g
                    break
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

class PMOEA:
    """PMOEA over all users simultaneously.

    Defaults are Table 1: L=10, NP=100, pn=5, pm=0.5, gmax=500.
    """

    def __init__(self, list_size=10, n_solutions=100, n_parents=5,
                 p_mutation=0.5, generations=500, seed=42):
        self.L = list_size
        self.NP = n_solutions
        self.pn = n_parents
        self.pm = p_mutation
        self.generations = generations
        self.seed = seed

    def _initialise(self, n_users, pool_size, rng):
        """Section 3.3.1 -- one solution seeded with the top-L by evaluated
        rating (pool index 0..L-1, since pools arrive rating-sorted), the rest
        random."""
        pop = np.empty((self.NP, n_users, self.L), dtype=np.int64)
        pop[0] = np.tile(np.arange(self.L), (n_users, 1))
        for s in range(1, self.NP):
            for u in range(n_users):
                pop[s, u] = rng.choice(pool_size, size=self.L, replace=False)
        return pop

    def run(self, pool_ratings: np.ndarray, pool_topics: np.ndarray,
            n_topic_kinds: int):
        """Evolve; return (population, objectives) at the final generation."""
        rng = np.random.default_rng(self.seed)
        n_users, pool_size = pool_ratings.shape

        pop = self._initialise(n_users, pool_size, rng)
        F = evaluate(pop, pool_ratings, pool_topics, n_topic_kinds)

        for _ in range(self.generations):
            child = crossover_population(pop, self.pn, rng, pool_size)
            child = mutate(child, rng, self.pm, pool_size)
            merged = np.concatenate([pop, child], axis=0)
            Fm = evaluate(merged, pool_ratings, pool_topics, n_topic_kinds)
            pop, F = environmental_selection(merged, Fm, self.NP)

        return pop, F
