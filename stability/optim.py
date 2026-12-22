"""NSGA-II / NSGA-III / MOEA-D over ranking weights, with stability margins (plan Section 6).

A policy is w = (w1, w2, w3) in [0, 1]^3 (or (w1, w2) with w3 fixed for the fixed-penalty
baseline). Objectives are observable only:
    F1 observed user utility (max), F2 exposure Gini (min), F3 provider coverage (max).
Variant A adds the constraint g = tau - M(w) <= 0; variant B adds -M(w) as a 4th objective.
"""
import numpy as np
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions

from . import sim


class RoundContext:
    """Everything one round's optimisation needs, precomputed once per round.

    s_norm      : min-max normalised observed scores for the optimisation users, under the
                  current strategies z (the margin uses its own copies below).
    boost       : b_j(t) from last round's exposure.
    flags       : this round's actual detector flags phi(t).
    """

    def __init__(self, world, users, z, flags, boost, invasion_fraction, draws, rng, use_true=False):
        self.world, self.users, self.z, self.flags = world, users, z, flags
        self.boost = boost if boost is not None else np.zeros(world.n_providers)
        cand = None if world.cand is None else world.cand[users]
        base = sim.true_quality(world, z, users) if use_true else sim.observed_scores(world, z, users)
        self.s_norm = sim.minmax_rows(base, cand)
        # Invasion profile: all strategic honest except a random fraction epsilon that cheats.
        strategic = np.flatnonzero(world.strategic)
        n_inv = max(1, int(round(invasion_fraction * len(strategic))))
        self.z_inv = np.zeros_like(z)
        self.z_inv[rng.choice(strategic, size=n_inv, replace=False)] = 1.0
        self.s_norm_inv = sim.minmax_rows(sim.observed_scores(world, self.z_inv, users), cand)
        # Common detector draws for the margins (same draws for every candidate policy).
        self.flag_draws_now = [sim.draw_flags(world, z, rng) for _ in range(draws)]
        self.flag_draws_inv = [sim.draw_flags(world, self.z_inv, rng) for _ in range(draws)]

    def evaluate(self, w):
        """(F1, F2, F3) of policy w under this round's actual flags."""
        S = sim.scores(self.world, w, self.s_norm, self.boost, self.flags)
        lists = sim.top_k(S, self.world.K)
        E = sim.exposure(self.world, lists)
        return sim.observed_utility(self.world, lists, self.s_norm), sim.gini(E), sim.coverage(E)

    def _margin(self, w, s_norm, z, draws):
        vals = []
        for flags in draws:
            S = sim.scores(self.world, w, s_norm, self.boost, flags)
            E = sim.exposure(self.world, sim.top_k(S, self.world.K))
            m = sim.margin(self.world, E, z)
            if np.isfinite(m):
                vals.append(m)
        return float(np.mean(vals)) if vals else np.nan

    def margins(self, w):
        """(M_now, M_inv). M_now is undefined (nan) when everyone plays one strategy."""
        return (self._margin(w, self.s_norm, self.z, self.flag_draws_now),
                self._margin(w, self.s_norm_inv, self.z_inv, self.flag_draws_inv))


def combined_margin(m_now, m_inv, which):
    if which == "now":
        return m_now if np.isfinite(m_now) else m_inv
    if which == "inv":
        return m_inv
    vals = [m for m in (m_now, m_inv) if np.isfinite(m)]
    return min(vals) if vals else np.nan


class RankingProblem(Problem):
    """pymoo problem over the ranking weights.

    stability: None (plain), "constraint" (variant A) or "objective" (variant B).
    margin_mode: "both", "now" or "inv" (ablation).
    fixed_w3: if set, w3 is fixed and only (w1, w2) are searched.
    """

    def __init__(self, ctx, stability=None, tau=0.05, margin_mode="both", fixed_w3=None):
        self.ctx, self.stability, self.tau = ctx, stability, tau
        self.margin_mode, self.fixed_w3 = margin_mode, fixed_w3
        n_var = 2 if fixed_w3 is not None else 3
        n_obj = 4 if stability == "objective" else 3
        n_ieq = 1 if stability == "constraint" else 0
        super().__init__(n_var=n_var, n_obj=n_obj, n_ieq_constr=n_ieq, xl=0.0, xu=1.0)

    def full_w(self, x):
        return np.array([x[0], x[1], self.fixed_w3]) if self.fixed_w3 is not None else np.asarray(x)

    def _evaluate(self, X, out, *args, **kwargs):
        F, G = [], []
        for x in X:
            w = self.full_w(x)
            f1, f2, f3 = self.ctx.evaluate(w)
            row = [-f1, f2, -f3]
            if self.stability is not None:
                m = combined_margin(*self.ctx.margins(w), self.margin_mode)
                m = -1e3 if not np.isfinite(m) else m
                if self.stability == "objective":
                    row.append(-m)
                else:
                    G.append([self.tau - m])
            F.append(row)
        out["F"] = np.array(F)
        if self.stability == "constraint":
            out["G"] = np.array(G)


def make_algorithm(name, pop_size, sampling, n_obj):
    if name == "nsga2":
        return NSGA2(pop_size=pop_size, sampling=sampling, eliminate_duplicates=True)
    ref_dirs = get_reference_directions("das-dennis", n_obj, n_partitions=8 if n_obj == 3 else 4)
    if name == "nsga3":
        return NSGA3(ref_dirs=ref_dirs, pop_size=max(pop_size, len(ref_dirs)), sampling=sampling)
    if name == "moead":
        # MOEA/D keeps exactly one solution per reference direction, so the start must have
        # len(ref_dirs) rows: trim a warm start, or pad it with random points.
        n = len(ref_dirs)
        X = np.asarray(sampling)
        if len(X) >= n:
            X = X[:n]
        else:
            X = np.vstack([X, np.random.default_rng(len(X)).random((n - len(X), X.shape[1]))])
        return MOEAD(ref_dirs=ref_dirs, n_neighbors=10, prob_neighbor_mating=0.7, sampling=X)
    raise ValueError(f"unknown algorithm {name!r}")


def run_moo(problem, algorithm_name, pop_size, n_gen, warm_X, seed):
    """Run one optimisation; returns (front_X, front_F, front_G, final_population_X)."""
    sampling = warm_X if warm_X is not None and len(warm_X) >= 2 else np.random.default_rng(seed).random(
        (pop_size, problem.n_var))
    algo = make_algorithm(algorithm_name, pop_size, sampling, problem.n_obj)
    res = minimize(problem, algo, ("n_gen", n_gen), seed=seed, verbose=False)
    pop_X = res.pop.get("X")
    if res.X is None:   # nothing feasible: keep the least-violating member as the "front"
        cv = res.pop.get("CV").ravel()
        best = int(np.argmin(cv))
        return pop_X[[best]], res.pop.get("F")[[best]], res.pop.get("G")[[best]], pop_X, False
    X = np.atleast_2d(res.X)
    F = np.atleast_2d(res.F)
    G = np.atleast_2d(res.G) if res.G is not None else None
    return X, F, G, pop_X, True


# ---------------------------------------------------------------------------
# Final selection: Nash bargaining with knee-point fallback (plan Section 6.4)
# ---------------------------------------------------------------------------

def nash_select(F3, d):
    """F3 rows are (F1, F2, F3) observed objectives (F1, F3 max; F2 min).

    u = (F1, 1 - F2, F3); returns the row maximising sum log(u - d) over rows with u > d,
    or None if no row improves on d for every stakeholder.
    """
    U = np.column_stack([F3[:, 0], 1.0 - F3[:, 1], F3[:, 2]])
    gain = U - d
    ok = (gain > 0).all(axis=1)
    if not ok.any():
        return None
    score = np.where(ok, np.log(np.where(ok[:, None], gain, 1.0)).sum(1), -np.inf)
    return int(np.argmax(score))


def knee_select(F3):
    """Smallest normalised distance to the ideal point (F1 max, F2 min, F3 max)."""
    U = np.column_stack([F3[:, 0], 1.0 - F3[:, 1], F3[:, 2]])
    lo, hi = U.min(0), U.max(0)
    norm = (hi - U) / np.maximum(hi - lo, 1e-12)
    return int(np.argmin(np.linalg.norm(norm, axis=1)))
