"""Multi-stakeholder re-ranking baselines for the stability comparison (reviewer comment 8).

Three published methods, each turned into a per-round deployment step. They see exactly what the
platform sees in the main comparison, the normalised observed scores (cheating inflates them),
and nothing else about honesty: none of them uses the detector flag or the stability condition.

    cpfair   CPFair, Naghiaei, Rahmani, Deldjoo, SIGIR 2022. The authors' official LP
             (external/cpfair/fair_model.py, loaded unchanged) with consumer-group fairness
             (active vs inactive users) and producer-group fairness (short-head vs long-tail videos).
    pmmf     P-MMF, Xu et al., WWW 2023. Provider max-min fairness; providers are the video authors.
             The allocation loop is the authors' (external/pmmf/p_mmf.py, pmmf_allocate). Their
             dual-projection step is solved here in closed form instead of with cvxpy: same QP,
             same answer, see `project_dual` and the test that compares it with the official solver.
    pmoea    PMOEA, Cui et al., J. Parallel Distrib. Comput. 2017, reimplemented from the paper
             (external/pmoea/pmoea.py; there is no official code), with one added stakeholder
             objective, provider-exposure equity, so that it is multi-stakeholder. Run with a much
             smaller budget than the paper's (see configs/stability.yaml).
"""
import contextlib
import importlib.util
import io
import math
import os
import sys

import numpy as np

from . import sim

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPS = 1e-12


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(BASE, *path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# CPFair
# ---------------------------------------------------------------------------

class _Len:
    """Stands in for a user's list of training items: CPFair only reads len()."""

    def __init__(self, n):
        self.n = max(1, int(n))

    def __len__(self):
        return self.n


class _Eval:
    def __init__(self, total_users):
        self.total_users = total_users


_CPFAIR = None


def cpfair(world, side, s_norm, cfg):
    global _CPFAIR
    if _CPFAIR is None:
        _CPFAIR = _load(("external", "cpfair", "fair_model.py"), "_stab_cpfair")
    mod = _CPFAIR
    m, n = s_norm.shape
    K, topk = world.K, max(cfg["topk"], world.K)

    cand = sim.top_k(s_norm, topk)                                   # (m, topk), best first
    scores = np.take_along_axis(s_norm, cand, axis=1)
    if world.cand is not None and (scores < 0).any():
        raise ValueError(f"CPFair topk={topk} exceeds the number of candidate videos of some user")

    # Official groups: short head = most popular 20% of items; active = most active 5% of users.
    head = np.zeros(n, dtype=bool)
    head[np.argsort(-side.item_popularity, kind="stable")[: max(1, int(n * cfg["short_head_frac"]))]] = True
    active = np.zeros(m, dtype=bool)
    active[np.argsort(-side.user_activity, kind="stable")[: max(1, int(m * cfg["active_user_frac"]))]] = True

    mod.S = scores.tolist()
    # Positional gain from the platform's own relevance estimate, never from true quality
    # (the same choice as the official notebook's no-leakage reading; see AGENTS.md rule 4).
    mod.Ahelp = [[1.0 / math.log2(r + 2) for r in range(topk)] for _ in range(m)]
    mod.Ihelp = [[[1, 0] if head[cand[u, j]] else [0, 1] for j in range(topk)] for u in range(m)]
    mod.U = [[1, 0] if active[u] else [0, 1] for u in range(m)]
    mod.train_checkins = {u: _Len(side.user_activity[u]) for u in range(m)}
    mod.eval_method = _Eval(m)
    mod.topk, mod.no_user_groups, mod.no_item_groups, mod.K_RECOMMEND = topk, 2, 2, K

    with contextlib.redirect_stdout(io.StringIO()):
        W, _ = mod.fairness_optimisation(fairness=cfg["mode"], uepsilon=cfg["uepsilon"],
                                         iepsilon=cfg["iepsilon"])
    weight = np.array([[0.0 if getattr(W[u][j], "x", None) is None else float(W[u][j].x)
                        for j in range(topk)] for u in range(m)])
    # Highest-weight slots are the recommendation; ties broken by relevance (as in the official
    # evaluation of the notebook).
    order = np.lexsort((-scores, -weight), axis=1)[:, :K]
    return np.take_along_axis(cand, order, axis=1)


# ---------------------------------------------------------------------------
# P-MMF
# ---------------------------------------------------------------------------

def project_dual(d, rho, lam):
    """Exact solution of the QP in the official `CPU_layer`.

        minimise    sum_i (rho_i a_i - rho_i d_i)^2
        subject to  sum_{j <= i} rho_j a_j >= -lam      for every prefix i

    With y = rho * a, c = rho * d, C = cumsum(c) and S = cumsum(y - c), this is
    "minimise sum (S_i - S_{i-1})^2 subject to S_i >= -lam - C_i, S_0 = 0, S_m free": a taut
    string over the lower barrier l_i = -lam - C_i. Its solution is the least concave majorant of
    the points (0, 0), (i, l_i), held flat after its peak because the right end is free. That
    takes O(m) with a monotone stack instead of a QP with m constraints.
    """
    c = rho * d
    l = -lam - np.cumsum(c)
    if l.max() <= 0.0:                      # S = 0 is feasible: the constraints are inactive
        return d.copy()
    m = len(d)
    xs = np.arange(m + 1, dtype=np.float64)
    ys = np.concatenate(([0.0], l))
    hull = [0]
    for i in range(1, m + 1):               # upper hull (least concave majorant)
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (ys[b] - ys[a]) * (xs[i] - xs[b]) <= (ys[i] - ys[b]) * (xs[b] - xs[a]):
                hull.pop()
            else:
                break
        hull.append(i)
    S = np.interp(xs, xs[hull], ys[hull])
    S = np.maximum.accumulate(S)            # flat after the peak (free right end)
    y = c + np.diff(S)
    return y / rho


def _next_dual(eta, rho, dual, gradient, lam):
    """The official `compute_next_dual`, with the closed-form projection."""
    tilde = dual - eta * gradient / rho / rho
    order = np.argsort(tilde * rho)
    out = project_dual(tilde[order], rho[order], lam)
    return out[order.argsort()]


def pmmf_allocate_fast(batch_ui, owner, n_prov, rho, K, eta, alpha, lam, avail=None):
    """The official `pmmf_allocate`, with A @ v written as v[owner] and the fast projection.

    A is the item-to-provider indicator, so A @ mu == mu[owner], A @ b == b[owner] and
    A[x].sum(0) == bincount(owner[x]); every other line is the official one.

    `avail` (T, n bool, optional) marks the videos each user may be shown (slate data). A video
    that is not available is pushed far below every other, exactly as the official code already
    does for providers whose budget is used up. Without `avail` nothing changes.
    """
    T = batch_ui.shape[0]
    mu = np.zeros(n_prov)
    B = T * K * rho
    eta = eta / np.sqrt(T)
    cusum = np.zeros(n_prov)
    out = []
    for t in range(T):
        x_title = batch_ui[t, :] - mu[owner]
        mask = (1.0 - (B > 0).astype(float)[owner]) * -10000.0
        if avail is not None:
            mask = mask + (~avail[t]) * -1e9
        x = np.argsort(x_title + mask, axis=-1)[::-1]
        alloc = x[:K]
        alloc = alloc[np.argsort(batch_ui[t, alloc])[::-1]]
        out.append(alloc)
        counts = np.bincount(owner[alloc], minlength=n_prov).astype(float)
        B = B - counts
        gradient = -counts / K + B / (T * K)
        gradient = alpha * gradient + (1 - alpha) * cusum
        cusum = gradient
        mu = _next_dual(eta, rho, mu, gradient, lam)
    return out


def pmmf(world, side, s_norm, cfg, rng):
    m, n = s_norm.shape
    N, owner = world.n_providers, world.owner
    provider_len = np.bincount(owner, minlength=N).astype(float)
    rho = (1.0 + 1.0 / N) * provider_len / provider_len.sum()
    order = rng.permutation(m)              # arrival order of the users in this round
    lists = np.empty((m, world.K), dtype=np.int64)
    step = max(1, min(cfg["batch_size"], m))
    for s in range(0, m, step):
        rows = order[s:s + step]
        avail = (s_norm[rows] >= 0) if world.cand is not None else None   # slate data: candidates only
        res = pmmf_allocate_fast(s_norm[rows].astype(np.float64), owner, N, rho, world.K,
                                 cfg["eta"], cfg["alpha"], cfg["lambd"], avail)
        lists[rows] = np.array(res)
    return lists


# ---------------------------------------------------------------------------
# PMOEA with a provider objective
# ---------------------------------------------------------------------------

_PMOEA = None


def _exposure_equity(world, items, theta):
    """1 - Gini of the normalised provider exposure of one solution's lists."""
    owners = world.owner[items]
    e = np.bincount(owners.ravel(), weights=np.broadcast_to(theta, owners.shape).ravel(),
                    minlength=world.n_providers)
    tot = e.sum()
    return 1.0 - sim.gini(world.n_providers * e / tot) if tot > 0 else 0.0


def pmoea(world, side, s_norm, cfg, rng):
    global _PMOEA
    if _PMOEA is None:
        _PMOEA = _load(("external", "pmoea", "pmoea.py"), "_stab_pmoea")
    mod = _PMOEA
    m, n = s_norm.shape
    L, pool_size = world.K, cfg["candidate_pool"]

    pool_idx = sim.top_k(s_norm, pool_size)                          # rating-sorted pools
    ratings = np.take_along_axis(s_norm, pool_idx, axis=1).astype(np.float64)
    if world.cand is not None and (ratings < 0).any():
        raise ValueError(f"PMOEA candidate_pool={pool_size} exceeds the number of candidate videos of some user")
    topics = side.topics[pool_idx]                                   # (m, pool, T)
    n_kinds = side.topics.shape[1]
    rows = np.arange(m)[:, None]

    def evaluate(pop):
        f1 = mod.accuracy_objective(pop, ratings)
        f2 = mod.diversity_objective(pop, topics, n_kinds)
        f3 = np.array([_exposure_equity(world, pool_idx[rows, p], world.theta) for p in pop])
        return np.column_stack([f1, f2, f3])

    algo = mod.PMOEA(list_size=L, n_solutions=cfg["n_solutions"], n_parents=cfg["n_parents"],
                     p_mutation=cfg["p_mutation"], generations=cfg["generations"])
    pop = algo._initialise(m, pool_size, rng)
    F = evaluate(pop)
    for _ in range(cfg["generations"]):
        child = mod.crossover_population(pop, cfg["n_parents"], rng, pool_size)
        child = mod.mutate(child, rng, cfg["p_mutation"], pool_size)
        merged = np.concatenate([pop, child], axis=0)
        pop, F = mod.environmental_selection(merged, evaluate(merged), cfg["n_solutions"])

    lo, hi = F.min(0), F.max(0)                                      # knee: closest to the ideal
    norm = (F - lo) / np.where(hi - lo > 0, hi - lo, 1.0)
    best = pop[int(np.argmin(np.linalg.norm(norm - 1.0, axis=1)))]   # (m, L) pool-local genes
    items = pool_idx[rows, best]
    sc = np.take_along_axis(s_norm, items, axis=1)
    return np.take_along_axis(items, np.argsort(-sc, axis=1, kind="stable"), axis=1)


# ---------------------------------------------------------------------------

NAMES = ("cpfair", "cpfair_strong", "pmmf", "pmoea")


def deploy(name, world, side, s_norm, cfg, rng):
    """(m, K) item lists for all users from re-ranker `name`; `cfg` is cfg['rerankers'][name].

    `cpfair_strong` is CPFair with larger fairness weights (a sensitivity check, set in the config):
    at the official weights CPFair returns the same lists as plain top-K."""
    if name in ("cpfair", "cpfair_strong"):
        return cpfair(world, side, s_norm, cfg)
    if name == "pmmf":
        return pmmf(world, side, s_norm, cfg, rng)
    if name == "pmoea":
        return pmoea(world, side, s_norm, cfg, rng)
    raise ValueError(f"unknown re-ranker {name!r}")
