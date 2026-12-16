"""Cooperative bargaining over ranking policies: Nash and Kalai-Smorodinsky.

Each solve is a mirror-ascent loop on the doubly stochastic policy Q:
    Q <- Sinkhorn(Q * exp(eta * grad F(Q)))
with a backtracking step size. A step is accepted only if F increases, so a
point that violates a Nash barrier (some U_k <= d_k, objective -inf) is never taken.
"""
import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch

from .problem import ListProblem, PLAYERS
from .sinkhorn import decode_ranking, sinkhorn, uniform_policy

NEG_INF = float("-inf")


@dataclass
class SolverConfig:
    method: str = "frank_wolfe"  # "frank_wolfe" (exact feasibility) or "mirror" (spec's Sinkhorn ascent)
    step: float = 1.0        # initial step, relative to the gradient's largest entry
    tol: float = 1e-4        # stop: relative objective change (mirror) or Frank-Wolfe gap (FW)
    max_iter: int = 1000
    tau: float = 1e-2        # soft-min temperature for the KS objective
    margin: float = 1e-6     # slack used when a disagreement point is lowered
    feas_tol: float = 1e-3   # a projection this far from doubly stochastic is rejected


def mirror_ascent(problem: ListProblem, F: Callable, Q0: torch.Tensor, cfg: SolverConfig):
    """Maximise F(utilities(Q)) over doubly stochastic Q. Returns (Q, info)."""
    def value(Q):
        with torch.no_grad():
            return float(F(problem.utilities(Q)))

    Q = Q0.clone()
    f = value(Q)
    if not math.isfinite(f):
        raise ValueError("start point is infeasible for the objective")
    iters, rel_change = 0, float("inf")
    for iters in range(1, cfg.max_iter + 1):
        Qg = Q.clone().requires_grad_(True)
        F(problem.utilities(Qg)).backward()
        G = Qg.grad
        scale = float(G.abs().max())
        if scale == 0.0:
            break
        eta = cfg.step / scale
        accepted = False
        while eta > 1e-14:
            Qn, err = sinkhorn(Q * torch.exp(eta * G))
            fn = value(Qn) if err < cfg.feas_tol else NEG_INF
            if math.isfinite(fn) and fn > f:
                accepted = True
                break
            eta *= 0.5
        if not accepted:
            break
        rel_change = (fn - f) / (abs(f) + 1e-12)
        Q, f = Qn, fn
        if rel_change < cfg.tol:
            break
    return Q, {"iterations": iters, "objective": f, "rel_change": rel_change,
               "converged": rel_change < cfg.tol, "method": "mirror"}


def frank_wolfe(problem: ListProblem, F: Callable, Q0: torch.Tensor, cfg: SolverConfig):
    """Maximise a concave F(utilities(Q)) over the doubly stochastic set by Frank-Wolfe.

    The linear oracle is the exact assignment (Hungarian) maximising <grad F, S> over
    deterministic lists S, so each step is a convex combination of permutation matrices:
    feasibility is exact, with no projection. The step is a golden-section line search
    on [0, 1]. Stops when the Frank-Wolfe gap (an upper bound on the sub-optimality of a
    concave F) is below tol relative to |F|.
    """
    def value(Q):
        with torch.no_grad():
            return float(F(problem.utilities(Q)))

    Q = Q0.clone()
    f = value(Q)
    if not math.isfinite(f):
        raise ValueError("start point is infeasible for the objective")
    gap, iters = float("inf"), 0
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for iters in range(1, cfg.max_iter + 1):
        Qg = Q.clone().requires_grad_(True)
        F(problem.utilities(Qg)).backward()
        G = Qg.grad[0, :, : problem.K].numpy()
        rows = decode_ranking(G)
        S = ranking_policy(problem, rows)
        gap = float((Qg.grad[0, :, : problem.K] * (S[0, :, : problem.K] - Q[0, :, : problem.K])).sum())
        if gap <= cfg.tol * max(1.0, abs(f)):
            break
        # golden-section line search for gamma in [0, 1] on F((1 - g) Q + g S)
        lo, hi = 0.0, 1.0
        a, b = hi - phi * (hi - lo), lo + phi * (hi - lo)
        fa = value((1 - a) * Q + a * S)
        fb = value((1 - b) * Q + b * S)
        for _ in range(30):
            if fa >= fb:
                hi, b, fb = b, a, fa
                a = hi - phi * (hi - lo)
                fa = value((1 - a) * Q + a * S)
            else:
                lo, a, fa = a, b, fb
                b = lo + phi * (hi - lo)
                fb = value((1 - b) * Q + b * S)
            if hi - lo < 1e-9:
                break
        gamma = (lo + hi) / 2
        fn = value((1 - gamma) * Q + gamma * S)
        if not (math.isfinite(fn) and fn >= f):
            break
        Q = (1 - gamma) * Q + gamma * S
        f = fn
    return Q, {"iterations": iters, "objective": f, "gap": gap,
                "converged": gap <= cfg.tol * max(1.0, abs(f)), "method": "frank_wolfe"}


def maximise(problem: ListProblem, F: Callable, Q0: torch.Tensor, cfg: SolverConfig):
    """Dispatch to the optimiser named in cfg.method."""
    if cfg.method == "frank_wolfe":
        return frank_wolfe(problem, F, Q0, cfg)
    if cfg.method == "mirror":
        return mirror_ascent(problem, F, Q0, cfg)
    raise ValueError(f"unknown solver method {cfg.method!r}")


# ---------------------------------------------------------------------------
# Objectives: each maps the 3-vector of utilities to a scalar to maximise
# ---------------------------------------------------------------------------

def linear_objective(coef) -> Callable:
    c = torch.tensor(np.asarray(coef, dtype=np.float64))
    return lambda U: (c * U).sum()


def nash_objective(weights, d) -> Callable:
    """sum_k w_k log(U_k - d_k): the asymmetric Nash product, -inf outside the barrier."""
    w = torch.tensor(np.asarray(weights, dtype=np.float64))
    dd = torch.tensor(np.asarray(d, dtype=np.float64))

    def F(U):
        gap = U - dd
        if not bool((gap > 0).all()):
            return torch.tensor(NEG_INF, dtype=U.dtype)
        return (w * torch.log(gap)).sum()
    return F


def ks_objective(d, ideal, tau: float) -> Callable:
    """Smooth min over the normalised gains g_k = (U_k - d_k) / (ideal_k - d_k)."""
    dd = torch.tensor(np.asarray(d, dtype=np.float64))
    span = torch.tensor(np.maximum(np.asarray(ideal, dtype=np.float64)
                                   - np.asarray(d, dtype=np.float64), 1e-12))

    def F(U):
        g = (U - dd) / span
        return -tau * torch.logsumexp(-g / tau, dim=0)
    return F


def barrier_objective(bounds: dict, mu: float, primary: int = 0) -> Callable:
    """Maximise U_primary + mu * sum_k log(U_k - bound_k) for the constrained players."""
    def F(U):
        total = U[primary]
        for k, b in bounds.items():
            gap = U[k] - b
            if not bool(gap > 0):
                return torch.tensor(NEG_INF, dtype=U.dtype)
            total = total + mu * torch.log(gap)
        return total
    return F


# ---------------------------------------------------------------------------
# Deterministic policies and the player points
# ---------------------------------------------------------------------------

def _complete_one_hot(real: np.ndarray, problem: ListProblem) -> np.ndarray:
    """Pad an N x K one-hot block with dummy columns so every row sums to exactly 1."""
    Q = np.zeros((problem.N, problem.N))
    Q[:, : problem.K] = real
    free = np.flatnonzero(real.sum(1) == 0)
    Q[free, problem.K + np.arange(len(free)) % (problem.N - problem.K)] = 1.0
    return Q


def ranking_policy(problem: ListProblem, rows) -> torch.Tensor:
    """Doubly stochastic Q (1, N, N) for a deterministic list (candidate rows in slot order)."""
    real = np.zeros((problem.N, problem.K))
    real[np.asarray(rows), np.arange(len(rows))] = 1.0
    return torch.tensor(_complete_one_hot(real, problem))[None]


def _linear_optimum(problem: ListProblem, coef) -> torch.Tensor:
    """Exact maximiser of a linear combination of the user and platform utilities."""
    W = problem.linear_weight_matrix(np.asarray(coef, dtype=np.float64))
    return ranking_policy(problem, decode_ranking(W))


def player_value(problem: ListProblem, Q) -> np.ndarray:
    with torch.no_grad():
        return problem.utilities(Q).numpy()


def ideal_point(problem: ListProblem, cfg: SolverConfig) -> np.ndarray:
    """ideal_k = max_P U_k(P), each player maximised alone (exact: every U_k is linear)."""
    ideal = np.zeros(3)
    for k in range(3):
        coef = np.zeros(3)
        coef[k] = 1.0
        ideal[k] = player_value(problem, _linear_optimum(problem, coef))[k]
    return ideal


def minimum_point(problem: ListProblem, cfg: SolverConfig) -> np.ndarray:
    """min_P U_k(P): the least each player can be given (exact, as for the ideal)."""
    worst = np.zeros(3)
    for k in range(3):
        coef = np.zeros(3)
        coef[k] = -1.0
        worst[k] = player_value(problem, _linear_optimum(problem, coef))[k]
    return worst


def disagreement_point(problem: ListProblem, mode: str, cfg: SolverConfig,
                       ideal: Optional[np.ndarray] = None, reservation=None,
                       popularity: Optional[np.ndarray] = None):
    """Return d (3,) for one of the three fallback rules.

    adversarial : d_k = U_k at the policy maximising the two other players' equally
                  weighted (raw) utilities.
    popularity  : d_k = U_k under a popularity-only ranking.
    reservation : d_k = worst_k + r_k * (ideal_k - worst_k), r_k a stakeholder fraction.
    """
    if mode == "adversarial":
        d = np.zeros(3)
        for k in range(3):
            others = np.array([0.0 if j == k else 1.0 for j in range(3)])
            d[k] = player_value(problem, _linear_optimum(problem, others))[k]
    elif mode == "popularity":
        if popularity is None:
            raise ValueError("popularity mode needs per-candidate popularity")
        pop = np.asarray(popularity, dtype=np.float64)
        W = np.repeat(pop[:, None], problem.K, axis=1)
        d = player_value(problem, ranking_policy(problem, decode_ranking(W)))
    elif mode == "reservation":
        if reservation is None or ideal is None:
            raise ValueError("reservation mode needs fractions and the ideal point")
        # r_k = 0 gives the worst achievable utility, r_k = 1 the ideal. Measuring from the
        # worst achievable point (not from zero) keeps this valid for the provider's log
        # utility, which is negative, and keeps it affine-equivariant under rescaling.
        worst = minimum_point(problem, cfg)
        r = np.asarray(reservation, dtype=np.float64)
        d = worst + r * (np.asarray(ideal, dtype=np.float64) - worst)
    else:
        raise ValueError(f"unknown disagreement mode {mode!r}")
    return d


def make_feasible(problem: ListProblem, d: np.ndarray, ideal: np.ndarray, cfg: SolverConfig):
    """Make sure the feasible set has a policy with U_k > d_k for every player.

    The maximin policy under d (the KS-style point) is the witness. If some player is
    still at or below d_k there, that d_k is lowered to the player's minimum achievable
    utility minus a small margin, and the player is reported in `lowered`.
    """
    d = np.asarray(d, dtype=np.float64).copy()
    Q_mm, _ = maximise(problem, ks_objective(d, ideal, cfg.tau),
                            uniform_policy(problem.N)[None], cfg)
    U = player_value(problem, Q_mm)
    lowered = []
    bad = np.flatnonzero(U <= d)
    if bad.size:
        worst = minimum_point(problem, cfg)
        for k in bad:
            d[k] = worst[k] - cfg.margin * max(1.0, abs(worst[k]))
            lowered.append(PLAYERS[k])
    return d, Q_mm, lowered


def solve_bargaining(problem: ListProblem, mode: str = "nash", weights=(1/3, 1/3, 1/3),
                     disagreement: str = "adversarial", reservation=None,
                     popularity=None, cfg: Optional[SolverConfig] = None) -> dict:
    """Nash (mode='nash') or Kalai-Smorodinsky (mode='ks') bargaining solution for one user.

    Returns the deterministic list (candidate rows in slot order) together with the
    policy, utilities, disagreement and ideal points, and solver diagnostics.
    """
    if problem.B != 1:
        raise ValueError("solve_bargaining takes one user (B=1)")
    cfg = cfg or SolverConfig()
    ideal = ideal_point(problem, cfg)
    d = disagreement_point(problem, disagreement, cfg, ideal=ideal,
                           reservation=reservation, popularity=popularity)
    d, Q_mm, lowered = make_feasible(problem, d, ideal, cfg)

    if mode == "nash":
        F = nash_objective(weights, d)
    elif mode == "ks":
        F = ks_objective(d, ideal, cfg.tau)
    else:
        raise ValueError(f"unknown bargaining mode {mode!r}")
    Q, info = maximise(problem, F, Q_mm, cfg)

    U = player_value(problem, Q)
    policy = Q[0].numpy()[:, : problem.K]
    chosen = decode_ranking(policy)
    rows = chosen[np.argsort(-problem.order_score[0, chosen], kind="stable")]
    return {
        "rows": rows,
        "policy": policy,
        "utilities": U,
        "disagreement": d,
        "ideal": ideal,
        "gains": (U - d) / np.maximum(ideal - d, 1e-12),
        "lowered_disagreement": lowered,
        "solver": info,
    }
