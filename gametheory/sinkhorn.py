"""Doubly stochastic projection and deterministic decoding of a ranking policy.

A ranking policy for N candidates and K slots is P (N x K): P[i, j] is the
probability that candidate i is shown in slot j. Columns sum to 1 and rows sum
to at most 1. Padding P with N - K dummy columns that absorb the row slack gives
an N x N doubly stochastic matrix Q, so Sinkhorn scaling can project onto the
feasible set. The first K columns of Q are the real slots.
"""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def sinkhorn(Q: torch.Tensor, n_iter: int = 200, tol: float = 1e-6, check_every: int = 10,
             floor: float = 1e-12):
    """Project a positive (N, N) matrix onto the doubly stochastic set.

    Plain-domain row/column normalisation. Entries are floored at `floor` first, so that
    the sweeps do not crawl towards exact zeros (the policies approach the boundary as
    the solver converges). Returns (Q, err), where err is the largest row or column
    deviation from 1 at exit. The caller rejects a projection with err above its feasibility
    tolerance (SolverConfig.feas_tol).
    """
    with torch.no_grad():
        Q = Q.clamp_min(floor)
        Q = Q / Q.sum(-1, keepdim=True)
        err = float("inf")
        for it in range(1, n_iter + 1):
            Q = Q / Q.sum(-2, keepdim=True)
            Q = Q / Q.sum(-1, keepdim=True)
            if it % check_every == 0:
                err = float(max((Q.sum(-1) - 1).abs().max(), (Q.sum(-2) - 1).abs().max()))
                if err < tol:
                    break
        return Q, err


def uniform_policy(n_candidates: int) -> torch.Tensor:
    """The uniform doubly stochastic start: every item equally likely in every slot."""
    return torch.full((n_candidates, n_candidates), 1.0 / n_candidates, dtype=torch.float64)


def decode_ranking(P_real: np.ndarray) -> np.ndarray:
    """Deterministic top-K list from an N x K policy, in slot order.

    Chooses the assignment of distinct candidates to slots that maximises the
    total probability mass (Hungarian algorithm). For a 0/1 policy this returns
    exactly the encoded list. Replaces Birkhoff-von Neumann sampling, which is
    not needed for a single deterministic list.
    """
    rows, cols = linear_sum_assignment(-np.asarray(P_real, dtype=np.float64))
    return rows[np.argsort(cols)]
