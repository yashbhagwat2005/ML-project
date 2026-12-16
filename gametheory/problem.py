"""The three-player list bargaining problem for one batch of users.

Players, mirroring the OMNI-BAR stakeholders (CAPE fairness is left out):
  consumer : mean DOPM score of the list        (values[..., 0])
  producer : mean serendipity score of the list (values[..., 1])
  system   : mean accuracy (NCF score) of list  (values[..., 2])

A policy P (N candidates x K slots) puts mass P[i, j] on candidate i in slot j, with
every slot filled once (column sums 1) and no candidate over-used (row sums <= 1).
Each player's utility is the mean value of the list:
    U_k(P) = sum_b sum_i values[b, i, k] * m[b, i],   m[b, i] = (sum_j P[b, i, j]) / K.
The list mean does not depend on position, so every U_k is linear in P, and the best
list for any linear combination is an exact assignment problem. The slot order only
sets the final ranking, which uses order_score (see solvers.py).
"""
from dataclasses import dataclass, field

import numpy as np
import torch

PLAYERS = ("consumer", "producer", "system")


@dataclass
class ListProblem:
    values: np.ndarray               # (B, N, 3): per-candidate DOPM, serendipity, accuracy
    K: int
    order_score: np.ndarray = None   # (B, N) used only to order the final list
    B: int = field(init=False)
    N: int = field(init=False)

    def __post_init__(self):
        V = np.asarray(self.values, dtype=np.float64)
        if V.ndim == 2:
            V = V[None]
        if V.ndim != 3 or V.shape[2] != 3:
            raise ValueError(f"values must have shape (B, N, 3), got {V.shape}")
        self.values = V
        self.B, self.N = V.shape[0], V.shape[1]
        if self.K > self.N:
            raise ValueError(f"K={self.K} exceeds the number of candidates N={self.N}")
        if self.order_score is None:
            self.order_score = V[..., 2]
        self.order_score = np.atleast_2d(np.asarray(self.order_score, dtype=np.float64))
        self._V = torch.tensor(V)

    def utilities(self, Q: torch.Tensor) -> torch.Tensor:
        """The three player utilities (consumer, producer, system) for policy Q.

        Q is (B, N, N), doubly stochastic; only its first K columns are used.
        Differentiable in Q.
        """
        m = Q[..., :, : self.K].sum(-1) / self.K          # (B, N) mass per candidate
        return (self._V * m[..., None]).sum(dim=(0, 1))   # (3,)

    def linear_weight_matrix(self, coef) -> np.ndarray:
        """Weights W (N x K) with sum_ij P_ij W_ij = coef . utilities(P) for every policy.

        The same weight in every slot, since the list mean is position-independent.
        """
        c = np.asarray(coef, dtype=np.float64)
        per_item = (self.values * c).sum(axis=(0, 2)) / self.K   # summed over the batch
        return np.repeat(per_item[:, None], self.K, axis=1)
