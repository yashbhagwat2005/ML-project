"""
CrossGCL — Cross-Pairwise Ranking + Layer-wise Graph Contrastive Learning.
Reference: Ye & Xu (2024)

Components
----------
1. **LightGCN backbone.** Only the layer-0 embeddings are free parameters. The
   propagated representation is the layer-mean

       E_bar = 1/(L+1) * sum_{l=0..L} A^l E_0,
       A = [[0, A_hat], [A_hat^T, 0]],  A_hat = D_u^-1/2 R D_i^-1/2

   Because A is symmetric, so is the whole operator, which means the gradient
   w.r.t. E_0 is obtained by running the *same* propagation on dL/dE_bar. The
   model is therefore trained end-to-end through the graph rather than having a
   smoothing pass bolted on after plain matrix-factorisation training.

2. **Cross-pairwise ranking (CPR).** Two observed interactions (u1,i1), (u2,i2)
   are rewired into the unobserved pairs (u1,i2), (u2,i1), and the loss pushes
   the mean observed score above the mean rewired score:

       L_CPR = -ln sigma( (s_u1i1 + s_u2i2)/2 - (s_u1i2 + s_u2i1)/2 )

   Sampling negatives from both head and tail groups is a sampling heuristic,
   not the cross-pairwise loss itself.

3. **Layer-wise contrastive learning.** InfoNCE between two views of the same
   node — its layer-0 embedding and its layer-pooled embedding — with in-batch
   negatives and temperature tau.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .base_recommender import BaseRecommender
from .cf_utils import build_long_tail_set
from .nn_utils import Adam


def _row_normalise(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-9)
    return X / norms, norms


def _unnormalise_grad(g_z: np.ndarray, z: np.ndarray, norms: np.ndarray) -> np.ndarray:
    """Backprop through z = x / ||x||."""
    return (g_z - (g_z * z).sum(axis=1, keepdims=True) * z) / norms


class CrossGCL(BaseRecommender):
    """
    Parameters
    ----------
    n_factors       : embedding dimensionality
    n_layers        : LightGCN propagation layers
    n_epochs        : training epochs
    batch_size      : CPR triples sampled per optimisation step
    lr              : learning rate
    reg             : L2 regularisation on the layer-0 embeddings
    tau             : contrastive temperature
    cl_weight       : contrastive loss weight
    tail_ratio      : share of rewiring partners drawn from the long tail
    seed            : random seed
    """

    name = "CrossGCL"

    def __init__(
        self,
        n_factors: int = 64,
        n_layers: int = 3,
        n_epochs: int = 30,
        batch_size: int = 2048,
        lr: float = 5e-2,
        reg: float = 1e-4,
        tau: float = 0.2,
        cl_weight: float = 0.1,
        tail_ratio: float = 0.5,
        n_recommend: int = 30,
        seed: int = 42,
    ):
        self.n_factors = n_factors
        self.n_layers = n_layers
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.reg = reg
        self.tau = tau
        self.cl_weight = cl_weight
        self.tail_ratio = tail_ratio
        self.n_recommend = n_recommend
        self.seed = seed
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        self.A_hat: Optional[sp.csr_matrix] = None
        self.E0_u: Optional[np.ndarray] = None
        self.E0_i: Optional[np.ndarray] = None
        self.user_idx: Dict[int, int] = {}
        self.item_idx: Dict[int, int] = {}
        self.idx_item: Dict[int, int] = {}
        self.long_tail: Set[int] = set()
        self.scores_matrix: Optional[np.ndarray] = None
        self.all_items_list: List[int] = []

    # ------------------------------------------------------------------
    def _propagate(self, Eu: np.ndarray, Ei: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Layer-mean propagation. The operator is symmetric, so this doubles as
        the backward pass: calling it on dL/dE_bar yields dL/dE_0.
        """
        acc_u, acc_i = Eu.copy(), Ei.copy()
        cur_u, cur_i = Eu, Ei
        for _ in range(self.n_layers):
            nxt_u = self.A_hat @ cur_i
            nxt_i = self.A_hat.T @ cur_u
            cur_u, cur_i = nxt_u, nxt_i
            acc_u += cur_u
            acc_i += cur_i
        denom = self.n_layers + 1
        return acc_u / denom, acc_i / denom

    # ------------------------------------------------------------------
    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        users = sorted(ratings_df["user_id"].unique())
        items = sorted(ratings_df["item_id"].unique())
        self.user_idx = {u: i for i, u in enumerate(users)}
        self.item_idx = {it: j for j, it in enumerate(items)}
        self.idx_item = {v: k for k, v in self.item_idx.items()}
        self.all_items_list = list(items)
        self.long_tail = build_long_tail_set(ratings_df)

        n_users, n_items = len(users), len(items)
        rows = ratings_df["user_id"].map(self.user_idx).to_numpy(np.int64)
        cols = ratings_df["item_id"].map(self.item_idx).to_numpy(np.int64)

        R = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(n_users, n_items),
        )
        R.data[:] = 1.0

        deg_u = np.asarray(R.sum(axis=1)).ravel()
        deg_i = np.asarray(R.sum(axis=0)).ravel()
        d_u = sp.diags(1.0 / np.sqrt(np.maximum(deg_u, 1e-9)))
        d_i = sp.diags(1.0 / np.sqrt(np.maximum(deg_i, 1e-9)))
        self.A_hat = (d_u @ R @ d_i).tocsr().astype(np.float32)

        # CPR partners must themselves be *observed* interactions. Split the
        # observed list by whether its item is head or tail so the partner can
        # be drawn with a tail bias without breaking that requirement.
        tail_cols = np.array(
            [self.item_idx[i] for i in self.long_tail if i in self.item_idx], dtype=np.int64
        )
        is_tail_item = np.zeros(n_items, dtype=bool)
        is_tail_item[tail_cols] = True

        tail_obs = np.flatnonzero(is_tail_item[cols])
        head_obs = np.flatnonzero(~is_tail_item[cols])
        if tail_obs.size == 0:
            tail_obs = np.arange(len(cols))
        if head_obs.size == 0:
            head_obs = np.arange(len(cols))

        # Sorted key array for O(log n) "is this pair observed?" tests.
        obs_keys = np.sort(rows.astype(np.int64) * n_items + cols.astype(np.int64))

        def _observed(u_arr: np.ndarray, i_arr: np.ndarray) -> np.ndarray:
            k = u_arr.astype(np.int64) * n_items + i_arr.astype(np.int64)
            pos = np.clip(np.searchsorted(obs_keys, k), 0, len(obs_keys) - 1)
            return obs_keys[pos] == k

        rng = self.np_rng
        self.E0_u = (rng.standard_normal((n_users, self.n_factors)) * 0.1).astype(np.float32)
        self.E0_i = (rng.standard_normal((n_items, self.n_factors)) * 0.1).astype(np.float32)

        observed = np.column_stack([rows, cols])
        n_obs = len(observed)
        steps_per_epoch = max(1, n_obs // self.batch_size)
        bsz = min(self.batch_size, n_obs)

        opt_u = Adam(self.E0_u.shape, lr=self.lr)
        opt_i = Adam(self.E0_i.shape, lr=self.lr)

        for _ in range(self.n_epochs):
            for _ in range(steps_per_epoch):
                # ---- forward ----
                Ebar_u, Ebar_i = self._propagate(self.E0_u, self.E0_i)

                g_bar_u = np.zeros_like(Ebar_u)
                g_bar_i = np.zeros_like(Ebar_i)

                # ---- 1. cross-pairwise ranking ----
                a = rng.integers(0, n_obs, bsz)
                u1, i1 = observed[a, 0], observed[a, 1]

                # The partner is a *second observed interaction*, drawn with a
                # tail bias. Rewiring two observed pairs is what makes this the
                # cross-pairwise loss rather than ordinary BPR.
                from_tail = rng.random(bsz) < self.tail_ratio
                b = np.where(
                    from_tail,
                    tail_obs[rng.integers(0, len(tail_obs), bsz)],
                    head_obs[rng.integers(0, len(head_obs), bsz)],
                )
                u2, i2 = observed[b, 0], observed[b, 1]

                # Keep only samples whose rewired pairs are genuinely unobserved
                # and whose two interactions are distinct.
                valid = (
                    (u1 != u2)
                    & (i1 != i2)
                    & ~_observed(u1, i2)
                    & ~_observed(u2, i1)
                )

                pu1, pu2 = Ebar_u[u1], Ebar_u[u2]
                qi1, qi2 = Ebar_i[i1], Ebar_i[i2]

                s11 = (pu1 * qi1).sum(1)
                s22 = (pu2 * qi2).sum(1)
                s12 = (pu1 * qi2).sum(1)
                s21 = (pu2 * qi1).sum(1)
                x = 0.5 * (s11 + s22) - 0.5 * (s12 + s21)

                # d/dx [-ln sigma(x)] = -sigma(-x)
                n_valid = max(int(valid.sum()), 1)
                coef = (-1.0 / (1.0 + np.exp(np.clip(x, -30, 30))) / n_valid)
                coef = (coef * valid).astype(np.float32)
                c = coef[:, None]

                np.add.at(g_bar_u, u1, c * 0.5 * (qi1 - qi2))
                np.add.at(g_bar_u, u2, c * 0.5 * (qi2 - qi1))
                np.add.at(g_bar_i, i1, c * 0.5 * (pu1 - pu2))
                np.add.at(g_bar_i, i2, c * 0.5 * (pu2 - pu1))

                # ---- 2. layer-wise InfoNCE (view A = layer 0, view B = pooled) ----
                g0_u_direct = np.zeros_like(self.E0_u)
                if self.cl_weight > 0:
                    cl_users = np.unique(u1)[: min(512, len(np.unique(u1)))]
                    if len(cl_users) > 1:
                        za, na = _row_normalise(self.E0_u[cl_users])
                        zb, nb = _row_normalise(Ebar_u[cl_users])

                        logits = (za @ zb.T) / self.tau
                        logits -= logits.max(axis=1, keepdims=True)
                        expl = np.exp(logits)
                        probs = expl / expl.sum(axis=1, keepdims=True)

                        m = len(cl_users)
                        d_logits = probs.copy()
                        d_logits[np.arange(m), np.arange(m)] -= 1.0
                        d_logits *= self.cl_weight / m

                        g_za = (d_logits @ zb) / self.tau
                        g_zb = (d_logits.T @ za) / self.tau

                        np.add.at(
                            g0_u_direct, cl_users,
                            _unnormalise_grad(g_za, za, na).astype(np.float32),
                        )
                        np.add.at(
                            g_bar_u, cl_users,
                            _unnormalise_grad(g_zb, zb, nb).astype(np.float32),
                        )

                # ---- backward through propagation + update ----
                g0_u, g0_i = self._propagate(g_bar_u, g_bar_i)
                g0_u += g0_u_direct

                opt_u.step(self.E0_u, (g0_u + self.reg * self.E0_u).astype(np.float32))
                opt_i.step(self.E0_i, (g0_i + self.reg * self.E0_i).astype(np.float32))

        Ebar_u, Ebar_i = self._propagate(self.E0_u, self.E0_i)
        self.scores_matrix = (Ebar_u @ Ebar_i.T).astype(np.float32)

    # ------------------------------------------------------------------
    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude: Optional[Set[int]] = None,
    ) -> Tuple[List[int], List[float]]:
        exclude = exclude or set()
        if user_id not in self.user_idx or self.scores_matrix is None:
            return [], []
        u_idx = self.user_idx[user_id]
        scores = self.scores_matrix[u_idx]
        candidates = [
            (self.idx_item[j], float(scores[j]))
            for j in range(len(scores))
            if self.idx_item[j] not in exclude
        ]
        candidates.sort(key=lambda x: -x[1])
        top_n = candidates[:n]
        if not top_n:
            return [], []
        items, sc = zip(*top_n)
        return list(items), list(sc)
