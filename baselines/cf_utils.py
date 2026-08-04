"""
Shared collaborative-filtering utilities used across baselines.

Implements:
  - Mean-centred (Pearson-style) user-user similarity
  - Predicted rating via the standard kNN weighted-deviation formula,
    aggregated ONLY over neighbours who actually rated the target item
  - Item-item cosine CF with a truncated top-k neighbourhood
  - BPR-style implicit matrix factorisation (for MaORA-IMF, MOREM)
  - Long-tail item detection

Notes on fidelity
-----------------
``UserCF.predict_all`` restricts the neighbour sum to users who rated the target
item (``v in N_k(u) cap U_i``). Summing over *all* top-k neighbours and treating
an unrated cell as a literal 0 rating makes every non-rater contribute
``-R_bar_v``, which systematically depresses predictions for sparsely-rated
items and injects a strong popularity bias into every downstream baseline.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Rating matrix helpers
# ---------------------------------------------------------------------------

def build_rating_matrix(
    ratings_df: pd.DataFrame,
) -> Tuple[np.ndarray, Dict[int, int], Dict[int, int]]:
    """
    Build a dense user×item rating matrix from a ratings DataFrame.

    Returns
    -------
    matrix    : np.ndarray shape (n_users, n_items), unrated = 0
    user_idx  : {user_id -> row index}
    item_idx  : {item_id -> col index}
    """
    users = sorted(ratings_df["user_id"].unique())
    items = sorted(ratings_df["item_id"].unique())
    user_idx = {u: i for i, u in enumerate(users)}
    item_idx = {it: j for j, it in enumerate(items)}

    # Vectorised fill — iterrows() over ~1M rows costs minutes per model.
    rows = ratings_df["user_id"].map(user_idx).to_numpy(dtype=np.int64)
    cols = ratings_df["item_id"].map(item_idx).to_numpy(dtype=np.int64)
    vals = ratings_df["rating"].to_numpy(dtype=np.float32)

    matrix = np.zeros((len(users), len(items)), dtype=np.float32)
    matrix[rows, cols] = vals

    return matrix, user_idx, item_idx


def build_long_tail_set(
    ratings_df: pd.DataFrame,
    long_tail_frac: float = 0.8,
) -> Set[int]:
    """
    Items in the bottom ``long_tail_frac`` by popularity count.

    With the default 0.8 this is the complement of the top-20% most popular
    items, matching the ``head_fraction=0.2`` convention used by
    ``evaluation.stakeholder_metrics.long_tail_coverage``.
    """
    pop = ratings_df.groupby("item_id")["rating"].count().sort_values()
    cutoff = int(len(pop) * long_tail_frac)
    return set(pop.index[:cutoff].tolist())


def _positive_sets(
    ratings_df: pd.DataFrame,
    user_idx: Dict[int, int],
    item_idx: Dict[int, int],
) -> Dict[int, np.ndarray]:
    """{user row -> array of item columns the user interacted with}."""
    rows = ratings_df["user_id"].map(user_idx).to_numpy(dtype=np.int64)
    cols = ratings_df["item_id"].map(item_idx).to_numpy(dtype=np.int64)
    order = np.argsort(rows, kind="stable")
    rows, cols = rows[order], cols[order]
    uniq, starts = np.unique(rows, return_index=True)
    ends = np.append(starts[1:], len(rows))
    return {int(u): cols[s:e] for u, s, e in zip(uniq, starts, ends)}


# ---------------------------------------------------------------------------
# User-based CF
# ---------------------------------------------------------------------------

class UserCF:
    """
    Mean-centred user-user collaborative filtering.

    Similarity : cosine over mean-centred rating vectors (Pearson-style).
    Prediction : R_hat_ui = R_bar_u
                 + sum_{v in N_k(u) cap U_i} sim(u,v) (R_vi - R_bar_v)
                   / sum_{v in N_k(u) cap U_i} |sim(u,v)|

    When no top-k neighbour has rated item i the prediction falls back to the
    user's mean rating (i.e. "no evidence" rather than "strongly negative").
    """

    def __init__(self, k_neighbors: int = 30, shrinkage: float = 25.0):
        self.k = k_neighbors
        self.shrinkage = shrinkage
        self.R: Optional[np.ndarray] = None
        self.user_idx: Dict[int, int] = {}
        self.item_idx: Dict[int, int] = {}
        self.idx_user: Dict[int, int] = {}
        self.idx_item: Dict[int, int] = {}
        self.sim_matrix: Optional[np.ndarray] = None
        self.user_means: Optional[np.ndarray] = None
        self._predicted: Optional[np.ndarray] = None

    def fit(self, ratings_df: pd.DataFrame) -> "UserCF":
        R, self.user_idx, self.item_idx = build_rating_matrix(ratings_df)
        self.R = R
        self.idx_user = {v: k for k, v in self.user_idx.items()}
        self.idx_item = {v: k for k, v in self.item_idx.items()}
        self._predicted = None

        # User means (over rated items only)
        rated_mask = R > 0
        n_rated = rated_mask.sum(axis=1, keepdims=True)
        self.user_means = np.where(
            n_rated > 0,
            R.sum(axis=1, keepdims=True) / np.maximum(n_rated, 1),
            0.0,
        ).squeeze(1).astype(np.float32)

        # Mean-centre ratings, then cosine similarity
        R_centered = np.where(rated_mask, R - self.user_means[:, None], 0.0)
        self.sim_matrix = cosine_similarity(R_centered).astype(np.float32)
        np.fill_diagonal(self.sim_matrix, 0.0)
        return self

    def predict_all(self) -> np.ndarray:
        """Pre-compute the full predicted rating matrix (n_users × n_items)."""
        if self._predicted is not None:
            return self._predicted

        n_users, n_items = self.R.shape
        rated_mask = (self.R > 0)
        rated_f = rated_mask.astype(np.float32)
        centered = np.where(rated_mask, self.R - self.user_means[:, None], 0.0).astype(np.float32)

        # Default prediction is the user's own mean (used where no neighbour rated).
        pred = np.repeat(self.user_means[:, None], n_items, axis=1)

        k = min(self.k, max(n_users - 1, 1))
        for u in range(n_users):
            sims = self.sim_matrix[u]
            top_k_idx = np.argpartition(-sims, k - 1)[:k] if k < n_users else np.arange(n_users)
            s = sims[top_k_idx]

            # Numerator: signed similarity × rating deviation (0 for non-raters).
            numer = s @ centered[top_k_idx]
            # Denominator: only neighbours who actually rated the item count.
            denom = np.abs(s) @ rated_f[top_k_idx]
            # How many of the k neighbours actually rated each item.
            support = rated_f[top_k_idx].sum(axis=0)

            has = denom > 1e-9
            # Significance weighting (Herlocker et al., SIGIR 1999): shrink the
            # deviation toward 0 in proportion to how much evidence backs it.
            # The median item is rated by ~1 neighbour, and an unshrunk single
            # +1.3 deviation would otherwise rocket an obscure item to the top
            # of the ranking.
            conf = support / np.maximum(support + self.shrinkage, 1e-9)
            pred[u, has] = self.user_means[u] + conf[has] * numer[has] / denom[has]

        self._predicted = np.clip(pred, 0.0, 5.0)
        return self._predicted

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude: Optional[Set[int]] = None,
    ) -> Tuple[List[int], List[float]]:
        if user_id not in self.user_idx:
            return [], []
        u_idx = self.user_idx[user_id]
        pred = self.predict_all()[u_idx]

        exclude_set = exclude or set()
        candidates = [
            (self.idx_item[j], float(pred[j]))
            for j in range(len(pred))
            if self.idx_item[j] not in exclude_set
        ]
        candidates.sort(key=lambda x: -x[1])
        top_n = candidates[:n]
        if not top_n:
            return [], []
        items, scores = zip(*top_n)
        return list(items), list(scores)


# ---------------------------------------------------------------------------
# Item-based CF
# ---------------------------------------------------------------------------

class ItemCF:
    """
    Cosine item-item CF with a truncated top-k item neighbourhood.

    Each item keeps only its k most similar items; the prediction is then the
    similarity-weighted mean of the user's ratings over that neighbourhood:

        R_hat_ui = sum_{j in N_k(i) cap I_u} sim(i,j) R_uj
                   / sum_{j in N_k(i) cap I_u} |sim(i,j)|
    """

    def __init__(self, k_neighbors: int = 30, shrinkage: float = 25.0):
        self.k = k_neighbors
        self.shrinkage = shrinkage
        self.R: Optional[np.ndarray] = None
        self.user_idx: Dict[int, int] = {}
        self.item_idx: Dict[int, int] = {}
        self.idx_user: Dict[int, int] = {}
        self.idx_item: Dict[int, int] = {}
        self.item_sim: Optional[np.ndarray] = None
        self.user_means: Optional[np.ndarray] = None
        self._predicted: Optional[np.ndarray] = None

    def fit(self, ratings_df: pd.DataFrame) -> "ItemCF":
        R, self.user_idx, self.item_idx = build_rating_matrix(ratings_df)
        self.R = R
        self.idx_user = {v: k for k, v in self.user_idx.items()}
        self.idx_item = {v: k for k, v in self.item_idx.items()}
        self.item_sim = cosine_similarity(R.T).astype(np.float32)
        np.fill_diagonal(self.item_sim, 0.0)

        rated_mask = R > 0
        n_rated = rated_mask.sum(axis=1, keepdims=True)
        self.user_means = np.where(
            n_rated > 0,
            R.sum(axis=1, keepdims=True) / np.maximum(n_rated, 1),
            0.0,
        ).squeeze(1).astype(np.float32)

        self._predicted = None
        return self

    def predict_all(self) -> np.ndarray:
        if self._predicted is not None:
            return self._predicted

        n_items = self.item_sim.shape[0]
        S = self.item_sim.copy()

        # Truncate to the top-k neighbourhood of each item (row-wise).
        if self.k < n_items - 1:
            drop = np.argpartition(-S, self.k, axis=1)[:, self.k:]
            np.put_along_axis(S, drop, 0.0, axis=1)

        rated_f = (self.R > 0).astype(np.float32)
        numer = self.R @ S.T            # sum_j R_uj * sim(i,j)
        denom = rated_f @ np.abs(S).T   # sum_{j rated by u} |sim(i,j)|
        # How many of item i's k neighbours the user has actually rated.
        support = rated_f @ (S != 0).astype(np.float32).T

        weighted = np.divide(
            numer, denom, out=np.zeros_like(numer), where=denom > 1e-9
        )
        # Same significance weighting as UserCF: with a median support of ~1
        # neighbour, an unshrunk weighted average simply copies that single
        # rating and pushes obscure items to the top of the ranking.
        conf = support / np.maximum(support + self.shrinkage, 1e-9)
        base = self.user_means[:, None]
        pred = np.where(denom > 1e-9, base + conf * (weighted - base), base)

        self._predicted = np.clip(pred, 0.0, 5.0)
        return self._predicted

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude: Optional[Set[int]] = None,
    ) -> Tuple[List[int], List[float]]:
        if user_id not in self.user_idx:
            return [], []
        u_idx = self.user_idx[user_id]
        pred = self.predict_all()[u_idx]
        exclude_set = exclude or set()
        candidates = [
            (self.idx_item[j], float(pred[j]))
            for j in range(len(pred))
            if self.idx_item[j] not in exclude_set
        ]
        candidates.sort(key=lambda x: -x[1])
        top_n = candidates[:n]
        if not top_n:
            return [], []
        items, scores = zip(*top_n)
        return list(items), list(scores)


# ---------------------------------------------------------------------------
# BPR-style implicit matrix factorisation  (for MaORA-IMF, MOREM)
# ---------------------------------------------------------------------------

class BPRMatrixFactorization:
    """
    Bayesian Personalised Ranking matrix factorisation for implicit feedback
    (Rendle et al., UAI 2009).

    Maximises  ln sigma(x_ui - x_uj)  over (u, i, j) triples with i observed
    and j sampled from the unobserved items. All three factor updates use the
    parameter values from the *start* of the step, as in the reference
    LEARN-BPR procedure.
    """

    def __init__(
        self,
        n_factors: int = 64,
        lr: float = 0.05,
        reg: float = 0.001,
        n_epochs: int = 20,
        seed: int = 42,
    ):
        # lr=0.05 rather than 0.01: at the lower rate the factors are still an
        # order of magnitude short of converged after 20 epochs (mean |Q| 0.085
        # vs 0.213), which costs ~4 points of Precision@10 on ML-100K.
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.P: Optional[np.ndarray] = None  # user factors (n_users, k)
        self.Q: Optional[np.ndarray] = None  # item factors (n_items, k)
        self.user_idx: Dict[int, int] = {}
        self.item_idx: Dict[int, int] = {}
        self.idx_item: Dict[int, int] = {}
        self._scores: Optional[np.ndarray] = None

    def fit(self, ratings_df: pd.DataFrame, n_epochs: Optional[int] = None) -> "BPRMatrixFactorization":
        n_epochs = n_epochs or self.n_epochs
        users = sorted(ratings_df["user_id"].unique())
        items = sorted(ratings_df["item_id"].unique())
        self.user_idx = {u: i for i, u in enumerate(users)}
        self.item_idx = {it: j for j, it in enumerate(items)}
        self.idx_item = {v: k for k, v in self.item_idx.items()}
        self._scores = None

        n_users, n_items = len(users), len(items)
        self.P = self.rng.normal(0, 0.01, (n_users, self.n_factors)).astype(np.float32)
        self.Q = self.rng.normal(0, 0.01, (n_items, self.n_factors)).astype(np.float32)

        # Positive item sets per user (arrays for iteration, sets for membership).
        pos_arrays = _positive_sets(ratings_df, self.user_idx, self.item_idx)
        pos_lookup = {u: set(arr.tolist()) for u, arr in pos_arrays.items()}

        lr, reg = self.lr, self.reg
        for _ in range(n_epochs):
            for u_id, pos in pos_arrays.items():
                seen = pos_lookup[u_id]
                for i in pos:
                    # Sample an unobserved negative item.
                    j = int(self.rng.integers(0, n_items))
                    while j in seen:
                        j = int(self.rng.integers(0, n_items))

                    p_u = self.P[u_id].copy()
                    q_i = self.Q[i].copy()
                    q_j = self.Q[j].copy()

                    x_uij = float(p_u @ (q_i - q_j))
                    # d/dx ln sigma(x) = sigma(-x) = 1 - sigma(x)
                    g = 1.0 / (1.0 + math.exp(min(max(x_uij, -30.0), 30.0)))

                    self.P[u_id] += lr * (g * (q_i - q_j) - reg * p_u)
                    self.Q[i] += lr * (g * p_u - reg * q_i)
                    self.Q[j] += lr * (-g * p_u - reg * q_j)
        return self

    def score_all(self) -> np.ndarray:
        """Return (n_users, n_items) score matrix."""
        if self._scores is None:
            self._scores = (self.P @ self.Q.T).astype(np.float32)
        return self._scores

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude: Optional[Set[int]] = None,
    ) -> Tuple[List[int], List[float]]:
        if user_id not in self.user_idx:
            return [], []
        u_idx = self.user_idx[user_id]
        scores = self.score_all()[u_idx]
        exclude_set = exclude or set()
        candidates = [
            (self.idx_item[j], float(scores[j]))
            for j in range(len(scores))
            if self.idx_item[j] not in exclude_set
        ]
        candidates.sort(key=lambda x: -x[1])
        top_n = candidates[:n]
        if not top_n:
            return [], []
        items, sc = zip(*top_n)
        return list(items), list(sc)
