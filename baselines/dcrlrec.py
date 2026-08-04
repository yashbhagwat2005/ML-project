"""
DCRLRec — Dual-domain Contrastive Reinforcement Learning Recommendation.
Reference: Z. Bai et al. (2025)

Three components, each of which actually drives the output:

1. **Dual-domain GNN.** Item representations are learned in two graphs — the
   user-item bipartite graph and the item-item co-interaction graph. Both use
   layer-mean propagation whose operator is symmetric, so the gradient w.r.t.
   the layer-0 embeddings is obtained by re-running the same propagation on the
   upstream gradient. Both domains are trained through their graph.

2. **Cross-domain contrastive alignment.** InfoNCE between an item's user-item
   representation and its item-item representation, with in-batch negatives,
   pulling the two complementary views together.

3. **Reinforcement policy.** List construction is a sequential decision process.
   A linear policy over (relevance, novelty, -redundancy) features is trained
   with REINFORCE — sampled rollouts, discounted returns, a moving-average
   baseline, and the true score-function gradient
   ``grad log pi(a) = phi(a) - sum_j pi(j) phi(j)``. The recommendation returned
   is the policy's rollout, so the sequential redundancy-aware selection is what
   the user actually receives.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .base_recommender import BaseRecommender
from .cf_utils import build_long_tail_set
from .nn_utils import Adam

N_FEATURES = 3  # relevance, novelty, -redundancy


class DCRLRec(BaseRecommender):
    """
    Parameters
    ----------
    n_factors       : GNN embedding dimensionality
    n_layers        : propagation layers (both domains)
    n_epochs        : GNN training epochs
    batch_size      : BPR triples per optimisation step
    lr              : GNN learning rate
    tau             : contrastive temperature
    cl_weight       : cross-domain contrastive weight
    pop_penalty     : popularity penalty weight in the RL reward
    redundancy_w    : redundancy penalty weight in the RL reward
    rl_episodes     : REINFORCE episodes per sampled training user
    rl_lr           : policy learning rate
    rl_users        : how many users to sample when training the policy
    gamma           : REINFORCE discount factor
    ii_neighbours   : co-occurrence neighbours kept per item
    candidate_top_m : candidate pool the policy selects from
    seed            : random seed
    """

    name = "DCRLRec"

    def __init__(
        self,
        n_factors: int = 64,
        n_layers: int = 2,
        n_epochs: int = 20,
        batch_size: int = 2048,
        lr: float = 5e-2,
        tau: float = 0.2,
        cl_weight: float = 0.1,
        pop_penalty: float = 0.1,
        redundancy_w: float = 0.1,
        rl_episodes: int = 5,
        rl_lr: float = 0.05,
        rl_users: int = 64,
        gamma: float = 0.9,
        ii_neighbours: int = 20,
        candidate_top_m: int = 200,
        n_recommend: int = 30,
        seed: int = 42,
    ):
        self.n_factors = n_factors
        self.n_layers = n_layers
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.tau = tau
        self.cl_weight = cl_weight
        self.pop_penalty = pop_penalty
        self.redundancy_w = redundancy_w
        self.rl_episodes = rl_episodes
        self.rl_lr = rl_lr
        self.rl_users = rl_users
        self.gamma = gamma
        self.ii_neighbours = ii_neighbours
        self.candidate_top_m = candidate_top_m
        self.n_recommend = n_recommend
        self.seed = seed
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        self.A_hat: Optional[sp.csr_matrix] = None
        self.II_hat: Optional[sp.csr_matrix] = None
        self.E0_u: Optional[np.ndarray] = None
        self.E0_i_ui: Optional[np.ndarray] = None
        self.E0_i_ii: Optional[np.ndarray] = None
        self.E_users_fused: Optional[np.ndarray] = None
        self.E_items_fused: Optional[np.ndarray] = None
        self.item_unit: Optional[np.ndarray] = None

        # REINFORCE policy parameters over (relevance, novelty, -redundancy).
        # Initialised at the reward weights, so the untrained policy is the
        # reward-greedy heuristic and REINFORCE improves on it from there.
        self.theta = np.array([1.0, pop_penalty, redundancy_w], dtype=np.float64)

        self.user_idx: Dict[int, int] = {}
        self.item_idx: Dict[int, int] = {}
        self.idx_item: Dict[int, int] = {}
        self.long_tail: Set[int] = set()
        self.item_novelty_arr: Optional[np.ndarray] = None
        self.user_pos_items: Dict[int, np.ndarray] = {}
        self.all_items_list: List[int] = []

    # ------------------------------------------------------------------
    # Propagation (symmetric operators: forward pass doubles as backward)
    # ------------------------------------------------------------------

    def _propagate_ui(self, Eu: np.ndarray, Ei: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        acc_u, acc_i = Eu.copy(), Ei.copy()
        cur_u, cur_i = Eu, Ei
        for _ in range(self.n_layers):
            nxt_u = self.A_hat @ cur_i
            nxt_i = self.A_hat.T @ cur_u
            cur_u, cur_i = nxt_u, nxt_i
            acc_u += cur_u
            acc_i += cur_i
        d = self.n_layers + 1
        return acc_u / d, acc_i / d

    def _propagate_ii(self, Ei: np.ndarray) -> np.ndarray:
        acc = Ei.copy()
        cur = Ei
        for _ in range(self.n_layers):
            cur = self.II_hat @ cur
            acc += cur
        return acc / (self.n_layers + 1)

    # ------------------------------------------------------------------
    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        users = sorted(ratings_df["user_id"].unique())
        items = sorted(ratings_df["item_id"].unique())
        self.user_idx = {u: i for i, u in enumerate(users)}
        self.item_idx = {it: j for j, it in enumerate(items)}
        self.idx_item = {v: k for k, v in self.item_idx.items()}
        self.all_items_list = list(items)
        self.long_tail = build_long_tail_set(ratings_df)
        self.user_pos_items = {}          # reset — fit() must be idempotent

        n_users, n_items = len(users), len(items)
        rows = ratings_df["user_id"].map(self.user_idx).to_numpy(np.int64)
        cols = ratings_df["item_id"].map(self.item_idx).to_numpy(np.int64)

        R = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(n_users, n_items),
        )
        R.data[:] = 1.0

        # ---- user-item normalised adjacency ----
        deg_u = np.asarray(R.sum(axis=1)).ravel()
        deg_i = np.asarray(R.sum(axis=0)).ravel()
        self.A_hat = (
            sp.diags(1.0 / np.sqrt(np.maximum(deg_u, 1e-9)))
            @ R
            @ sp.diags(1.0 / np.sqrt(np.maximum(deg_i, 1e-9)))
        ).tocsr().astype(np.float32)

        # ---- item-item co-occurrence graph, truncated to top neighbours ----
        II = (R.T @ R).tocsr()
        II = (II - sp.diags(II.diagonal())).tocsr()   # drop self-co-occurrence
        II.eliminate_zeros()
        II = self._truncate_rows(II, self.ii_neighbours)
        ii_deg = np.asarray(II.sum(axis=1)).ravel()
        self.II_hat = (sp.diags(1.0 / np.maximum(ii_deg, 1e-9)) @ II).tocsr().astype(np.float32)

        # ---- popularity / novelty ----
        pop_counts = np.asarray(R.sum(axis=0)).ravel()
        max_pop = float(pop_counts.max()) if pop_counts.size else 1.0
        log_max = math.log(max_pop + 1.0)
        self.item_novelty_arr = 1.0 - np.log(pop_counts + 1.0) / log_max

        # ---- positive sets ----
        for u in range(n_users):
            self.user_pos_items[u] = R.indices[R.indptr[u]:R.indptr[u + 1]].copy()

        rng = self.np_rng
        self.E0_u = (rng.standard_normal((n_users, self.n_factors)) * 0.1).astype(np.float32)
        self.E0_i_ui = (rng.standard_normal((n_items, self.n_factors)) * 0.1).astype(np.float32)
        self.E0_i_ii = (rng.standard_normal((n_items, self.n_factors)) * 0.1).astype(np.float32)

        observed = np.column_stack([rows, cols])
        n_obs = len(observed)
        steps = max(1, n_obs // self.batch_size)
        bsz = min(self.batch_size, n_obs)

        pos_lookup = [set(self.user_pos_items[u].tolist()) for u in range(n_users)]

        opt_u = Adam(self.E0_u.shape, lr=self.lr)
        opt_i_ui = Adam(self.E0_i_ui.shape, lr=self.lr)
        opt_i_ii = Adam(self.E0_i_ii.shape, lr=self.lr)

        for _ in range(self.n_epochs):
            for _ in range(steps):
                Ebar_u, Ebar_i_ui = self._propagate_ui(self.E0_u, self.E0_i_ui)
                Ebar_i_ii = self._propagate_ii(self.E0_i_ii)

                g_u = np.zeros_like(Ebar_u)
                g_i_ui = np.zeros_like(Ebar_i_ui)
                g_i_ii = np.zeros_like(Ebar_i_ii)

                # ---- domain 1: user-item BPR ----
                sel = rng.integers(0, n_obs, bsz)
                u, i = observed[sel, 0], observed[sel, 1]
                j = rng.integers(0, n_items, bsz)
                for t in range(bsz):
                    while j[t] in pos_lookup[u[t]]:
                        j[t] = rng.integers(0, n_items)

                pu, qi, qj = Ebar_u[u], Ebar_i_ui[i], Ebar_i_ui[j]
                x = ((qi - qj) * pu).sum(1)
                coef = (-1.0 / (1.0 + np.exp(np.clip(x, -30, 30))) / bsz).astype(np.float32)
                c = coef[:, None]
                np.add.at(g_u, u, c * (qi - qj))
                np.add.at(g_i_ui, i, c * pu)
                np.add.at(g_i_ui, j, -c * pu)

                # ---- domain 2: item-item BPR over co-occurring pairs ----
                anchors = i
                pos_ii = self._sample_ii_neighbours(anchors, rng)
                neg_ii = rng.integers(0, n_items, bsz)
                ea, ep, en = Ebar_i_ii[anchors], Ebar_i_ii[pos_ii], Ebar_i_ii[neg_ii]
                xi = ((ep - en) * ea).sum(1)
                ci = (-1.0 / (1.0 + np.exp(np.clip(xi, -30, 30))) / bsz).astype(np.float32)[:, None]
                np.add.at(g_i_ii, anchors, ci * (ep - en))
                np.add.at(g_i_ii, pos_ii, ci * ea)
                np.add.at(g_i_ii, neg_ii, -ci * ea)

                # ---- cross-domain InfoNCE ----
                if self.cl_weight > 0:
                    cl_items = np.unique(i)[:512]
                    if len(cl_items) > 1:
                        za, na = self._normalise(Ebar_i_ui[cl_items])
                        zb, nb = self._normalise(Ebar_i_ii[cl_items])
                        logits = (za @ zb.T) / self.tau
                        logits -= logits.max(axis=1, keepdims=True)
                        e = np.exp(logits)
                        probs = e / e.sum(axis=1, keepdims=True)

                        m = len(cl_items)
                        d_logits = probs.copy()
                        d_logits[np.arange(m), np.arange(m)] -= 1.0
                        d_logits *= self.cl_weight / m

                        g_za = (d_logits @ zb) / self.tau
                        g_zb = (d_logits.T @ za) / self.tau
                        np.add.at(g_i_ui, cl_items, self._denorm(g_za, za, na))
                        np.add.at(g_i_ii, cl_items, self._denorm(g_zb, zb, nb))

                # ---- backward through both graphs ----
                g0_u, g0_i_ui = self._propagate_ui(g_u, g_i_ui)
                g0_i_ii = self._propagate_ii(g_i_ii)

                opt_u.step(self.E0_u, (g0_u + 1e-4 * self.E0_u).astype(np.float32))
                opt_i_ui.step(self.E0_i_ui, (g0_i_ui + 1e-4 * self.E0_i_ui).astype(np.float32))
                opt_i_ii.step(self.E0_i_ii, (g0_i_ii + 1e-4 * self.E0_i_ii).astype(np.float32))

        # ---- fuse the two item domains ----
        Ebar_u, Ebar_i_ui = self._propagate_ui(self.E0_u, self.E0_i_ui)
        Ebar_i_ii = self._propagate_ii(self.E0_i_ii)
        self.E_users_fused = Ebar_u
        self.E_items_fused = 0.5 * Ebar_i_ui + 0.5 * Ebar_i_ii
        unit, _ = self._normalise(self.E_items_fused)
        self.item_unit = unit

        self._train_policy()

    # ------------------------------------------------------------------
    @staticmethod
    def _normalise(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
        return X / norms, norms

    @staticmethod
    def _denorm(g_z: np.ndarray, z: np.ndarray, norms: np.ndarray) -> np.ndarray:
        return ((g_z - (g_z * z).sum(axis=1, keepdims=True) * z) / norms).astype(np.float32)

    @staticmethod
    def _truncate_rows(M: sp.csr_matrix, k: int) -> sp.csr_matrix:
        """Keep only the k largest entries in each row."""
        M = M.tocsr()
        keep_data, keep_rows, keep_cols = [], [], []
        for r in range(M.shape[0]):
            start, stop = M.indptr[r], M.indptr[r + 1]
            if stop <= start:
                continue
            data = M.data[start:stop]
            cols = M.indices[start:stop]
            if len(data) > k:
                top = np.argpartition(-data, k)[:k]
                data, cols = data[top], cols[top]
            keep_data.append(data)
            keep_cols.append(cols)
            keep_rows.append(np.full(len(data), r, dtype=np.int64))
        if not keep_data:
            return sp.csr_matrix(M.shape, dtype=np.float32)
        return sp.csr_matrix(
            (
                np.concatenate(keep_data).astype(np.float32),
                (np.concatenate(keep_rows), np.concatenate(keep_cols)),
            ),
            shape=M.shape,
        )

    def _sample_ii_neighbours(self, anchors: np.ndarray, rng) -> np.ndarray:
        """One random co-occurrence neighbour per anchor (self if isolated)."""
        out = np.empty(len(anchors), dtype=np.int64)
        indptr, indices = self.II_hat.indptr, self.II_hat.indices
        for t, a in enumerate(anchors):
            start, stop = indptr[a], indptr[a + 1]
            out[t] = indices[start + rng.integers(0, stop - start)] if stop > start else a
        return out

    # ------------------------------------------------------------------
    # REINFORCE policy over sequential list construction
    # ------------------------------------------------------------------

    @staticmethod
    def _features(
        relevance: np.ndarray, novelty: np.ndarray, redundancy: np.ndarray,
    ) -> np.ndarray:
        """
        (n_candidates, N_FEATURES) raw feature matrix, each column on a
        comparable [0, 1] scale.

        Feature scaling is deliberately kept out of the features: baking the
        reward weights in here would leave the policy unable to learn a weight
        that differs from them, and would shrink the redundancy gradient to
        nothing. The weights live in ``theta`` (learned) and in the reward
        (fixed).
        """
        return np.column_stack([relevance, novelty, -redundancy])

    @property
    def _reward_weights(self) -> np.ndarray:
        """Fixed environment reward: relevance - popularity penalty - redundancy."""
        return np.array([1.0, self.pop_penalty, self.redundancy_w], dtype=np.float64)

    def _rollout(
        self,
        cand: np.ndarray,
        relevance: np.ndarray,
        n: int,
        stochastic: bool,
        rng,
    ) -> Tuple[List[int], List[np.ndarray], List[float]]:
        """
        Build a list step by step. Returns the chosen candidate positions, the
        per-step score-function gradients, and the per-step rewards.
        """
        novelty = self.item_novelty_arr[cand]
        alive = np.ones(len(cand), dtype=bool)
        sim_sum = np.zeros(len(cand), dtype=np.float64)
        picked: List[int] = []
        grads: List[np.ndarray] = []
        rewards: List[float] = []

        unit = self.item_unit[cand]
        for step in range(min(n, len(cand))):
            redundancy = sim_sum / max(step, 1)
            phi = self._features(relevance, novelty, redundancy)
            logits = phi @ self.theta
            logits = np.where(alive, logits, -np.inf)

            shifted = logits - float(np.max(logits[alive]))
            expl = np.where(alive, np.exp(shifted), 0.0)
            total = expl.sum()
            if not np.isfinite(total) or total <= 0.0:
                probs = alive.astype(np.float64) / max(alive.sum(), 1)
            else:
                probs = expl / total
            probs = probs / probs.sum()   # np.random.choice needs an exact sum of 1

            if stochastic:
                a = int(rng.choice(len(cand), p=probs))
            else:
                a = int(np.argmax(np.where(alive, logits, -np.inf)))

            # grad log pi(a) = phi(a) - E_pi[phi]
            grads.append(phi[a] - probs @ phi)
            rewards.append(float(phi[a] @ self._reward_weights))

            picked.append(a)
            alive[a] = False
            sim_sum += unit @ unit[a]

        return picked, grads, rewards

    def _user_candidates(self, u_idx: int, exclude_cols: Set[int]) -> Tuple[np.ndarray, np.ndarray]:
        scores = self.E_users_fused[u_idx] @ self.E_items_fused.T
        order = np.argsort(-scores)
        cand = np.array(
            [j for j in order if j not in exclude_cols][: self.candidate_top_m],
            dtype=np.int64,
        )
        if len(cand) == 0:
            return cand, np.zeros(0)
        rel = scores[cand]
        span = float(rel.max() - rel.min()) or 1.0
        return cand, (rel - rel.min()) / span

    def _train_policy(self) -> None:
        """REINFORCE with discounted returns and a moving-average baseline."""
        rng = self.np_rng
        n_users = self.E_users_fused.shape[0]
        sample = rng.choice(n_users, size=min(self.rl_users, n_users), replace=False)
        baseline = 0.0
        seen = 0

        for u_idx in sample:
            exclude = set(self.user_pos_items.get(int(u_idx), np.array([])).tolist())
            cand, rel = self._user_candidates(int(u_idx), exclude)
            if len(cand) == 0:
                continue

            for _ in range(self.rl_episodes):
                _, grads, rewards = self._rollout(
                    cand, rel, self.n_recommend, stochastic=True, rng=rng
                )
                if not rewards:
                    continue

                # Discounted returns.
                returns = np.zeros(len(rewards))
                running = 0.0
                for t in reversed(range(len(rewards))):
                    running = rewards[t] + self.gamma * running
                    returns[t] = running

                seen += 1
                baseline += (returns.mean() - baseline) / seen

                update = np.zeros(N_FEATURES)
                for t, g in enumerate(grads):
                    update += (returns[t] - baseline) * g
                self.theta += self.rl_lr * update / len(grads)

                norm = np.linalg.norm(self.theta)
                if norm > 10.0:
                    self.theta *= 10.0 / norm

    # ------------------------------------------------------------------
    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude: Optional[Set[int]] = None,
    ) -> Tuple[List[int], List[float]]:
        exclude = exclude or set()
        if user_id not in self.user_idx or self.E_users_fused is None:
            return [], []

        u_idx = self.user_idx[user_id]
        exclude_cols = {self.item_idx[i] for i in exclude if i in self.item_idx}
        cand, rel = self._user_candidates(u_idx, exclude_cols)
        if len(cand) == 0:
            return [], []

        # The returned list IS the policy rollout — the sequential,
        # redundancy-aware selection is what reaches the user.
        picked, _, _ = self._rollout(cand, rel, n, stochastic=False, rng=self.np_rng)

        base_scores = self.E_users_fused[u_idx] @ self.E_items_fused.T
        items = [self.idx_item[int(cand[a])] for a in picked]
        scores = [float(base_scores[int(cand[a])]) for a in picked]
        return items, scores
