"""
AE-MC + NSGA-II — Autoencoder Multi-Criteria + NSGA-II.
Reference: Rajput et al. (2025)

Core idea: a denoising autoencoder is trained on the user-item interaction
matrix to learn a compressed preference representation; the reconstruction is
then used as the relevance signal for an NSGA-II search over recommendation
lists.

Objectives (2, both maximised):
  1. Reconstruction relevance — mean AE-reconstructed preference for the list
  2. Item-level diversity     — pairwise dissimilarity in AE item space

Known limitation
----------------
The "multi-criteria" component of the source method needs per-aspect ratings
(e.g. story / acting / visuals). MovieLens carries a single overall rating, so
this baseline necessarily runs in single-criterion mode: the AE reconstructs one
rating channel rather than several. That is a property of the dataset, not of
the implementation, and should be stated when reporting the comparison.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .base_recommender import BaseRecommender
from .cf_utils import build_long_tail_set, build_rating_matrix
from .moea_utils import (
    compromise_index,
    crowded_tournament,
    crowding_distance,
    fast_non_dominated_sort,
    front_ranks,
    guided_mutation,
    nsga2_survival,
    pareto_front_indices,
    subset_crossover,
)


class _DenoisingAutoencoder:
    """
    Four-layer denoising autoencoder (n_items -> hidden -> bottleneck -> hidden
    -> n_items) trained with mini-batch SGD.

    A denoising AE reconstructs the *clean* input from a corrupted copy, so the
    loss is dense over all item positions (including unobserved ones) rather
    than masked to observed entries.
    """

    def __init__(
        self,
        n_items: int,
        hidden_dim: int = 256,
        bottleneck: int = 64,
        noise: float = 0.5,
        lr: float = 0.01,
        n_epochs: int = 20,
        batch_size: int = 64,
        seed: int = 42,
    ):
        rng = np.random.default_rng(seed)
        # He-style scaling keeps ReLU activations alive at this depth.
        self.W1 = (rng.standard_normal((n_items, hidden_dim)) * np.sqrt(2.0 / n_items)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = (rng.standard_normal((hidden_dim, bottleneck)) * np.sqrt(2.0 / hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(bottleneck, dtype=np.float32)
        self.W3 = (rng.standard_normal((bottleneck, hidden_dim)) * np.sqrt(2.0 / bottleneck)).astype(np.float32)
        self.b3 = np.zeros(hidden_dim, dtype=np.float32)
        self.W4 = (rng.standard_normal((hidden_dim, n_items)) * np.sqrt(2.0 / hidden_dim)).astype(np.float32)
        self.b4 = np.zeros(n_items, dtype=np.float32)
        self.noise = noise
        self.lr = lr
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.rng = rng

    @staticmethod
    def _relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, x)

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    def encode(self, X: np.ndarray) -> np.ndarray:
        H1 = self._relu(X @ self.W1 + self.b1)
        return self._relu(H1 @ self.W2 + self.b2)

    def decode(self, Z: np.ndarray) -> np.ndarray:
        H3 = self._relu(Z @ self.W3 + self.b3)
        return self._sigmoid(H3 @ self.W4 + self.b4)

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        return self.decode(self.encode(X))

    def fit(self, R: np.ndarray) -> None:
        """Mini-batch training. Per-sample outer products over an
        (n_items x hidden) weight matrix are orders of magnitude slower and
        make the ML-1M run infeasible."""
        n_users = R.shape[0]
        R_norm = (R / 5.0).astype(np.float32)
        lr = self.lr

        for _ in range(self.n_epochs):
            perm = self.rng.permutation(n_users)
            for start in range(0, n_users, self.batch_size):
                idx = perm[start:start + self.batch_size]
                X = R_norm[idx]
                bsz = X.shape[0]

                mask = (self.rng.random(X.shape) > self.noise).astype(np.float32)
                Xn = X * mask

                # ---- forward ----
                H1 = self._relu(Xn @ self.W1 + self.b1)
                Z = self._relu(H1 @ self.W2 + self.b2)
                H3 = self._relu(Z @ self.W3 + self.b3)
                Xh = self._sigmoid(H3 @ self.W4 + self.b4)

                # ---- backward (MSE through the sigmoid output) ----
                dOut = ((Xh - X) * Xh * (1.0 - Xh)) / bsz
                gW4 = H3.T @ dOut
                gb4 = dOut.sum(axis=0)

                dH3 = (dOut @ self.W4.T) * (H3 > 0)
                gW3 = Z.T @ dH3
                gb3 = dH3.sum(axis=0)

                dZ = (dH3 @ self.W3.T) * (Z > 0)
                gW2 = H1.T @ dZ
                gb2 = dZ.sum(axis=0)

                dH1 = (dZ @ self.W2.T) * (H1 > 0)
                gW1 = Xn.T @ dH1
                gb1 = dH1.sum(axis=0)

                self.W4 -= lr * gW4
                self.b4 -= lr * gb4
                self.W3 -= lr * gW3
                self.b3 -= lr * gb3
                self.W2 -= lr * gW2
                self.b2 -= lr * gb2
                self.W1 -= lr * gW1
                self.b1 -= lr * gb1

    def item_embeddings(self) -> np.ndarray:
        """
        Item representations = the decoder's output weights, W4[:, i].

        Each column is the hidden-layer pattern that drives item i's
        reconstruction, so items reconstructed by similar latent structure sit
        close together. Passing a one-hot item vector through the *encoder*
        instead would just read a row of W1, which was trained on user rating
        vectors and is not an item representation.
        """
        return self.W4.T.copy()


class AEMCNsga2(BaseRecommender):
    """
    Parameters
    ----------
    ae_hidden       : autoencoder hidden dimension
    ae_bottleneck   : autoencoder bottleneck dimension
    ae_noise        : dropout-style corruption level
    ae_epochs       : autoencoder training epochs
    ae_lr           : autoencoder learning rate
    ae_batch        : autoencoder mini-batch size
    pop_size        : NSGA-II population size
    n_generations   : NSGA-II generations
    n_recommend     : recommendation list length
    candidate_top_m : candidate pool size per user
    mutation_prob   : per-chromosome mutation probability
    seed            : random seed
    """

    name = "AE-MC+NSGA-II"

    def __init__(
        self,
        ae_hidden: int = 256,
        ae_bottleneck: int = 64,
        ae_noise: float = 0.5,
        ae_epochs: int = 20,
        ae_lr: float = 0.01,
        ae_batch: int = 64,
        pop_size: int = 50,
        n_generations: int = 50,
        n_recommend: int = 30,
        candidate_top_m: int = 200,
        mutation_prob: float = 0.2,
        seed: int = 42,
    ):
        self.ae_hidden = ae_hidden
        self.ae_bottleneck = ae_bottleneck
        self.ae_noise = ae_noise
        self.ae_epochs = ae_epochs
        self.ae_lr = ae_lr
        self.ae_batch = ae_batch
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.n_recommend = n_recommend
        self.candidate_top_m = candidate_top_m
        self.mutation_prob = mutation_prob
        self.seed = seed
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        self.ae: Optional[_DenoisingAutoencoder] = None
        self.R: Optional[np.ndarray] = None
        self.R_hat: Optional[np.ndarray] = None
        self.user_idx: Dict[int, int] = {}
        self.item_idx: Dict[int, int] = {}
        self.idx_item: Dict[int, int] = {}
        self.long_tail: Set[int] = set()
        self.all_items: List[int] = []
        self.item_unit: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        R, self.user_idx, self.item_idx = build_rating_matrix(ratings_df)
        self.R = R
        self.idx_item = {v: k for k, v in self.item_idx.items()}
        self.all_items = list(self.idx_item.values())
        self.long_tail = build_long_tail_set(ratings_df)

        n_items = R.shape[1]
        self.ae = _DenoisingAutoencoder(
            n_items=n_items,
            hidden_dim=self.ae_hidden,
            bottleneck=self.ae_bottleneck,
            noise=self.ae_noise,
            lr=self.ae_lr,
            n_epochs=self.ae_epochs,
            batch_size=self.ae_batch,
            seed=self.seed,
        )
        self.ae.fit(R)

        # Batched reconstruction of the whole matrix.
        self.R_hat = self.ae.reconstruct((R / 5.0).astype(np.float32))

        emb = self.ae.item_embeddings()
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        self.item_unit = emb / np.maximum(norms, 1e-9)

    # ------------------------------------------------------------------
    def _ae_accuracy(self, recs: List[int], u_idx: int) -> float:
        scores = [
            float(self.R_hat[u_idx, self.item_idx[i]])
            for i in recs if i in self.item_idx
        ]
        return float(np.mean(scores)) if scores else 0.0

    def _ae_diversity(self, recs: List[int]) -> float:
        if self.item_unit is None:
            return 0.0
        rows = [self.item_idx[i] for i in recs if i in self.item_idx]
        if len(rows) < 2:
            return 0.0
        V = self.item_unit[rows]
        sim = V @ V.T
        n = len(rows)
        total = (sim.sum() - np.trace(sim)) / 2.0
        mean_sim = total / (n * (n - 1) / 2.0)
        return float(np.clip((1.0 - mean_sim) / 2.0, 0.0, 1.0))

    def _fitness(self, sol: List[int], u_idx: int) -> Tuple[float, float]:
        return (self._ae_accuracy(sol, u_idx), self._ae_diversity(sol))

    # ------------------------------------------------------------------
    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude: Optional[Set[int]] = None,
    ) -> Tuple[List[int], List[float]]:
        exclude = exclude or set()
        if user_id not in self.user_idx:
            return [], []
        u_idx = self.user_idx[user_id]

        ranked = sorted(
            (i for i in self.all_items if i not in exclude),
            key=lambda i: -float(self.R_hat[u_idx, self.item_idx[i]]),
        )
        pool = ranked[: self.candidate_top_m]
        if not pool:
            return [], []
        n = min(n, len(pool))

        greedy = pool[:n]
        population = [
            list(greedy) if self.rng.random() < 0.5 else self.rng.sample(pool, n)
            for _ in range(self.pop_size)
        ]

        for _ in range(self.n_generations):
            fits = [self._fitness(sol, u_idx) for sol in population]
            fronts = fast_non_dominated_sort(fits)
            ranks = front_ranks(fronts)
            crowd: Dict[int, float] = {}
            for fr in fronts:
                crowd.update(crowding_distance(fr, fits))

            offspring: List[List[int]] = []
            for _ in range(self.pop_size):
                p1 = population[crowded_tournament(self.rng, len(population), ranks, crowd)]
                p2 = population[crowded_tournament(self.rng, len(population), ranks, crowd)]
                child = subset_crossover(self.rng, p1, p2, n, pool)
                child = guided_mutation(self.rng, child, pool, self.mutation_prob, top_bias=40)
                offspring.append(child)

            combined = population + offspring
            c_fits = [self._fitness(sol, u_idx) for sol in combined]
            population = [combined[i] for i in nsga2_survival(c_fits, self.pop_size)]

        final_fits = [self._fitness(sol, u_idx) for sol in population]
        front = pareto_front_indices(final_fits)
        best = front[compromise_index([final_fits[i] for i in front])]

        recs = population[best][:n]
        scores = [float(self.R_hat[u_idx, self.item_idx[i]]) for i in recs]
        return recs, scores
