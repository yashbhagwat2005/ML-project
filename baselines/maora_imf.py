"""
MaORA-IMF — Many-objective Recommendation with Implicit Matrix Factorisation.
Reference: Z. Cui et al. (2021)

Objectives (4, all maximised — this is what makes the problem many-objective):
  1. Accuracy   — normalised BPR-MF relevance of the recommended items
  2. Recall     — share of recommendations in the user's top score quartile
  3. Novelty    — inverse log-popularity of the recommended items
  4. Diversity  — pairwise dissimilarity in the BPR latent factor space

Environmental selection uses NSGA-III (Deb & Jain, 2014): structured Das-Dennis
reference directions, adaptive normalisation against the ideal point and the
extreme-point hyperplane, association by perpendicular distance, and
niche-preserving selection on the splitting front. Crowding distance degenerates
with four objectives, which is precisely why NSGA-III exists.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .base_recommender import BaseRecommender
from .cf_utils import BPRMatrixFactorization, build_long_tail_set
from .moea_utils import (
    compromise_index,
    das_dennis,
    guided_mutation,
    nsga3_survival,
    pareto_front_indices,
    subset_crossover,
)


class MaORAIMF(BaseRecommender):
    """
    Many-objective BPR-MF recommendation.

    Parameters
    ----------
    n_factors       : latent factor dimensions
    bpr_epochs      : BPR training epochs
    pop_size        : evolutionary population size
    n_generations   : NSGA-III generations
    n_partitions    : Das-Dennis partitions for the reference directions
    n_recommend     : list length
    candidate_top_m : candidate pool size per user
    mutation_prob   : per-chromosome mutation probability
    seed            : random seed
    """

    name = "MaORA-IMF"

    def __init__(
        self,
        n_factors: int = 64,
        bpr_epochs: int = 20,
        pop_size: int = 50,
        n_generations: int = 50,
        n_partitions: int = 4,
        n_recommend: int = 30,
        candidate_top_m: int = 200,
        mutation_prob: float = 0.2,
        seed: int = 42,
    ):
        self.n_factors = n_factors
        self.bpr_epochs = bpr_epochs
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.n_partitions = n_partitions
        self.n_recommend = n_recommend
        self.candidate_top_m = candidate_top_m
        self.mutation_prob = mutation_prob
        self.seed = seed
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        # 4 objectives -> Das-Dennis with p=4 gives 35 reference directions.
        self.ref_dirs = das_dennis(4, n_partitions)

        self.bpr: Optional[BPRMatrixFactorization] = None
        self.item_popularity: Dict[int, int] = {}
        self.max_pop: int = 1
        self.long_tail: Set[int] = set()
        self.idx_item: Dict[int, int] = {}
        self.all_item_ids: List[int] = []
        self.item_novelty: Dict[int, float] = {}
        self.Q_unit: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        self.bpr = BPRMatrixFactorization(
            n_factors=self.n_factors,
            n_epochs=self.bpr_epochs,
            seed=self.seed,
        )
        self.bpr.fit(ratings_df)
        self.idx_item = self.bpr.idx_item
        self.all_item_ids = list(self.idx_item.values())

        pop_series = ratings_df.groupby("item_id")["rating"].count()
        self.item_popularity = pop_series.to_dict()
        self.max_pop = int(pop_series.max()) if len(pop_series) > 0 else 1
        self.long_tail = build_long_tail_set(ratings_df)

        log_max = math.log(self.max_pop + 1)
        self.item_novelty = {
            iid: 1.0 - math.log(self.item_popularity.get(iid, 0) + 1) / log_max
            for iid in self.all_item_ids
        }

        # Pre-normalised item factors for O(1) latent diversity.
        Q = self.bpr.Q
        norms = np.linalg.norm(Q, axis=1, keepdims=True)
        self.Q_unit = Q / np.maximum(norms, 1e-9)

    # ------------------------------------------------------------------
    # Objectives — all maximised, all scaled to [0, 1]
    # ------------------------------------------------------------------

    def _accuracy(self, recs: List[int], norm_scores: np.ndarray) -> float:
        vals = [
            float(norm_scores[self.bpr.item_idx[i]])
            for i in recs if i in self.bpr.item_idx
        ]
        return float(np.mean(vals)) if vals else 0.0

    def _recall(self, recs: List[int], raw_scores: np.ndarray, threshold: float) -> float:
        if not recs:
            return 0.0
        hits = sum(
            1 for i in recs
            if i in self.bpr.item_idx and raw_scores[self.bpr.item_idx[i]] >= threshold
        )
        return hits / len(recs)

    def _novelty(self, recs: List[int]) -> float:
        if not recs:
            return 0.0
        return float(np.mean([self.item_novelty.get(i, 1.0) for i in recs]))

    def _latent_diversity(self, recs: List[int]) -> float:
        rows = [self.bpr.item_idx[i] for i in recs if i in self.bpr.item_idx]
        if len(rows) < 2:
            return 0.0
        V = self.Q_unit[rows]
        sim = V @ V.T
        n = len(rows)
        total = (sim.sum() - np.trace(sim)) / 2.0
        # Cosine lives in [-1, 1]; rescale the dissimilarity into [0, 1].
        mean_sim = total / (n * (n - 1) / 2.0)
        return float(np.clip((1.0 - mean_sim) / 2.0, 0.0, 1.0))

    def _fitness(
        self,
        sol: List[int],
        norm_scores: np.ndarray,
        raw_scores: np.ndarray,
        threshold: float,
    ) -> Tuple[float, float, float, float]:
        return (
            self._accuracy(sol, norm_scores),
            self._recall(sol, raw_scores, threshold),
            self._novelty(sol),
            self._latent_diversity(sol),
        )

    # ------------------------------------------------------------------
    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude: Optional[Set[int]] = None,
    ) -> Tuple[List[int], List[float]]:
        exclude = exclude or set()
        if self.bpr is None or user_id not in self.bpr.user_idx:
            return [], []

        u_idx = self.bpr.user_idx[user_id]
        raw_scores = self.bpr.score_all()[u_idx]

        # Per-user constants, computed once rather than inside the fitness call.
        s_min, s_max = float(raw_scores.min()), float(raw_scores.max())
        span = (s_max - s_min) or 1.0
        norm_scores = (raw_scores - s_min) / span
        threshold = float(np.percentile(raw_scores, 75))

        ranked = sorted(
            (i for i in self.all_item_ids if i not in exclude),
            key=lambda i: -float(raw_scores[self.bpr.item_idx[i]]),
        )
        pool = ranked[: self.candidate_top_m]
        if not pool:
            return [], []
        n = min(n, len(pool))

        novelty_ranked = sorted(pool, key=lambda i: -self.item_novelty.get(i, 1.0))

        greedy = pool[:n]
        population = [
            list(greedy) if self.rng.random() < 0.5 else self.rng.sample(pool, n)
            for _ in range(self.pop_size)
        ]

        def fit_of(sol: List[int]):
            return self._fitness(sol, norm_scores, raw_scores, threshold)

        for _ in range(self.n_generations):
            # NSGA-III draws parents uniformly: selection pressure comes from
            # reference-point niching in the survival step, not from mating.
            offspring: List[List[int]] = []
            for _ in range(self.pop_size):
                p1 = population[self.rng.randrange(len(population))]
                p2 = population[self.rng.randrange(len(population))]
                child = subset_crossover(self.rng, p1, p2, n, pool)
                child = guided_mutation(
                    self.rng, child, novelty_ranked, self.mutation_prob, top_bias=30
                )
                offspring.append(child)

            combined = population + offspring
            c_fits = [fit_of(sol) for sol in combined]
            survivors = nsga3_survival(c_fits, self.pop_size, self.ref_dirs, self.rng)
            population = [combined[i] for i in survivors]

        final_fits = [fit_of(sol) for sol in population]
        front = pareto_front_indices(final_fits)
        best = front[compromise_index([final_fits[i] for i in front])]

        recs = population[best][:n]
        scores = [float(raw_scores[self.bpr.item_idx[i]]) for i in recs]
        return recs, scores
