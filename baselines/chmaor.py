"""
CHMAOR — Cascade Hybrid Multi-Objective Approach for Recommendation.
Reference: D. Wang & Chen (2021)

Objectives (3, all maximised):
  1. Accuracy   — predicted rating balanced across head and long-tail items
  2. Diversity  — intra-list genre-based dissimilarity
  3. Novelty    — inverse log-popularity (provider reach novelty)

Cascade design: Stage-1 filters candidates by predicted rating; Stage-2 runs
NSGA-II over the filtered candidate set, optimising the three objectives jointly.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .base_recommender import BaseRecommender
from .cf_utils import UserCF, build_long_tail_set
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


class CHMAOR(BaseRecommender):
    """
    Parameters
    ----------
    k_neighbors     : number of CF neighbours
    cascade_top_m   : Stage-1 candidate pool per user
    pop_size        : NSGA-II population size
    n_generations   : NSGA-II generations
    n_recommend     : recommendation list length
    alpha           : head / long-tail accuracy balance
    mutation_prob   : per-chromosome mutation probability
    seed            : random seed
    """

    name = "CHMAOR"

    def __init__(
        self,
        k_neighbors: int = 30,
        cascade_top_m: int = 200,
        pop_size: int = 50,
        n_generations: int = 50,
        n_recommend: int = 30,
        alpha: float = 0.5,
        mutation_prob: float = 0.2,
        seed: int = 42,
    ):
        self.k_neighbors = k_neighbors
        self.cascade_top_m = cascade_top_m
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.n_recommend = n_recommend
        self.alpha = alpha
        self.mutation_prob = mutation_prob
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        self.cf: Optional[UserCF] = None
        self.pred_matrix: Optional[np.ndarray] = None
        self.item_idx: Dict[int, int] = {}
        self.idx_item: Dict[int, int] = {}
        self.user_idx: Dict[int, int] = {}
        self.long_tail: Set[int] = set()
        self.item_genres: Dict[int, List[str]] = {}
        self.item_popularity: Dict[int, int] = {}
        self.max_pop: int = 1
        self.genre_unit: Optional[np.ndarray] = None   # L2-normalised genre vectors
        self.genre_row: Dict[int, int] = {}           # item_id -> row in genre_unit
        self.item_novelty: Dict[int, float] = {}

    # ------------------------------------------------------------------
    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        self.cf = UserCF(k_neighbors=self.k_neighbors)
        self.cf.fit(ratings_df)
        self.pred_matrix = self.cf.predict_all()
        self.item_idx = self.cf.item_idx
        self.idx_item = self.cf.idx_item
        self.user_idx = self.cf.user_idx
        self.long_tail = build_long_tail_set(ratings_df)

        pop_series = ratings_df.groupby("item_id")["rating"].count()
        self.item_popularity = pop_series.to_dict()
        self.max_pop = int(pop_series.max()) if len(pop_series) > 0 else 1

        log_max = math.log(self.max_pop + 1)
        self.item_novelty = {
            iid: 1.0 - math.log(self.item_popularity.get(iid, 0) + 1) / log_max
            for iid in self.item_idx
        }

        # Parse genres into an L2-normalised incidence matrix. Row lookup is a
        # dict: list.index() inside the fitness loop is O(n_items) per item.
        genre_col = next((c for c in ["genres", "genre"] if c in items_df.columns), None)
        if genre_col:
            all_genres: set = set()
            for _, row in items_df.iterrows():
                iid = int(row.get("item_id", row.name))
                raw = row[genre_col]
                genres = (raw if isinstance(raw, list)
                          else [g.strip() for g in raw.replace("|", ",").split(",") if g.strip()])
                self.item_genres[iid] = genres
                all_genres.update(genres)

            genre_list = sorted(all_genres)
            genre_to_idx = {g: k for k, g in enumerate(genre_list)}

            items = list(self.item_idx.keys())
            self.genre_row = {iid: r for r, iid in enumerate(items)}
            vectors = np.zeros((len(items), len(genre_list)), dtype=np.float32)
            for r, iid in enumerate(items):
                for g in self.item_genres.get(iid, []):
                    if g in genre_to_idx:
                        vectors[r, genre_to_idx[g]] = 1.0

            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            self.genre_unit = vectors / np.maximum(norms, 1e-9)

    # ------------------------------------------------------------------
    # Objectives (all maximised, all in [0, 1])
    # ------------------------------------------------------------------

    def _accuracy(self, recs: List[int], u_idx: int) -> float:
        """Cascade-weighted accuracy over head and long-tail items."""
        lt_scores, gen_scores = [], []
        for iid in recs:
            if iid not in self.item_idx:
                continue
            s = float(self.pred_matrix[u_idx, self.item_idx[iid]])
            (lt_scores if iid in self.long_tail else gen_scores).append(s)
        lt = float(np.mean(lt_scores)) / 5.0 if lt_scores else 0.0
        gen = float(np.mean(gen_scores)) / 5.0 if gen_scores else 0.0
        return float(self.alpha * lt + (1.0 - self.alpha) * gen)

    def _diversity(self, recs: List[int]) -> float:
        """Genre-cosine intra-list diversity (1 - mean pairwise similarity)."""
        if self.genre_unit is None:
            return 0.0
        rows = [self.genre_row[i] for i in recs if i in self.genre_row]
        if len(rows) < 2:
            return 0.0
        V = self.genre_unit[rows]
        sim = V @ V.T
        n = len(rows)
        total = (sim.sum() - np.trace(sim)) / 2.0
        return float(1.0 - total / (n * (n - 1) / 2.0))

    def _novelty(self, recs: List[int]) -> float:
        """Provider-reach novelty = mean inverse log-popularity."""
        if not recs:
            return 0.0
        return float(np.mean([self.item_novelty.get(i, 1.0) for i in recs]))

    def _fitness(self, sol: List[int], u_idx: int) -> Tuple[float, float, float]:
        return (self._accuracy(sol, u_idx), self._diversity(sol), self._novelty(sol))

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

        # Stage-1: cascade candidate filtering by predicted rating.
        ranked = sorted(
            (iid for iid in self.item_idx if iid not in exclude),
            key=lambda iid: -float(self.pred_matrix[u_idx, self.item_idx[iid]]),
        )
        pool = ranked[: self.cascade_top_m]
        if not pool:
            return [], []
        n = min(n, len(pool))

        # Mutation injects from the most novel end of the candidate pool.
        novelty_ranked = sorted(pool, key=lambda i: -self.item_novelty.get(i, 1.0))

        # Stage-2: NSGA-II over the candidate pool.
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
                child = guided_mutation(
                    self.rng, child, novelty_ranked, self.mutation_prob, top_bias=30
                )
                offspring.append(child)

            combined = population + offspring
            c_fits = [self._fitness(sol, u_idx) for sol in combined]
            population = [combined[i] for i in nsga2_survival(c_fits, self.pop_size)]

        final_fits = [self._fitness(sol, u_idx) for sol in population]
        front = pareto_front_indices(final_fits)
        best = front[compromise_index([final_fits[i] for i in front])]

        recs = population[best][:n]
        scores = [float(self.pred_matrix[u_idx, self.item_idx[i]]) for i in recs]
        return recs, scores
