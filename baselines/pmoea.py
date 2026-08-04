"""
PMOEA — Probabilistic/topic-aware Multi-Objective Evolutionary Algorithm for
recommendation.
Reference: L. Cui et al. (2017)

Objectives (2, both maximised):
  1. Accuracy  — mean predicted rating of the recommended items
  2. Diversity — fraction of latent topics covered by the list

Genetic operators are topic-aware: mutation preferentially injects items from
topics that the current list does not yet cover.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.preprocessing import MultiLabelBinarizer

from .base_recommender import BaseRecommender
from .cf_utils import UserCF, build_long_tail_set
from .moea_utils import (
    compromise_index,
    crowded_tournament,
    crowding_distance,
    fast_non_dominated_sort,
    front_ranks,
    nsga2_survival,
    pareto_front_indices,
    subset_crossover,
)


class PMOEA(BaseRecommender):
    """
    Topic-aware NSGA-II recommendation.

    Parameters
    ----------
    k_neighbors     : number of user-CF neighbours
    n_topics        : number of latent topics (genre-based LDA)
    pop_size        : NSGA-II population size
    n_generations   : number of NSGA-II generations
    n_recommend     : recommendation list length per user
    candidate_top_m : candidate pool size per user
    mutation_prob   : per-chromosome mutation probability
    seed            : random seed
    """

    name = "PMOEA"

    def __init__(
        self,
        k_neighbors: int = 30,
        n_topics: int = 10,
        pop_size: int = 50,
        n_generations: int = 50,
        n_recommend: int = 30,
        candidate_top_m: int = 200,
        mutation_prob: float = 0.2,
        seed: int = 42,
    ):
        self.k_neighbors = k_neighbors
        self.n_topics = n_topics
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.n_recommend = n_recommend
        self.candidate_top_m = candidate_top_m
        self.mutation_prob = mutation_prob
        self.seed = seed
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        self.cf: Optional[UserCF] = None
        self.pred_matrix: Optional[np.ndarray] = None
        self.item_topics: Optional[np.ndarray] = None   # (n_items,) topic assignment
        self.items_by_topic: Dict[int, List[int]] = {}
        self.topic_of_item: Dict[int, int] = {}
        self.n_topics_actual: int = 1
        self.all_items: List[int] = []
        self.long_tail: Set[int] = set()
        self.item_idx: Dict[int, int] = {}
        self.idx_item: Dict[int, int] = {}
        self.user_idx: Dict[int, int] = {}

    # ------------------------------------------------------------------
    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        self.cf = UserCF(k_neighbors=self.k_neighbors)
        self.cf.fit(ratings_df)
        self.pred_matrix = self.cf.predict_all()
        self.item_idx = self.cf.item_idx
        self.idx_item = self.cf.idx_item
        self.user_idx = self.cf.user_idx
        self.all_items = list(self.idx_item.values())
        self.long_tail = build_long_tail_set(ratings_df)

        self._build_topic_model(items_df)

    def _build_topic_model(self, items_df: pd.DataFrame) -> None:
        """Assign each item a latent topic from its genre profile."""
        genre_col = next(
            (c for c in ["genres", "genre", "Genres"] if c in items_df.columns), None
        )
        item_genres: Dict[int, List[str]] = {}
        if genre_col:
            for _, row in items_df.iterrows():
                iid = int(row.get("item_id", row.name))
                raw = row[genre_col]
                if isinstance(raw, list):
                    item_genres[iid] = raw
                elif isinstance(raw, str):
                    item_genres[iid] = [g.strip() for g in raw.replace("|", ",").split(",") if g.strip()]

        items_in_cf = list(self.item_idx.keys())
        genre_lists = [item_genres.get(iid, ["Unknown"]) for iid in items_in_cf]
        mlb = MultiLabelBinarizer()
        X = mlb.fit_transform(genre_lists).astype(np.float64)

        if X.shape[1] == 0 or X.shape[0] < self.n_topics:
            self.item_topics = self.np_rng.integers(0, self.n_topics, len(items_in_cf))
            self.n_topics_actual = int(self.n_topics)
        else:
            n_components = min(self.n_topics, X.shape[1])
            lda = LatentDirichletAllocation(
                n_components=n_components,
                random_state=self.seed,
                max_iter=20,
            )
            topic_dist = lda.fit_transform(X)
            self.item_topics = topic_dist.argmax(axis=1)
            # Diversity is normalised by the number of topics that actually
            # exist, not by the requested n_topics.
            self.n_topics_actual = int(n_components)

        self.items_by_topic = {}
        self.topic_of_item = {}
        for j, iid in enumerate(items_in_cf):
            t = int(self.item_topics[j])
            self.items_by_topic.setdefault(t, []).append(iid)
            self.topic_of_item[iid] = t
        self.n_topics_actual = max(len(self.items_by_topic), 1)

    # ------------------------------------------------------------------
    # Objectives (both maximised)
    # ------------------------------------------------------------------

    def _accuracy(self, recs: List[int], u_idx: int) -> float:
        scores = [
            float(self.pred_matrix[u_idx, self.item_idx[i]])
            for i in recs if i in self.item_idx
        ]
        return float(np.mean(scores)) / 5.0 if scores else 0.0

    def _topic_diversity(self, recs: List[int]) -> float:
        """Inter-topic diversity: fraction of existing topics covered."""
        if not recs:
            return 0.0
        topics = {self.topic_of_item[i] for i in recs if i in self.topic_of_item}
        return len(topics) / max(self.n_topics_actual, 1)

    def _fitness(self, sol: List[int], u_idx: int) -> Tuple[float, float]:
        return (self._accuracy(sol, u_idx), self._topic_diversity(sol))

    # ------------------------------------------------------------------
    # Topic-aware mutation
    # ------------------------------------------------------------------

    def _topic_mutation(
        self, recs: List[int], pool: List[int], pool_lookup: Set[int],
    ) -> List[int]:
        """Swap one item for a candidate from a topic the list does not cover."""
        if not recs or self.rng.random() >= self.mutation_prob:
            return recs

        current_topics = {self.topic_of_item[i] for i in recs if i in self.topic_of_item}
        current_items = set(recs)

        under = [t for t in self.items_by_topic if t not in current_topics]
        if under:
            target = under[self.rng.randrange(len(under))]
            candidates = [
                i for i in self.items_by_topic.get(target, [])
                if i not in current_items and i in pool_lookup
            ]
        else:
            # Every topic already represented — fall back to a plain
            # replacement so the operator never becomes a no-op.
            candidates = [i for i in pool if i not in current_items]

        if not candidates:
            return recs

        mutated = list(recs)
        mutated[self.rng.randrange(len(mutated))] = candidates[self.rng.randrange(len(candidates))]
        return mutated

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
            key=lambda i: -float(self.pred_matrix[u_idx, self.item_idx[i]]),
        )
        pool = ranked[: self.candidate_top_m]
        if not pool:
            return [], []
        pool_lookup = set(pool)
        n = min(n, len(pool))

        greedy = pool[:n]
        population: List[List[int]] = []
        for _ in range(self.pop_size):
            if self.rng.random() < 0.5:
                population.append(list(greedy))
            else:
                population.append(self.rng.sample(pool, n))

        for _ in range(self.n_generations):
            fits = [self._fitness(sol, u_idx) for sol in population]
            fronts = fast_non_dominated_sort(fits)
            ranks = front_ranks(fronts)
            crowd: Dict[int, float] = {}
            for fr in fronts:
                crowd.update(crowding_distance(fr, fits))

            # Full-size offspring, both parents by crowded tournament.
            offspring: List[List[int]] = []
            for _ in range(self.pop_size):
                p1 = population[crowded_tournament(self.rng, len(population), ranks, crowd)]
                p2 = population[crowded_tournament(self.rng, len(population), ranks, crowd)]
                child = subset_crossover(self.rng, p1, p2, n, pool)
                child = self._topic_mutation(child, pool, pool_lookup)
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
