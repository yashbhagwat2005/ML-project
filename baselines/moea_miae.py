"""
MOEA-MIAE — Multi-Objective EA with Multi-subpopulation Interaction and
Adaptation.
Reference: Chu & Tian (2025)

Three sub-populations each pursue a different driver over the same three
objectives (accuracy, novelty, genre diversity):

  * Sub-pop 1 (Accuracy)     — ranks by predicted-rating accuracy
  * Sub-pop 2 (Hypervolume)  — ranks by *exclusive* hypervolume contribution
  * Sub-pop 3 (Novelty)      — ranks by item novelty

Interaction: sub-populations periodically migrate their best individuals.
Adaptation: each sub-population adapts its own mutation rate with Rechenberg's
1/5 success rule, and migration is triggered early when a sub-population
stagnates.

Note on the indicator: the exclusive hypervolume contribution of a solution is
HV(S) - HV(S \\ {s}), i.e. the region it alone dominates. The product of a
solution's objective values is a scalarisation and carries no information about
how the population covers the front, so it cannot drive an indicator-based
sub-population.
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
    exclusive_hypervolume_contributions,
    guided_mutation,
    pareto_front_indices,
    subset_crossover,
)


class MOEAMiAE(BaseRecommender):
    """
    Parameters
    ----------
    k_neighbors     : CF neighbours
    sub_pop_size    : population size per sub-population
    n_generations   : number of generations
    migration_freq  : baseline migration interval (adapted at run time)
    n_recommend     : recommendation list length
    candidate_top_m : candidate pool size per user
    mutation_prob   : initial per-chromosome mutation probability
    seed            : random seed
    """

    name = "MOEA-MIAE"

    def __init__(
        self,
        k_neighbors: int = 30,
        sub_pop_size: int = 30,
        n_generations: int = 50,
        migration_freq: int = 10,
        n_recommend: int = 30,
        candidate_top_m: int = 200,
        mutation_prob: float = 0.2,
        seed: int = 42,
    ):
        self.k_neighbors = k_neighbors
        self.sub_pop_size = sub_pop_size
        self.n_generations = n_generations
        self.migration_freq = migration_freq
        self.n_recommend = n_recommend
        self.candidate_top_m = candidate_top_m
        self.mutation_prob = mutation_prob
        self.seed = seed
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
        self.item_novelty: Dict[int, float] = {}
        self.max_pop: int = 1
        self.all_items: List[int] = []
        self.n_genres_total: int = 1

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

        pop_s = ratings_df.groupby("item_id")["rating"].count()
        self.item_popularity = pop_s.to_dict()
        self.max_pop = int(pop_s.max()) if len(pop_s) > 0 else 1

        log_max = math.log(self.max_pop + 1)
        self.item_novelty = {
            iid: 1.0 - math.log(self.item_popularity.get(iid, 0) + 1) / log_max
            for iid in self.all_items
        }

        genre_col = next((c for c in ["genres", "genre"] if c in items_df.columns), None)
        if genre_col:
            for _, row in items_df.iterrows():
                iid = int(row.get("item_id", row.name))
                raw = row[genre_col]
                genres = (raw if isinstance(raw, list)
                          else [g.strip() for g in raw.replace("|", ",").split(",") if g.strip()])
                self.item_genres[iid] = genres
        self.n_genres_total = max(
            len({g for gs in self.item_genres.values() for g in gs}), 1
        )

    # ------------------------------------------------------------------
    # Objectives (all maximised)
    # ------------------------------------------------------------------

    def _accuracy(self, recs: List[int], u_idx: int) -> float:
        scores = [
            float(self.pred_matrix[u_idx, self.item_idx[i]])
            for i in recs if i in self.item_idx
        ]
        return float(np.mean(scores)) / 5.0 if scores else 0.0

    def _novelty(self, recs: List[int]) -> float:
        if not recs:
            return 0.0
        return float(np.mean([self.item_novelty.get(i, 1.0) for i in recs]))

    def _genre_diversity(self, recs: List[int]) -> float:
        genres = set()
        for i in recs:
            genres.update(self.item_genres.get(i, []))
        return len(genres) / self.n_genres_total

    def _objectives(self, sol: List[int], u_idx: int) -> Tuple[float, float, float]:
        return (self._accuracy(sol, u_idx), self._novelty(sol), self._genre_diversity(sol))

    # ------------------------------------------------------------------
    def _driver_scores(
        self, fits: List[Tuple[float, float, float]], driver: str,
    ) -> List[float]:
        """Rank key for a sub-population's own driver."""
        if driver == "hypervolume":
            return exclusive_hypervolume_contributions(fits, n_samples=4096, seed=self.seed)
        obj = 0 if driver == "accuracy" else 1
        return [f[obj] for f in fits]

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
        n = min(n, len(pool))

        novelty_ranked = sorted(pool, key=lambda i: -self.item_novelty.get(i, 1.0))
        mut_pool = {"accuracy": pool, "novelty": novelty_ranked, "hypervolume": pool}

        def _init_pop() -> List[List[int]]:
            out = []
            for k in range(self.sub_pop_size):
                if k < self.sub_pop_size // 3:
                    out.append(pool[:n])
                elif k < 2 * self.sub_pop_size // 3:
                    out.append(novelty_ranked[:n])
                else:
                    out.append(self.rng.sample(pool, n))
            return out

        drivers = ["accuracy", "hypervolume", "novelty"]
        subpops = [_init_pop() for _ in drivers]

        # Per-sub-population adaptive state.
        mut_rates = [self.mutation_prob] * len(drivers)
        best_seen = [-math.inf] * len(drivers)
        stagnation = [0] * len(drivers)

        for gen in range(self.n_generations):
            for s, driver in enumerate(drivers):
                subpop = subpops[s]
                fits = [self._objectives(sol, u_idx) for sol in subpop]
                scores = self._driver_scores(fits, driver)
                order = sorted(range(len(subpop)), key=lambda i: -scores[i])
                elite = order[: max(3, len(order) // 5)]

                children: List[List[int]] = []
                for _ in range(self.sub_pop_size // 2):
                    p1 = subpop[elite[self.rng.randrange(len(elite))]]
                    p2 = subpop[order[self.rng.randrange(len(order))]]
                    child = subset_crossover(self.rng, p1, p2, n, pool)
                    child = guided_mutation(
                        self.rng, child, mut_pool[driver], mut_rates[s], top_bias=30
                    )
                    children.append(child)

                merged = subpop + children
                m_fits = [self._objectives(sol, u_idx) for sol in merged]
                m_scores = self._driver_scores(m_fits, driver)

                # Rechenberg 1/5 success rule: measure how many offspring beat
                # the parent generation's median on this sub-population's driver.
                parent_median = float(np.median(scores)) if scores else 0.0
                successes = sum(
                    1 for i in range(len(subpop), len(merged)) if m_scores[i] > parent_median
                )
                success_rate = successes / max(len(children), 1)
                if success_rate > 0.2:
                    mut_rates[s] = max(0.05, mut_rates[s] * 0.85)   # exploit
                else:
                    mut_rates[s] = min(0.60, mut_rates[s] / 0.85)   # explore

                keep = sorted(range(len(merged)), key=lambda i: -m_scores[i])[: self.sub_pop_size]
                subpops[s] = [merged[i] for i in keep]

                top = max(m_scores) if m_scores else -math.inf
                if top > best_seen[s] + 1e-9:
                    best_seen[s] = top
                    stagnation[s] = 0
                else:
                    stagnation[s] += 1

            # Interaction: scheduled migration, brought forward when a
            # sub-population has stopped improving.
            due = (gen + 1) % self.migration_freq == 0
            if due or any(st >= self.migration_freq // 2 for st in stagnation):
                for s in range(len(drivers)):
                    donor = (s - 1) % len(drivers)
                    subpops[s][-1] = list(subpops[donor][0])
                stagnation = [0] * len(drivers)

        # ---- Combined Pareto archive across sub-populations ----
        all_sols = [sol for sp in subpops for sol in sp]
        all_fits = [self._objectives(sol, u_idx) for sol in all_sols]
        front = pareto_front_indices(all_fits)
        best = front[compromise_index([all_fits[i] for i in front])]

        recs = all_sols[best][:n]
        scores_out = [float(self.pred_matrix[u_idx, self.item_idx[i]]) for i in recs]
        return recs, scores_out
