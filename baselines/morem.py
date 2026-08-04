"""
MOREM — Multi-Objective Recommendation via Evolutionary Multitasking.
Reference: Zhang et al. (2024)

Core idea: several related recommendation tasks are solved *simultaneously* by a
single population in a unified search space, so useful genetic material found
for one task transfers to the others.

This follows the multifactorial evolutionary algorithm (MFEA; Gupta, Ong & Feng,
IEEE TEVC 2016):

  * unified representation      — every task uses the same size-n subset encoding
  * factorial cost  psi_j(p)    — p's fitness on task j
  * factorial rank  r_j(p)      — p's rank on task j across the population
  * scalar fitness  phi(p)      — 1 / min_j r_j(p)
  * skill factor    tau(p)      — argmin_j r_j(p)
  * assortative mating          — parents cross over when skill factors match or
                                  with random mating probability rmp
  * vertical cultural transmission — a child inherits one parent's skill factor
                                  and is evaluated on that task only

Tasks
  0. accuracy  — long-tail-aware predicted rating
  1. novelty   — inverse log-popularity
  2. fairness  — genre spread of the list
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
    guided_mutation,
    pareto_front_indices,
    subset_crossover,
)

INF = float("inf")


class MOREM(BaseRecommender):
    """
    Evolutionary multitasking for multi-objective recommendation.

    Parameters
    ----------
    k_neighbors     : CF neighbours
    pop_size        : size of the single unified population
    n_generations   : number of generations
    n_tasks         : number of concurrent tasks (max 3)
    rmp             : random mating probability (cross-task transfer rate)
    alpha           : head / long-tail balance for the accuracy task
    n_recommend     : recommendation list length
    candidate_top_m : candidate pool size per user
    mutation_prob   : per-chromosome mutation probability
    seed            : random seed
    """

    name = "MOREM"

    def __init__(
        self,
        k_neighbors: int = 30,
        pop_size: int = 50,
        n_generations: int = 50,
        n_tasks: int = 3,
        rmp: float = 0.3,
        alpha: float = 0.5,
        n_recommend: int = 30,
        candidate_top_m: int = 200,
        mutation_prob: float = 0.2,
        seed: int = 42,
    ):
        self.k_neighbors = k_neighbors
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.n_tasks = max(2, min(int(n_tasks), 3))
        self.rmp = rmp
        self.alpha = alpha
        self.n_recommend = n_recommend
        self.candidate_top_m = candidate_top_m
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

        pop_series = ratings_df.groupby("item_id")["rating"].count()
        self.item_popularity = pop_series.to_dict()
        self.max_pop = int(pop_series.max()) if len(pop_series) > 0 else 1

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
    # Factorial costs (higher is better on every task)
    # ------------------------------------------------------------------

    def _task_accuracy(self, recs: List[int], u_idx: int) -> float:
        lt, gen = [], []
        for iid in recs:
            if iid not in self.item_idx:
                continue
            s = float(self.pred_matrix[u_idx, self.item_idx[iid]])
            (lt if iid in self.long_tail else gen).append(s)
        lt_acc = float(np.mean(lt)) / 5.0 if lt else 0.0
        gen_acc = float(np.mean(gen)) / 5.0 if gen else 0.0
        return float(self.alpha * lt_acc + (1.0 - self.alpha) * gen_acc)

    def _task_novelty(self, recs: List[int]) -> float:
        if not recs:
            return 0.0
        return float(np.mean([self.item_novelty.get(i, 1.0) for i in recs]))

    def _task_fairness(self, recs: List[int]) -> float:
        if not recs:
            return 0.0
        genres = set()
        for iid in recs:
            genres.update(self.item_genres.get(iid, []))
        return len(genres) / self.n_genres_total

    def _factorial_cost(self, sol: List[int], task: int, u_idx: int) -> float:
        if task == 0:
            return self._task_accuracy(sol, u_idx)
        if task == 1:
            return self._task_novelty(sol)
        return self._task_fairness(sol)

    def _all_costs(self, sol: List[int], u_idx: int) -> Tuple[float, ...]:
        return tuple(self._factorial_cost(sol, t, u_idx) for t in range(self.n_tasks))

    # ------------------------------------------------------------------
    # MFEA bookkeeping
    # ------------------------------------------------------------------

    def _assign_skill_factors(
        self, costs: List[List[float]],
    ) -> Tuple[List[float], List[int]]:
        """
        Factorial ranks -> scalar fitness phi = 1/min_j r_j, skill factor
        tau = argmin_j r_j. Unevaluated tasks carry cost -inf and rank last.
        """
        n = len(costs)
        ranks = [[0] * self.n_tasks for _ in range(n)]
        for t in range(self.n_tasks):
            order = sorted(range(n), key=lambda i: -costs[i][t])  # higher is better
            for position, i in enumerate(order):
                ranks[i][t] = position + 1

        scalar_fitness: List[float] = []
        skill_factor: List[int] = []
        for i in range(n):
            best_task = min(range(self.n_tasks), key=lambda t: ranks[i][t])
            skill_factor.append(best_task)
            scalar_fitness.append(1.0 / ranks[i][best_task])
        return scalar_fitness, skill_factor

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
        mutation_pools = [pool, novelty_ranked, pool]

        # ---- Unified initial population (one population, all tasks) ----
        greedy = pool[:n]
        population: List[List[int]] = [
            list(greedy) if k < self.pop_size // 3 else self.rng.sample(pool, n)
            for k in range(self.pop_size)
        ]
        costs: List[List[float]] = [list(self._all_costs(sol, u_idx)) for sol in population]
        scalar_fitness, skill_factor = self._assign_skill_factors(costs)

        for _ in range(self.n_generations):
            offspring: List[List[int]] = []
            off_costs: List[List[float]] = []

            while len(offspring) < self.pop_size:
                a, b = self.rng.randrange(self.pop_size), self.rng.randrange(self.pop_size)
                pa, pb = population[a], population[b]
                ta, tb = skill_factor[a], skill_factor[b]

                if ta == tb or self.rng.random() < self.rmp:
                    # Assortative mating: crossover (the cross-task case is
                    # exactly where knowledge transfer happens).
                    child = subset_crossover(self.rng, pa, pb, n, pool)
                    # Vertical cultural transmission: imitate one parent's task.
                    inherited = ta if self.rng.random() < 0.5 else tb
                else:
                    # Different skill factors and no random mating: mutate alone.
                    parent, inherited = (pa, ta) if self.rng.random() < 0.5 else (pb, tb)
                    child = list(parent)

                child = guided_mutation(
                    self.rng, child, mutation_pools[inherited], self.mutation_prob, top_bias=30
                )

                # Evaluated on the inherited task only — the saving that makes
                # multitasking cheaper than running the tasks independently.
                c_costs = [-INF] * self.n_tasks
                c_costs[inherited] = self._factorial_cost(child, inherited, u_idx)

                offspring.append(child)
                off_costs.append(c_costs)

            combined = population + offspring
            combined_costs = costs + off_costs
            comb_scalar, comb_skill = self._assign_skill_factors(combined_costs)

            # Elitist selection on scalar fitness.
            order = sorted(range(len(combined)), key=lambda i: -comb_scalar[i])[: self.pop_size]
            population = [combined[i] for i in order]
            costs = [combined_costs[i] for i in order]
            skill_factor = [comb_skill[i] for i in order]

            # Refresh any factorial cost still unevaluated for a survivor, so
            # ranks stay meaningful in the next generation.
            for i, sol in enumerate(population):
                for t in range(self.n_tasks):
                    if costs[i][t] == -INF:
                        costs[i][t] = self._factorial_cost(sol, t, u_idx)
            scalar_fitness, skill_factor = self._assign_skill_factors(costs)

        final_fits = [tuple(c) for c in costs]
        front = pareto_front_indices(final_fits)
        best = front[compromise_index([final_fits[i] for i in front])]

        recs = population[best][:n]
        scores = [float(self.pred_matrix[u_idx, self.item_idx[i]]) for i in recs]
        return recs, scores
