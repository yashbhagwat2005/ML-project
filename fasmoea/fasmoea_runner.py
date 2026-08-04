"""
FAS-MOEA end-to-end runner.
Integrates data loading, CF prediction, objective setup, and NSGA-II optimisation.
Reference: Khaitan & Shrivastava (2026), IPM 104604.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .fasmoea_ga import (
    Chromosome, Fitness,
    crossover, crowding_distance, fast_non_dominated_sort,
    hypervolume, mutate, select_operating_point, tournament_select,
)
from .fasmoea_model import (
    FASMOEAObjectives,
    build_global_genre_dist,
    build_user_genre_weights,
    derive_interaction_hours,
)
from baselines.base_recommender import BaseRecommender
from baselines.cf_utils import UserCF, ItemCF, build_long_tail_set


class FASMOEARunner(BaseRecommender):
    """
    Full FAS-MOEA (User-CF or Item-CF) runner.

    Parameters
    ----------
    cf_mode             : "user" or "item" — collaborative filtering variant
    k_neighbors         : number of CF neighbours
    pop_size            : NSGA-II population size
    n_generations       : number of NSGA-II generations
    n_recommend         : recommendation list length per user
    alpha               : long-tail accuracy weight (Eq. 4)
    serendipity_thresh  : minimum predicted rating for serendipity gate (Eq. 16)
    utility_weights     : (w_A, w_F, w_S) for Eq. 22 operating-point selection
    mutation_prob       : per-user mutation probability
    candidate_top_m     : candidate pool size per user (M in Section 4.3)
    track_hypervolume   : record HV evolution for plotting
    seed                : random seed
    """

    def __init__(
        self,
        cf_mode: str = "user",
        k_neighbors: int = 30,
        pop_size: int = 50,
        n_generations: int = 100,
        n_recommend: int = 30,
        alpha: float = 0.5,
        serendipity_thresh: float = 3.5,
        utility_weights: Tuple[float, float, float] = (0.5, 0.3, 0.2),
        mutation_prob: float = 0.2,
        candidate_top_m: int = 200,
        track_hypervolume: bool = True,
        seed: int = 42,
    ):
        self.cf_mode = cf_mode
        self.k_neighbors = k_neighbors
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.n_recommend = n_recommend
        self.alpha = alpha
        self.serendipity_thresh = serendipity_thresh
        self.utility_weights = utility_weights
        self.mutation_prob = mutation_prob
        self.candidate_top_m = candidate_top_m
        self.track_hypervolume = track_hypervolume
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        self.cf: Optional[UserCF | ItemCF] = None
        self.pred_matrix: Optional[np.ndarray] = None
        self.user_idx: Dict[int, int] = {}
        self.item_idx: Dict[int, int] = {}
        self.idx_item: Dict[int, int] = {}
        self.objectives: Optional[FASMOEAObjectives] = None
        self.item_novelty: Dict[int, float] = {}
        self.all_items: List[int] = []
        self.user_train_histories: Dict[int, List[int]] = {}
        self.hv_evolution: List[Tuple[int, float]] = []   # (generation, HV)

        # Store best Pareto front after running
        self.pareto_solutions: List[Chromosome] = []
        self.pareto_fitnesses: List[Fitness] = []
        self.best_solution: Optional[Chromosome] = None

        # CF variant label for reporting
        self.name = f"FAS-MOEA ({'User-CF' if cf_mode == 'user' else 'Item-CF'})"

    # ------------------------------------------------------------------
    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        """Train CF model and set up objective context from training data."""
        # ---- Collaborative filtering ----
        if self.cf_mode == "user":
            self.cf = UserCF(k_neighbors=self.k_neighbors)
        else:
            self.cf = ItemCF(k_neighbors=self.k_neighbors)
        self.cf.fit(ratings_df)
        self.pred_matrix = self.cf.predict_all()
        self.user_idx = self.cf.user_idx
        self.item_idx = self.cf.item_idx
        self.idx_item = self.cf.idx_item
        self.all_items = list(self.idx_item.values())

        # ---- User histories ----
        for _, row in ratings_df.iterrows():
            uid = int(row["user_id"])
            iid = int(row["item_id"])
            self.user_train_histories.setdefault(uid, []).append(iid)

        # ---- Item metadata ----
        item_genres = self._parse_genres(items_df)
        long_tail = build_long_tail_set(ratings_df)

        pop_s = ratings_df.groupby("item_id")["rating"].count()
        item_popularity: Dict[int, int] = pop_s.to_dict()
        max_popularity = int(pop_s.max()) if len(pop_s) > 0 else 1

        # ---- Novelty scores (Eq. 14) ----
        log_max = math.log(max_popularity + 1)
        self.item_novelty = {
            iid: 1.0 - math.log(item_popularity.get(iid, 0) + 1) / log_max
            for iid in self.all_items
        }

        # ---- Predicted ratings dict (for objectives) ----
        pred_dict: Dict[int, Dict[int, float]] = {}
        for uid, u_idx in self.user_idx.items():
            pred_row = self.pred_matrix[u_idx]
            pred_dict[uid] = {
                self.idx_item[j]: float(pred_row[j])
                for j in range(len(pred_row))
            }

        # ---- Interaction hours ----
        interaction_hours = derive_interaction_hours(ratings_df)

        # ---- Genre context ----
        global_genre_dist = build_global_genre_dist(item_genres)
        user_genre_weights = build_user_genre_weights(self.user_train_histories, item_genres)

        self.objectives = FASMOEAObjectives(
            predicted_ratings=pred_dict,
            item_genres=item_genres,
            global_genre_dist=global_genre_dist,
            user_genre_weights=user_genre_weights,
            item_popularity=item_popularity,
            max_popularity=max_popularity,
            user_histories=self.user_train_histories,
            interaction_hours=interaction_hours,
            long_tail_items=long_tail,
            alpha=self.alpha,
            serendipity_threshold=self.serendipity_thresh,
        )

    def _parse_genres(self, items_df: pd.DataFrame) -> Dict[int, List[str]]:
        genre_col = next((c for c in ["genres", "genre", "Genres"] if c in items_df.columns), None)
        result: Dict[int, List[str]] = {}
        if genre_col is None:
            return result
        for _, row in items_df.iterrows():
            iid = int(row.get("item_id", row.name))
            raw = row[genre_col]
            if isinstance(raw, list):
                result[iid] = raw
            elif isinstance(raw, str):
                result[iid] = [g.strip() for g in raw.replace("|", ",").split(",") if g.strip()]
            else:
                result[iid] = []
        return result

    # ------------------------------------------------------------------
    def run_nsga2(
        self,
        user_ids: List[int],
        n: int = 30,
    ) -> Chromosome:
        """
        Run NSGA-II to optimise A, F, S simultaneously across all users.
        Returns the best operating-point solution (Eq. 22).
        """
        assert self.objectives is not None, "Call fit() before run_nsga2()."

        # ---- Candidate pool per user ----
        exclude_per_user: Dict[int, Set[int]] = {
            uid: set(self.user_train_histories.get(uid, []))
            for uid in user_ids
        }
        cand_per_user: Dict[int, List[int]] = {}
        for uid in user_ids:
            u_idx = self.user_idx.get(uid)
            if u_idx is None:
                cand_per_user[uid] = []
                continue
            exclude = exclude_per_user[uid]
            pred_row = self.pred_matrix[u_idx]
            sorted_items = sorted(
                [j for j in range(len(pred_row)) if self.idx_item.get(j) not in exclude],
                key=lambda j: -float(pred_row[j]),
            )
            cand_per_user[uid] = [self.idx_item[j] for j in sorted_items[: self.candidate_top_m]]

        # ---- Initialise population (seeded + random) ----
        def _greedy_sol() -> Chromosome:
            return {
                uid: cand_per_user[uid][:n]
                for uid in user_ids
            }

        def _random_sol() -> Chromosome:
            sol = {}
            for uid in user_ids:
                pool = cand_per_user[uid]
                if pool:
                    samp = self.rng.sample(pool, min(n, len(pool)))
                else:
                    samp = []
                sol[uid] = samp
            return sol

        # Half greedy, half random initialisation
        population: List[Chromosome] = []
        for k in range(self.pop_size):
            sol = _greedy_sol() if k < self.pop_size // 2 else _random_sol()
            population.append(sol)

        user_order = list(user_ids)
        # Track hypervolume at ~10 evenly spaced checkpoints across the run
        # (plus the final generation) so Figure 4 is meaningful for any length.
        step = max(self.n_generations // 10, 1)
        hv_check_gens = set(range(step, self.n_generations + 1, step))
        hv_check_gens.add(self.n_generations)
        self.hv_evolution = []

        # ---- Main NSGA-II loop ----
        for gen in range(self.n_generations):
            fitnesses: List[Fitness] = [
                self.objectives.evaluate(sol) for sol in population
            ]

            # Non-dominated sorting + crowding distance
            fronts = fast_non_dominated_sort(fitnesses)
            crowd_dists: Dict[int, float] = {}
            for fr in fronts:
                crowd_dists.update(crowding_distance(fr, fitnesses))
            front_ranks = {idx: r for r, fr in enumerate(fronts) for idx in fr}

            # Hypervolume tracking
            if self.track_hypervolume and gen + 1 in hv_check_gens:
                front0_fits = [fitnesses[i] for i in fronts[0]]
                hv = hypervolume(front0_fits)
                self.hv_evolution.append((gen + 1, hv))

            # ---- Generate offspring ----
            offspring: List[Chromosome] = []
            n_user = len(user_order)
            for _ in range(self.pop_size // 2):
                p1 = tournament_select(population, fitnesses, front_ranks, crowd_dists, self.rng)
                p2 = tournament_select(population, fitnesses, front_ranks, crowd_dists, self.rng)
                pt = self.rng.randint(1, max(n_user - 1, 1))
                c1, c2 = crossover(p1, p2, pt, user_order)
                c1 = mutate(c1, self.item_novelty, self.all_items, exclude_per_user,
                            self.mutation_prob, self.rng)
                c2 = mutate(c2, self.item_novelty, self.all_items, exclude_per_user,
                            self.mutation_prob, self.rng)
                offspring.extend([c1, c2])

            # ---- Environmental selection ----
            combined = population + offspring
            c_fits: List[Fitness] = [self.objectives.evaluate(sol) for sol in combined]
            c_fronts = fast_non_dominated_sort(c_fits)
            c_crowd: Dict[int, float] = {}
            for fr in c_fronts:
                c_crowd.update(crowding_distance(fr, c_fits))

            next_pop_idx: List[int] = []
            for fr in c_fronts:
                if len(next_pop_idx) + len(fr) <= self.pop_size:
                    next_pop_idx.extend(fr)
                else:
                    need = self.pop_size - len(next_pop_idx)
                    srt = sorted(fr, key=lambda i: -c_crowd.get(i, 0.0))
                    next_pop_idx.extend(srt[:need])
                    break

            population = [combined[i] for i in next_pop_idx]

        # ---- Extract Pareto front and select operating point ----
        final_fits: List[Fitness] = [self.objectives.evaluate(sol) for sol in population]
        final_fronts = fast_non_dominated_sort(final_fits)
        pareto_idx = final_fronts[0] if final_fronts else list(range(len(population)))

        self.pareto_solutions = [population[i] for i in pareto_idx]
        self.pareto_fitnesses = [final_fits[i] for i in pareto_idx]

        self.best_solution = select_operating_point(
            self.pareto_solutions, self.pareto_fitnesses, self.utility_weights
        )
        return self.best_solution

    # ------------------------------------------------------------------
    # BaseRecommender interface
    # ------------------------------------------------------------------

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude: Optional[Set[int]] = None,
    ) -> Tuple[List[int], List[float]]:
        """
        If run_nsga2() has been called, return the optimised recommendations.
        Otherwise fall back to CF greedy.
        """
        if self.best_solution is not None and user_id in self.best_solution:
            recs = self.best_solution[user_id][:n]
            u_idx = self.user_idx.get(user_id)
            scores = (
                [float(self.pred_matrix[u_idx, self.item_idx.get(i, 0)]) for i in recs]
                if u_idx is not None else [0.0] * len(recs)
            )
            return recs, scores
        # Fallback: greedy CF
        return self.cf.recommend(user_id, n=n, exclude=exclude) if self.cf else ([], [])

    def recommend_all(
        self,
        user_ids: List[int],
        n: int = 30,
        user_histories: Optional[Dict[int, List[int]]] = None,
    ) -> Tuple[Dict[int, List[int]], Dict[int, Dict[int, float]]]:
        """Run NSGA-II for all users, return consolidated dicts."""
        best_sol = self.run_nsga2(user_ids, n=n)
        recommendations: Dict[int, List[int]] = {}
        predicted_ratings: Dict[int, Dict[int, float]] = {}
        for uid in user_ids:
            recs, scores = self.recommend(uid, n=n)
            recommendations[uid] = recs
            predicted_ratings[uid] = dict(zip(recs, scores))
        return recommendations, predicted_ratings
