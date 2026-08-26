"""MOEA-MIAE baseline adapter.

    Liang Chu, Ye Tian. "Multi-objective recommendation system utilizing a
    multi-population knowledge migration framework."
    Complex & Intelligent Systems (2025) 11:255.

Wraps ``external/moea_miae/moea_miae.py``, which is a REIMPLEMENTATION FROM
THE PAPER -- no official code exists for this method. Every other baseline in
this repo vendors the authors' own release; this one cannot, and the paper must
be cited as reimplemented when the results are reported.

Four deviations, all forced by the paper being evaluated on a protocol that
produces no comparable numbers. Each is switchable so the paper's own protocol
stays reproducible.

1. accuracy_mode -- what T_u is in Eq. 1
   -------------------------------------
   Eq. 1 is  f_acc = |R_u n T_u| / |R_u|,  with T_u "the items set accepted by
   user u". The paper reports only hypervolume and spread over the objective
   space and never evaluates on a held-out split, so T_u is never pinned down.

   "relevance" (DEFAULT) -- the per-item accuracy term is the base
       recommender's relevance score, the same matrix every other re-ranker in
       this comparison consumes. No ground truth enters the objective.
   "oracle" -- Eq. 1 taken literally against the held-out set. This makes the
       accuracy objective identical to the Precision@10 it is later scored on,
       so the model optimises the test metric directly. Provided ONLY to
       reproduce the paper's own setup; results from it are not comparable with
       any other model here and must never appear in the main table.

2. Base recommender
   ----------------
   Algorithm 1 line 1 runs ProbS. Here the shared base scores are used instead,
   so MOEA-MIAE re-ranks exactly what OMNI-BAR and the other re-rankers re-rank.
   Using ProbS would confound the base recommender with the re-ranking strategy.

3. Candidate pool
   --------------
   The paper evolves over the full ProbS ranking. A pool cap keeps runtime
   tractable at 400 generations x 3 populations x every evaluation user; the
   pool is the top ``candidate_pool`` items by base relevance.

4. Final selection
   ---------------
   "P_final <- FinalSelection(P_1,gmax)" is not specified. The knee point
   (closest to the ideal point after per-objective min-max normalisation) is
   used, matching how OMNI-BAR picks one operating point off its own front.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ._reranker import BaseScores, RerankerBaseline

_MIAE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "external", "moea_miae"
)


def _load_algorithm():
    """Import the vendored module without permanently touching sys.path."""
    if _MIAE_DIR not in sys.path:
        sys.path.insert(0, _MIAE_DIR)
    import moea_miae as mod
    return mod


class MOEAMIAE(RerankerBaseline):
    """Multi-population evolutionary re-ranker over accuracy and novelty."""

    name = "MOEA-MIAE"

    def __init__(
        self,
        base_scores: Optional[BaseScores] = None,
        n_recommend: int = 30,
        seed: int = 42,
        list_size: int = 10,
        n_solutions: int = 30,
        n_parents: int = 5,
        generations: int = 400,
        theta: float = 0.5,
        eta: float = 1.0,
        alpha: float = 0.5,
        migration_interval: int = 10,
        candidate_pool: int = 200,
        accuracy_mode: str = "relevance",
    ):
        super().__init__(base_scores=base_scores, n_recommend=n_recommend, seed=seed)
        self.list_size = list_size
        self.n_solutions = n_solutions
        self.n_parents = n_parents
        self.generations = generations
        self.theta = theta
        self.eta = eta
        self.alpha = alpha
        self.migration_interval = migration_interval
        self.candidate_pool = candidate_pool
        if accuracy_mode not in ("relevance", "oracle"):
            raise ValueError("accuracy_mode must be 'relevance' or 'oracle'")
        self.accuracy_mode = accuracy_mode
        #: {user_id: (n_solutions, 2) objective values} -- the per-user Pareto
        #: fronts, kept so HV / spread can be computed as the paper reports them.
        self.fronts: Dict[int, np.ndarray] = {}
        self._ground_truth: Optional[Dict[int, set]] = None

    def set_ground_truth(self, ground_truth: Dict[int, set]) -> None:
        """Supply held-out items; required only by ``accuracy_mode='oracle'``."""
        self._ground_truth = ground_truth

    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        mod = _load_algorithm()
        base = self._require_scores()
        V, kept_users, items = self._build_relevance_matrix(
            ratings_df, list(base.user_ids)
        )

        # Eq. 2 needs |U| and each item's rating count, both from TRAIN only.
        n_users_total = int(ratings_df["user_id"].nunique())
        counts = ratings_df.groupby("item_id").size()
        rating_counts = np.array(
            [float(counts.get(int(i), 0)) for i in items], dtype=np.float64
        )
        nov_all = mod.novelty_of_items(n_users_total, rating_counts)

        if self.accuracy_mode == "oracle" and self._ground_truth is None:
            raise RuntimeError(
                "accuracy_mode='oracle' reproduces Eq. 1 against the held-out set "
                "and needs set_ground_truth() first."
            )

        self.allocation, self.fronts = {}, {}
        for row, uid in enumerate(kept_users):
            scores = V[row]
            finite = np.isfinite(scores)
            if finite.sum() <= self.list_size:
                self.allocation[int(uid)] = [
                    int(items[j]) for j in np.argsort(-scores)[: self.n_recommend]
                ]
                continue

            # Candidate pool: top-N unseen items by base relevance (deviation 3).
            pool_n = min(self.candidate_pool, int(finite.sum()))
            pool = np.argsort(-scores)[:pool_n]

            rel = scores[pool]
            if self.accuracy_mode == "oracle":
                truth = self._ground_truth.get(int(uid), set())
                acc_item = np.array(
                    [1.0 if int(items[j]) in truth else 0.0 for j in pool],
                    dtype=np.float64,
                )
                if acc_item.sum() == 0:          # nothing to find: fall back
                    acc_item = _minmax(rel)
            else:
                acc_item = _minmax(rel)

            nov_item = nov_all[pool]

            algo = mod.MOEAMIAE(
                list_size=self.list_size, n_solutions=self.n_solutions,
                n_parents=self.n_parents, generations=self.generations,
                theta=self.theta, eta=self.eta, alpha=self.alpha,
                migration_interval=self.migration_interval,
                seed=self.seed + row,
            )
            pop, F = algo.run(acc_item, nov_item)
            self.fronts[int(uid)] = F

            best = pop[_knee(F)]
            chosen = [int(items[pool[g]]) for g in best]

            # Pad to n_recommend from the pool so every model returns lists of
            # the same length; the evaluator cuts back to each K.
            if len(chosen) < self.n_recommend:
                seen = set(chosen)
                for j in pool:
                    it = int(items[j])
                    if it not in seen:
                        chosen.append(it)
                        seen.add(it)
                        if len(chosen) >= self.n_recommend:
                            break
            self.allocation[int(uid)] = chosen[: self.n_recommend]


def _minmax(x: np.ndarray) -> np.ndarray:
    """Scale to [0, 1]; both objectives must be positive for the HV reference."""
    lo, hi = float(np.min(x)), float(np.max(x))
    return (x - lo) / (hi - lo) if hi > lo else np.full_like(x, 0.5)


def _knee(F: np.ndarray) -> int:
    """Index of the solution closest to the ideal point (deviation 4)."""
    lo, hi = F.min(axis=0), F.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    norm = (F - lo) / span
    return int(np.argmin(np.linalg.norm(norm - 1.0, axis=1)))
