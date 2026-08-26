"""PMOEA baseline adapter.

    Cui, Ou, Fu, Wen, Lu. "A novel multi-objective evolutionary algorithm for
    recommendation systems." J. Parallel Distrib. Comput. 103 (2017) 53-63.

Wraps ``external/pmoea/pmoea.py``, a REIMPLEMENTATION FROM THE PAPER -- no
official code release exists. Cite it as reimplemented.

Fits this framework more cleanly than MOEA-MIAE does:

  * Its accuracy objective (Eq. 10) is the mean EVALUATED rating over the list,
    so no ground truth enters the search. There is no leakage question and
    therefore no oracle/relevance switch.
  * The paper already runs PMOEA as a re-ranking layer over a base recommender
    (PMOEA + ProbS, PMOEA + CF_User, PMOEA + CF_Item), so supplying the shared
    base scores is the paper's own design rather than a deviation.
  * It reports precision / diversity / novelty on a held-out test set, which is
    the same kind of measurement this repo makes.

Deviations, all documented:

1. Base recommender -- the paper pairs PMOEA with ProbS or CF; here it re-ranks
   the same base scores every other re-ranker in this comparison consumes, so
   the only difference between models stays the re-ranking strategy.
2. Candidate pool -- the paper searches the full item space per user. A pool cap
   keeps a 500-generation run over all users tractable; the pool is the top
   ``candidate_pool`` unseen items by base relevance, rating-sorted (which the
   algorithm's initialisation relies on).
3. Topics -- MovieLens genres are the "topics" of Eq. 11-14, and N_t is the
   number of distinct genres (the paper notes "at least 19 categories" for
   ML-100K).
4. Final selection -- the paper outputs the whole Pareto set. The knee point
   (closest to the ideal after per-objective min-max) is taken, matching how
   OMNI-BAR picks a single operating point.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ._reranker import BaseScores, RerankerBaseline

_PMOEA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "external", "pmoea"
)


def _load_algorithm():
    if _PMOEA_DIR not in sys.path:
        sys.path.insert(0, _PMOEA_DIR)
    import pmoea as mod
    return mod


class PMOEA(RerankerBaseline):
    """Probabilistic MOEA balancing predicted rating against topic diversity."""

    name = "PMOEA"

    def __init__(
        self,
        base_scores: Optional[BaseScores] = None,
        n_recommend: int = 30,
        seed: int = 42,
        list_size: int = 10,
        n_solutions: int = 100,
        n_parents: int = 5,
        p_mutation: float = 0.5,
        generations: int = 500,
        candidate_pool: int = 200,
    ):
        super().__init__(base_scores=base_scores, n_recommend=n_recommend, seed=seed)
        self.list_size = list_size
        self.n_solutions = n_solutions
        self.n_parents = n_parents
        self.p_mutation = p_mutation
        self.generations = generations
        self.candidate_pool = candidate_pool
        #: (n_solutions, 2) objectives of the final population -- one global
        #: front, since PMOEA optimises every user simultaneously.
        self.front: Optional[np.ndarray] = None

    @staticmethod
    def _topic_matrix(items_df: pd.DataFrame, items: List[int]):
        """0/1 item-by-genre matrix; genres are the paper's "topics"."""
        col = next((c for c in ("genres", "genre", "Genres", "Genre")
                    if c in items_df.columns), None)
        by_item: Dict[int, List[str]] = {}
        if col is not None:
            for _, row in items_df.iterrows():
                iid = int(row["item_id"]) if "item_id" in row.index else int(row.name)
                raw = row[col]
                if isinstance(raw, list):
                    g = raw
                elif isinstance(raw, str):
                    g = [x.strip() for x in raw.replace("|", ",").split(",") if x.strip()]
                else:
                    g = []
                by_item[iid] = g
        topics = sorted({g for gs in by_item.values() for g in gs})
        pos = {g: j for j, g in enumerate(topics)}
        M = np.zeros((len(items), max(len(topics), 1)), dtype=np.float32)
        for r, it in enumerate(items):
            for g in by_item.get(int(it), []):
                M[r, pos[g]] = 1.0
        return M, len(topics)

    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        mod = _load_algorithm()
        base = self._require_scores()
        V, kept_users, items = self._build_relevance_matrix(
            ratings_df, list(base.user_ids)
        )
        topic_mat, n_topic_kinds = self._topic_matrix(items_df, list(items))

        # Per-user candidate pools, rating-sorted (initialisation takes the
        # first L as "top-L by evaluated rating").
        pools, usable = [], []
        fallback: Dict[int, List[int]] = {}
        for row, uid in enumerate(kept_users):
            scores = V[row]
            finite = int(np.isfinite(scores).sum())
            if finite <= self.list_size:
                fallback[int(uid)] = [
                    int(items[j]) for j in np.argsort(-scores)[: self.n_recommend]
                ]
                continue
            pools.append(np.argsort(-scores)[: min(self.candidate_pool, finite)])
            usable.append((row, int(uid)))

        self.allocation = dict(fallback)
        if not usable:
            return

        pool_idx = np.vstack(pools)                          # (n_users, pool)
        rows = np.array([r for r, _ in usable])
        pool_ratings = V[rows[:, None], pool_idx].astype(np.float64)
        # Eq. 10 sums raw predicted ratings; -inf never survives the pool cut,
        # but guard anyway so one bad entry cannot poison the objective.
        pool_ratings = np.where(np.isfinite(pool_ratings), pool_ratings, 0.0)
        pool_topics = topic_mat[pool_idx]                    # (n_users, pool, T)

        algo = mod.PMOEA(
            list_size=self.list_size, n_solutions=self.n_solutions,
            n_parents=self.n_parents, p_mutation=self.p_mutation,
            generations=self.generations, seed=self.seed,
        )
        pop, F = algo.run(pool_ratings, pool_topics, n_topic_kinds)
        self.front = F

        best = pop[_knee(F)]                                 # (n_users, L)
        for k, (row, uid) in enumerate(usable):
            chosen = [int(items[pool_idx[k, g]]) for g in best[k]]
            if len(chosen) < self.n_recommend:               # pad from the pool
                seen = set(chosen)
                for g in pool_idx[k]:
                    it = int(items[g])
                    if it not in seen:
                        chosen.append(it)
                        seen.add(it)
                        if len(chosen) >= self.n_recommend:
                            break
            self.allocation[uid] = chosen[: self.n_recommend]


def _knee(F: np.ndarray) -> int:
    """Solution closest to the ideal point after per-objective min-max."""
    lo, hi = F.min(axis=0), F.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    return int(np.argmin(np.linalg.norm((F - lo) / span - 1.0, axis=1)))
