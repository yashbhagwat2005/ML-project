"""Shared plumbing for the re-ranking baselines (FairRec, FairRecPlus, CPFair).

All three take an existing recommender's relevance scores and re-rank them for
two-sided fairness; none of them learns a model of its own. They are therefore
given the **same NCF scores OMNI-BAR re-ranks**, so the only difference between
OMNI-BAR and these baselines is the re-ranking strategy itself.

The score matrix is supplied by ``main.py`` (which already holds ``R_hat``) and
threaded through ``compare_models.run_full_comparison`` as ``base_scores``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .base_recommender import BaseRecommender


class BaseScores:
    """The base recommender's relevance matrix in id-space.

    Parameters
    ----------
    scores    : (n_users, n_items) float array of relevance scores
    user_ids  : row order -- user_ids[i] is the user of row i
    item_ids  : column order -- item_ids[j] is the item of column j
    """

    def __init__(self, scores: np.ndarray, user_ids: Sequence[int], item_ids: Sequence[int]):
        self.scores = np.asarray(scores, dtype=np.float64)
        self.user_ids = [int(u) for u in user_ids]
        self.item_ids = [int(i) for i in item_ids]
        self.user_pos = {u: i for i, u in enumerate(self.user_ids)}
        self.item_pos = {it: j for j, it in enumerate(self.item_ids)}
        if self.scores.shape != (len(self.user_ids), len(self.item_ids)):
            raise ValueError(
                f"base score matrix {self.scores.shape} does not match "
                f"{len(self.user_ids)} users x {len(self.item_ids)} items"
            )


class RerankerBaseline(BaseRecommender):
    """Base class for re-rankers that allocate all users' lists in one pass.

    The official algorithms are global: they take the whole relevance matrix and
    return an allocation for every user at once. ``fit()`` therefore runs the
    allocation and stores it; ``recommend()`` is a lookup.
    """

    name = "RerankerBaseline"

    def __init__(
        self,
        base_scores: Optional[BaseScores] = None,
        n_recommend: int = 30,
        seed: int = 42,
    ):
        self.base_scores = base_scores
        self.n_recommend = n_recommend
        self.seed = seed
        self.allocation: Dict[int, List[int]] = {}
        self._eval_users: List[int] = []
        self._items: List[int] = []

    # ------------------------------------------------------------------
    def set_base_scores(self, base_scores: BaseScores) -> None:
        self.base_scores = base_scores

    def _require_scores(self) -> BaseScores:
        if self.base_scores is None:
            raise RuntimeError(
                f"{self.name} is a re-ranker and needs the base recommender's scores. "
                "Pass base_scores=... (main.py supplies these from R_hat)."
            )
        return self.base_scores

    # ------------------------------------------------------------------
    def _build_relevance_matrix(
        self,
        ratings_df: pd.DataFrame,
        users: Sequence[int],
        mask_history: bool = True,
    ) -> Tuple[np.ndarray, List[int], List[int]]:
        """Slice the base scores down to ``users`` x all items.

        Training history is masked to -inf so the official algorithms -- which
        have no notion of "already seen" -- never allocate a seen item. This
        matches the candidate generation every other model in the comparison
        uses (full catalog minus that user's training history).
        """
        base = self._require_scores()
        items = list(base.item_ids)
        rows = [base.user_pos[u] for u in users if u in base.user_pos]
        kept_users = [u for u in users if u in base.user_pos]
        V = base.scores[rows, :].copy()

        if mask_history:
            hist: Dict[int, List[int]] = (
                ratings_df.groupby("user_id")["item_id"].apply(list).to_dict()
            )
            for r, u in enumerate(kept_users):
                seen = hist.get(u, [])
                cols = [base.item_pos[i] for i in seen if i in base.item_pos]
                if cols:
                    V[r, cols] = -np.inf

        return V, kept_users, items

    # ------------------------------------------------------------------
    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude: Optional[Set[int]] = None,
    ) -> Tuple[List[int], List[float]]:
        exclude = exclude or set()
        base = self._require_scores()
        items = self.allocation.get(int(user_id), [])
        items = [i for i in items if i not in exclude][:n]

        row = base.user_pos.get(int(user_id))
        if row is None:
            return items, [0.0] * len(items)
        scores = [
            float(base.scores[row, base.item_pos[i]]) if i in base.item_pos else 0.0
            for i in items
        ]
        return items, scores
