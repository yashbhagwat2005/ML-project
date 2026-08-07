"""Pure NCF — the un-re-ranked base recommender, used as the reference row.

Every other model in this comparison (MSRS included) re-ranks the NCF relevance
scores. Pure NCF is those scores taken straight: the top-N highest-scoring items
the user has not already seen, with no fairness, diversity or novelty treatment
applied at all.

It is the single most informative row in the table, because it is the control:

  * Any re-ranker that matches Pure NCF is not doing anything. This is how the
    default-parameter no-ops in CPFair / P-MMF / FairSort were detected -- they
    reproduced this row to four decimal places.
  * It is the accuracy ceiling for a pure re-ranker on this candidate set, so
    every fairness gain elsewhere in the table is legible as a trade against it.

This is not a baseline "method" and should be labelled in the paper as a
reference/control, not as a competing approach.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ._reranker import BaseScores, RerankerBaseline


class PureNCF(RerankerBaseline):
    """Top-N by base relevance score, excluding each user's training history."""

    name = "Pure NCF"

    def __init__(
        self,
        base_scores: Optional[BaseScores] = None,
        n_recommend: int = 30,
        seed: int = 42,
    ):
        super().__init__(base_scores=base_scores, n_recommend=n_recommend, seed=seed)

    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        base = self._require_scores()
        V, kept_users, items = self._build_relevance_matrix(
            ratings_df, list(base.user_ids)
        )
        # History is already masked to -inf by _build_relevance_matrix, so a
        # plain descending argsort never returns a seen item.
        top = np.argsort(-V, axis=1)[:, : self.n_recommend]
        self.allocation = {
            int(uid): [int(items[j]) for j in top[u]]
            for u, uid in enumerate(kept_users)
        }
