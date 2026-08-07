"""CPFair adapter over the authors' official ``fairness_optimisation`` model.

    repo  : https://github.com/rahmanidashti/CPFairRecSys  ("[Official Codes]")
    paper : Naghiaei, Rahmani & Deldjoo, "CPFair: Personalized Consumer and
            Producer Fairness Re-ranking for Recommender Systems", SIGIR 2022.

The optimiser itself lives unmodified in ``external/cpfair/fair_model.py`` (see
that file for the two documented deviations). It reads its inputs from module
globals, exactly as the original notebook does; this adapter builds those inputs
from the canonical split and assigns them before calling.

Inputs the official model needs, and where they come from here:

    S              relevance of each candidate    <- base NCF scores
    Ahelp          1/log2(rank+2) gain if relevant <- ground truth is NOT used;
                   see the note on Ahelp below
    Ihelp          item-group membership          <- shorthead / longtail by
                                                     training popularity (top 20%)
    U              user-group membership          <- active / inactive users by
                                                     training interaction count
    train_checkins per-user training items         <- from the training split

Note on ``Ahelp``: in the official notebook this encodes *test-set* relevance,
because CPFair is evaluated there in a single offline pass. Using held-out
labels to build a recommendation would leak the evaluation data, so here
``Ahelp`` is built from the **base recommender's own relevance estimate** — the
same information every other model in this comparison is allowed to use. This
keeps the consumer-fairness term meaningful without giving CPFair an unfair
look at the answers.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ._reranker import BaseScores, RerankerBaseline

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CPFAIR_PATH = os.path.join(BASE_DIR, "external", "cpfair", "fair_model.py")


def _load_official():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_official_cpfair", _CPFAIR_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _EvalMethodShim:
    """Stands in for the notebook's Cornac ``eval_method`` (only ``.total_users`` is read)."""

    def __init__(self, total_users: int):
        self.total_users = total_users


class CPFair(RerankerBaseline):
    """CPFair (SIGIR 2022) consumer + producer fairness re-ranking.

    Parameters
    ----------
    fairness_mode : 'N' (no fairness) | 'C' (consumer) | 'P' (producer) |
                    'CP' (both -- the paper's headline configuration)
    uepsilon      : consumer-fairness weight   (official default 0.000005)
    iepsilon      : producer-fairness weight   (official default 0.0000005)
    topk          : candidate list length handed to the optimiser. The LP has
                    ``n_users x topk`` variables, so this bounds the problem size.
    short_head_frac : fraction of items counted as "shorthead" (official: 0.2)
    active_user_frac: fraction of users counted as "active" (official: 0.05)
    """

    name = "CPFair"

    def __init__(
        self,
        fairness_mode: str = "CP",
        uepsilon: float = 0.000005,
        iepsilon: float = 0.0000005,
        topk: int = 50,
        short_head_frac: float = 0.2,
        active_user_frac: float = 0.05,
        base_scores: Optional[BaseScores] = None,
        n_recommend: int = 30,
        seed: int = 42,
    ):
        super().__init__(base_scores=base_scores, n_recommend=n_recommend, seed=seed)
        self.fairness_mode = fairness_mode
        self.uepsilon = uepsilon
        self.iepsilon = iepsilon
        self.topk = max(topk, n_recommend)
        self.short_head_frac = short_head_frac
        self.active_user_frac = active_user_frac

    # ------------------------------------------------------------------
    @staticmethod
    def _item_groups(ratings_df: pd.DataFrame, frac: float) -> set:
        """Shorthead = the most-rated ``frac`` of items in the training split."""
        pop = ratings_df.groupby("item_id").size().sort_values(ascending=False)
        n_head = max(1, int(len(pop) * frac))
        return set(pop.index[:n_head])

    @staticmethod
    def _active_users(ratings_df: pd.DataFrame, frac: float) -> set:
        """Active = the most-interacting ``frac`` of users in the training split."""
        counts = ratings_df.groupby("user_id").size().sort_values(ascending=False)
        n_active = max(1, int(len(counts) * frac))
        return set(counts.index[:n_active])

    # ------------------------------------------------------------------
    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        base = self._require_scores()
        users = list(base.user_ids)

        V, kept_users, items = self._build_relevance_matrix(ratings_df, users)

        # Per-user candidate list: the topk highest-scoring unseen items.
        n_users = len(kept_users)
        topk = min(self.topk, V.shape[1])
        cand_idx = np.argsort(-V, axis=1)[:, :topk]           # (users, topk)
        cand_scores = np.take_along_axis(V, cand_idx, axis=1)

        short_head = self._item_groups(ratings_df, self.short_head_frac)
        active = self._active_users(ratings_df, self.active_user_frac)

        # ---- build the official model's inputs -------------------------
        # S: relevance of each candidate slot
        S = cand_scores.tolist()

        # Ahelp: positional gain, from the base recommender's own relevance
        # estimate (see module docstring -- deliberately NOT the test labels).
        Ahelp = [
            [1.0 / math.log2(rank + 2) for rank in range(topk)]
            for _ in range(n_users)
        ]

        # Ihelp: item-group membership of each candidate slot. Group 0 =
        # shorthead, group 1 = longtail, matching the official ordering where
        # the producer term penalises item_group[0] - item_group[1].
        Ihelp = [
            [
                [1, 0] if int(items[cand_idx[u, j]]) in short_head else [0, 1]
                for j in range(topk)
            ]
            for u in range(n_users)
        ]

        # U: user-group membership. Group 0 = active, group 1 = inactive; the
        # consumer term penalises group_ndcg_v[1] - group_ndcg_v[0].
        U = [[1, 0] if uid in active else [0, 1] for uid in kept_users]

        train_items = ratings_df.groupby("user_id")["item_id"].apply(list).to_dict()
        train_checkins = {
            u: train_items.get(uid, [1]) or [1] for u, uid in enumerate(kept_users)
        }

        mod = _load_official()
        mod.S = S
        mod.Ahelp = Ahelp
        mod.Ihelp = Ihelp
        mod.U = U
        mod.train_checkins = train_checkins
        mod.eval_method = _EvalMethodShim(n_users)
        mod.topk = topk
        mod.no_user_groups = 2
        mod.no_item_groups = 2
        mod.K_RECOMMEND = int(self.n_recommend)

        W, _item_group = mod.fairness_optimisation(
            fairness=self.fairness_mode,
            uepsilon=self.uepsilon,
            iepsilon=self.iepsilon,
        )

        # ---- read the solution back ------------------------------------
        # W[i][j] is the (continuous, in [0,1]) selection weight of candidate j
        # for user i. The official evaluation treats the highest-weight slots as
        # the recommendation, so slots are ranked by weight then by relevance.
        self.allocation = {}
        for u, uid in enumerate(kept_users):
            weights = []
            for j in range(topk):
                var = W[u][j]
                w = getattr(var, "x", None)
                weights.append(0.0 if w is None else float(w))
            order = sorted(
                range(topk),
                key=lambda j: (weights[j], cand_scores[u, j]),
                reverse=True,
            )
            self.allocation[int(uid)] = [
                int(items[cand_idx[u, j]]) for j in order[: self.n_recommend]
            ]
