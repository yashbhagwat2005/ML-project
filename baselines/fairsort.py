"""FairSort adapter over the authors' official offline implementation.

    repo  : https://github.com/WuGL-CS/FairSort  (branch ``main``, commit e928d6a)
    paper : "FairSort: Learning to Fair Rank for Personalized Recommendations in
            Two-Sided Platforms", IEEE TKDE, 2024.

FairSort re-ranks each user's list to trade off user-side fairness,
provider-side fairness and utility, subject to an **NDCG lower bound** -- it
binary-searches the fairness strength per user so accuracy never falls below
that floor.

The vendored ``external/fairsort/FairSort_Offline.py`` and ``FairSort_Utils.py``
are the authors' files with two documented deviations (see the DEVIATION blocks
in the source):

  A. ``provider_quality`` was loaded from a pickle shipped only for the authors'
     own datasets. The loop that computes it -- the authors' own code, commented
     out directly above the load -- is restored instead.
  B. ``FairSortForTheWhole`` returns only aggregate statistics, discarding the
     per-user lists it produces. It now also collects them so they can be read.

Because the official module does a flat ``import FairSort_Utils as Utils``, its
directory must be on ``sys.path`` before loading -- handled in ``_load_official``.
"""

from __future__ import annotations

import io
import os
import sys
from contextlib import redirect_stdout
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ._reranker import BaseScores, RerankerBaseline

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_FAIRSORT_DIR = os.path.join(BASE_DIR, "external", "fairsort")

#: Column name used for the provider mapping DataFrame the official code expects.
_PROVIDER_COL = "provider"


def _load_official():
    """Import the vendored FairSort module (needs its directory on sys.path)."""
    import importlib.util

    if _FAIRSORT_DIR not in sys.path:
        sys.path.insert(0, _FAIRSORT_DIR)

    path = os.path.join(_FAIRSORT_DIR, "FairSort_Offline.py")
    spec = importlib.util.spec_from_file_location("_official_fairsort", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class FairSort(RerankerBaseline):
    """FairSort (TKDE 2024) two-sided fair re-ranking with an NDCG floor.

    Parameters
    ----------
    lam             : upper bound of the fairness-strength binary search (the
                      official ``λ``)
    ndcg_low_bound  : accuracy floor -- re-ranking never pushes a user's NDCG
                      below this fraction of their unfair-ranking NDCG
    ratio           : fraction of the candidate list that may be re-ranked [0,1]
    gap             : binary-search precision for λ
    fair_regulation : 0 = provider exposure proportional to accumulated *value*;
                      1 = proportional to provider *item count*
    force           : differentiation strength of the fairness demand (>= 1)
    topk            : candidate list length handed to the algorithm. The official
                      code re-ranks within ``ratio`` of this list.
    provider_mode   : "item" (identity, matches the evaluator) or "genre"
    """

    name = "FairSort"

    def __init__(
        self,
        lam: float = 1.0,
        ndcg_low_bound: float = 0.9,
        ratio: float = 1.0,
        gap: float = 0.01,
        fair_regulation: int = 1,
        force: float = 1.0,
        topk: int = 100,
        provider_mode: str = "item",
        base_scores: Optional[BaseScores] = None,
        n_recommend: int = 30,
        seed: int = 42,
    ):
        super().__init__(base_scores=base_scores, n_recommend=n_recommend, seed=seed)
        self.lam = lam
        self.ndcg_low_bound = ndcg_low_bound
        self.ratio = ratio
        self.gap = gap
        self.fair_regulation = fair_regulation
        self.force = force
        self.topk = max(topk, n_recommend)
        self.provider_mode = provider_mode

    # ------------------------------------------------------------------
    def _provider_series(self, items: List[int], items_df: pd.DataFrame) -> pd.DataFrame:
        """Build the item -> provider table the official code groups on.

        Indexed positionally (0..n_candidates-1) because the official code does
        ``item_ProducerList[producerClassName][item_temp]`` where ``item_temp``
        is a position within the score matrix, not a real item id.
        """
        if self.provider_mode == "genre":
            genre_col = next(
                (c for c in ("genres", "genre", "Genres") if c in items_df.columns), None
            )
            lookup: Dict[int, str] = {}
            if genre_col is not None:
                for _, row in items_df.iterrows():
                    raw = row[genre_col]
                    if isinstance(raw, list):
                        g = raw[0] if raw else "unknown"
                    elif isinstance(raw, str):
                        parts = [p.strip() for p in raw.replace("|", ",").split(",") if p.strip()]
                        g = parts[0] if parts else "unknown"
                    else:
                        g = "unknown"
                    lookup[int(row["item_id"])] = g
            providers = [lookup.get(int(i), "unknown") for i in items]
        else:  # identity: each item is its own provider
            providers = [str(int(i)) for i in items]

        return pd.DataFrame({_PROVIDER_COL: providers})

    # ------------------------------------------------------------------
    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        base = self._require_scores()
        V, kept_users, items = self._build_relevance_matrix(
            ratings_df, list(base.user_ids)
        )

        # FairSort accumulates NDCG from raw scores, so a -inf history mask would
        # poison the arithmetic. Floor masked entries below every real score.
        finite = V[np.isfinite(V)]
        floor = (finite.min() - 1.0) if finite.size else 0.0
        V = np.where(np.isfinite(V), V, floor)

        # Restrict to a per-user candidate list; the official code's provider
        # bookkeeping is O(providers) per slot, so the full catalog is wasteful.
        topk = min(self.topk, V.shape[1])
        cand_idx = np.argsort(-V, axis=1)[:, :topk]

        # The official code indexes score/sorted_score by *position*, and expects
        # one shared item space. Build a per-user score row over the union of
        # candidates so positions are consistent across users.
        union = sorted({int(j) for row in cand_idx for j in row})
        pos_of = {j: p for p, j in enumerate(union)}
        cand_items = [int(items[j]) for j in union]

        score = V[:, union]                                  # (users, |union|)
        sorted_score = np.argsort(-score, axis=1).tolist()    # positions, best first
        score = score.tolist()

        item_producer = self._provider_series(cand_items, items_df)
        mod = _load_official()

        # The official driver prints per-user progress; silence it but keep the
        # final summary out of the way of our own logging.
        buf = io.StringIO()
        cwd = os.getcwd()
        try:
            os.chdir(_FAIRSORT_DIR)   # its helpers use paths relative to cwd
            with redirect_stdout(buf):
                mod.FairSortForTheWhole(
                    list(range(len(kept_users))),   # userList (positional)
                    self.lam,
                    score,
                    sorted_score,
                    self.ratio,
                    int(self.n_recommend),
                    self.ndcg_low_bound,
                    self.gap,
                    item_producer,
                    _PROVIDER_COL,
                    self.fair_regulation,
                    self.force,
                    "omnibar",                          # dataSetName (unused after DEVIATION A)
                )
            ranked = dict(mod._fairsort_rerank_lists)   # DEVIATION B
        finally:
            os.chdir(cwd)

        seen = ratings_df.groupby("user_id")["item_id"].apply(set).to_dict()
        self.allocation = {}
        for u, uid in enumerate(kept_users):
            positions = ranked.get(u, sorted_score[u][: self.n_recommend])
            lst = [cand_items[p] for p in positions]
            self.allocation[int(uid)] = [
                i for i in lst if i not in seen.get(int(uid), set())
            ]
