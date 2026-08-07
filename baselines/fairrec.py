"""FairRec / FairRec+ adapters over the authors' official implementation.

    repo  : https://github.com/gourabkumarpatro/FairRec  (commit 1d14c80)
    paper : Patro, Biswas, Ganguly, Gummadi & Chakraborty,
            "FairRec: Two-Sided Fairness for Personalized Recommendations in
            Two-Sided Platforms", The Web Conference (WWW) 2020.

The vendored ``external/fairrec/FairRec.py`` and ``FairRecPlus.py`` are used
unmodified. Both expose ``FairRec(U, P, k, V, alpha)`` / ``FairRecPlus(...)``
which allocate every customer's list in a single pass, so ``fit()`` runs the
allocation and ``recommend()`` is a lookup.

Note on the official code's scoping: ``FairRec()`` and ``FairRecPlus()`` read
``m`` (number of customers) and ``n`` (number of producers) from module-level
globals that the original ``__main__`` block assigns. Rather than edit the
vendored files, the adapter assigns those same globals before calling -- the
official behaviour, preserved exactly.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import numpy as np
import pandas as pd

from ._reranker import BaseScores, RerankerBaseline

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_FAIRREC_DIR = os.path.join(BASE_DIR, "external", "fairrec")


def _load_official(module_name: str):
    """Import the vendored official module by file path."""
    import importlib.util

    path = os.path.join(_FAIRREC_DIR, f"{module_name}.py")
    spec = importlib.util.spec_from_file_location(f"_official_{module_name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FairRecFamily(RerankerBaseline):
    """Shared driver for FairRec and FairRecPlus.

    Parameters
    ----------
    alpha : producer-side guarantee -- each producer is guaranteed alpha x MMS
            exposure. The paper's and repo's example value is 0.5.
    """

    official_module: str = "FairRec"
    official_func: str = "FairRec"

    def __init__(
        self,
        alpha: float = 0.5,
        base_scores: Optional[BaseScores] = None,
        n_recommend: int = 30,
        seed: int = 42,
    ):
        super().__init__(base_scores=base_scores, n_recommend=n_recommend, seed=seed)
        self.alpha = alpha

    # ------------------------------------------------------------------
    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        base = self._require_scores()
        users = list(base.user_ids)

        V, kept_users, items = self._build_relevance_matrix(ratings_df, users)

        # The official algorithm maximises relevance, so masked (already-seen)
        # entries must be finite-but-worst rather than -inf: its argmax over
        # `(Z[p]>0)*(p in F[u])*V[u,p]` multiplies by 0/1 masks, and -inf * 0
        # is NaN. A value strictly below every real score is equivalent.
        finite = V[np.isfinite(V)]
        floor = (finite.min() - 1.0) if finite.size else 0.0
        V = np.where(np.isfinite(V), V, floor)

        mod = _load_official(self.official_module)
        # The official code reads these from module scope (set in its __main__).
        mod.m = V.shape[0]
        mod.n = V.shape[1]

        func = getattr(mod, self.official_func)
        np.random.seed(self.seed)
        allocation = func(
            list(range(V.shape[0])),      # U: customer indices
            list(range(V.shape[1])),      # P: producer indices
            int(self.n_recommend),        # k: recommendation size
            V,                            # V: relevance matrix
            float(self.alpha),            # alpha: producer guarantee
        )

        # Map the official code's positional indices back to real ids, and drop
        # any masked (already-seen) item the second phase may have back-filled.
        seen = ratings_df.groupby("user_id")["item_id"].apply(set).to_dict()
        self.allocation = {}
        for row, uid in enumerate(kept_users):
            user_seen = seen.get(uid, set())
            self.allocation[int(uid)] = [
                int(items[p]) for p in allocation.get(row, [])
                if int(items[p]) not in user_seen
            ]


class FairRec(_FairRecFamily):
    """FairRec (WWW 2020) -- greedy round-robin with a producer exposure guarantee."""

    name = "FairRec"
    official_module = "FairRec"
    official_func = "FairRec"


class FairRecPlus(_FairRecFamily):
    """FairRec+ (WWW 2020) -- FairRec with envy-cycle removal for customer fairness."""

    name = "FairRec+"
    official_module = "FairRecPlus"
    official_func = "FairRecPlus"
