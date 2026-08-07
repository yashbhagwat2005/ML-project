"""P-MMF adapter over the authors' official implementation.

    repo  : https://github.com/XuChen0427/P-MMF  (branch ``master``, commit a388583)
    paper : Xu, Chen, Xu, Shen, Zhang, Wang & Dong, "P-MMF: Provider Max-min
            Fairness Re-ranking in Recommender System", WWW 2023.

P-MMF treats recommendation slots as a resource allocated across providers and
maximises the *worst-off* provider's exposure (Rawlsian max-min fairness),
solving the dual with momentum gradient descent.

The vendored ``external/pmmf/p_mmf.py`` keeps the authors' ``CPU_layer`` and
``compute_next_dual`` untouched; see that file for the documented deviations
(the NumPy-2 alias fixes, the optional GPU import, and ``pmmf_allocate`` --
the allocation loop lifted verbatim out of ``P_MMF_CPU``, which was welded to
their Yelp file I/O).

Provider granularity
--------------------
``provider_mode`` controls what counts as a "provider":

  ``item``  (default) -- each item is its own provider. This matches
            ``Evaluator.providers_of_item`` in ``evaluation/evaluator.py``, so
            the reported ProviderGini / ProviderReach / exposure metrics measure
            exactly what P-MMF optimised.
  ``genre`` -- items are grouped by primary genre (~19 providers on MovieLens).

The choice matters for runtime, not just semantics. ``CPU_layer`` builds a
quadratic program with one constraint per provider and solves it once per user,
so cost grows steeply with the provider count. Measured on this machine:

    providers=50    ~0.10 s/user
    providers=200   ~0.31 s/user
    providers=1682  ~54    s/user   <- ML-100K catalog under provider_mode="item"

P-MMF was designed for datasets where providers are businesses/sellers and are
far fewer than items. Under ``provider_mode="item"`` on ML-100K it costs roughly
4.5 h for 300 users. Use ``genre`` if that is prohibitive, and say which mode
was used when reporting results.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ._reranker import BaseScores, RerankerBaseline

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PMMF_PATH = os.path.join(BASE_DIR, "external", "pmmf", "p_mmf.py")


def _load_official():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_official_pmmf", _PMMF_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class PMMF(RerankerBaseline):
    """P-MMF (WWW 2023) provider max-min fairness re-ranking.

    Parameters
    ----------
    lambd         : max-min fairness regulariser strength
    eta           : base learning rate for the dual update (official default 1e-3)
    alpha         : momentum coefficient (official default 0.1)
    batch_size    : users per allocation batch (the official ``--Time``, default
                    256). Provider budgets ``B_t`` are shared within a batch and
                    reset between batches, so this controls how globally the
                    fairness constraint binds.
    provider_mode : "item" (identity, matches the evaluator) or "genre"
    """

    name = "P-MMF"

    def __init__(
        self,
        lambd: float = 1.0,
        eta: float = 1e-3,
        alpha: float = 0.1,
        batch_size: int = 256,
        provider_mode: str = "item",
        base_scores: Optional[BaseScores] = None,
        n_recommend: int = 30,
        seed: int = 42,
    ):
        super().__init__(base_scores=base_scores, n_recommend=n_recommend, seed=seed)
        self.lambd = lambd
        self.eta = eta
        self.alpha = alpha
        self.batch_size = batch_size
        self.provider_mode = provider_mode

    # ------------------------------------------------------------------
    def _provider_matrix(
        self, items: List[int], items_df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build the (n_items, n_providers) indicator ``A`` and capacity share ``rho``.

        ``rho`` follows the official formula in ``P_MMF_CPU``:
            rho = (1 + 1/num_providers) * providerLen / sum(providerLen)
        where ``providerLen`` is the number of items each provider supplies.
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
            names = sorted({lookup.get(i, "unknown") for i in items})
            pid = {n: j for j, n in enumerate(names)}
            item_pid = [pid[lookup.get(i, "unknown")] for i in items]
            n_prov = len(names)
        else:  # "item" -- identity, matching Evaluator.providers_of_item
            item_pid = list(range(len(items)))
            n_prov = len(items)

        A = np.zeros((len(items), n_prov), dtype=np.float64)
        A[np.arange(len(items)), item_pid] = 1.0

        provider_len = A.sum(axis=0)
        rho = (1.0 + 1.0 / n_prov) * provider_len / provider_len.sum()
        return A, rho

    # ------------------------------------------------------------------
    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        base = self._require_scores()
        V, kept_users, items = self._build_relevance_matrix(
            ratings_df, list(base.user_ids)
        )

        # The official code masks unavailable providers by ADDING -10000 to the
        # scores, so a -inf history mask would propagate NaN through the argsort.
        # Use a finite floor strictly below every real score instead.
        finite = V[np.isfinite(V)]
        floor = (finite.min() - 1.0) if finite.size else 0.0
        V = np.where(np.isfinite(V), V, floor)

        A, rho = self._provider_matrix(items, items_df)
        mod = _load_official()

        np.random.seed(self.seed)
        allocation: Dict[int, List[int]] = {}
        n_users = len(kept_users)
        step = max(1, min(self.batch_size, n_users))

        # Provider budgets are per-batch in the official code (B_t = T*K*rho and
        # depletes within the batch), so users are processed in batches of `step`.
        for start in range(0, n_users, step):
            end = min(start + step, n_users)
            result_x = mod.pmmf_allocate(
                V[start:end],
                A,
                rho,
                K=int(self.n_recommend),
                eta=self.eta,
                alpha=self.alpha,
                lambd=self.lambd,
            )
            for offset, ranked in enumerate(result_x):
                uid = int(kept_users[start + offset])
                allocation[uid] = [int(items[j]) for j in ranked]

        # Drop anything the availability mask let through that the user has seen.
        seen = ratings_df.groupby("user_id")["item_id"].apply(set).to_dict()
        self.allocation = {
            uid: [i for i in lst if i not in seen.get(uid, set())]
            for uid, lst in allocation.items()
        }
