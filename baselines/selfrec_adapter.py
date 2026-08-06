"""
Adapter between the vendored SELFRec models (``external/selfrec``) and this
project's :class:`BaseRecommender` contract.

The official SELFRec models are driven by a config object and an ``Interaction``
dataset built from ``[user_id, item_id, weight]`` triples. This adapter builds
both in memory from the canonical ``train_df`` used by every other model in the
comparison, runs the model's own unmodified ``train()``, then scores the full
item catalog from the learned embeddings.

Model selection
---------------
SELFRec's ``train()`` calls ``fast_evaluation()``, which picks the best epoch by
scoring against whatever was passed in as its *test* set. To keep the held-out
evaluation data genuinely unseen, this adapter passes a **validation slice
carved out of the training interactions** instead — the same approach
``data_loader.set_canonical_split`` already uses for the NCF model. The official
code is unchanged; only the data handed to it differs.
"""

from __future__ import annotations

import os
import random
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch

from ._official import official_imports
from .base_recommender import BaseRecommender

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SELFREC_DIR = os.path.join(BASE_DIR, "external", "selfrec")


class SelfRecConf(dict):
    """Minimal stand-in for SELFRec's ``ModelConf`` (a dict plus ``contain``)."""

    def contain(self, key) -> bool:
        return key in self

    @property
    def config(self) -> dict:
        return self


def _seed_everything(seed: int) -> None:
    """Seed every RNG the SELFRec code paths draw from.

    ``util.sampler`` uses ``random`` for negative sampling and ``data.augmentor``
    uses ``random.sample`` for SGL's edge dropout, so the stdlib RNG matters as
    much as torch's.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class SelfRecAdapter(BaseRecommender):
    """Base adapter; subclasses supply the model class and its config section.

    Parameters
    ----------
    model_key     : SELFRec config section name (e.g. ``"LightGCN"``)
    model_params  : model-specific hyperparameters for that section
    emb_size, max_epoch, batch_size, lr, reg : shared SELFRec training settings
    val_frac      : fraction of training interactions held out for the official
                    code's best-epoch selection
    """

    #: set by subclasses
    name: str = "SelfRecAdapter"
    model_key: str = ""

    def __init__(
        self,
        model_params: Optional[dict] = None,
        emb_size: int = 64,
        max_epoch: int = 30,
        batch_size: int = 2048,
        lr: float = 0.001,
        reg: float = 0.0001,
        val_frac: float = 0.1,
        n_recommend: int = 30,
        seed: int = 42,
    ):
        self.model_params = dict(model_params or {})
        self.emb_size = emb_size
        self.max_epoch = max_epoch
        self.batch_size = batch_size
        self.lr = lr
        self.reg = reg
        self.val_frac = val_frac
        self.n_recommend = n_recommend
        self.seed = seed

        self.model = None
        self.user_emb: Optional[np.ndarray] = None
        self.item_emb: Optional[np.ndarray] = None
        self.selfrec_user_index: Dict[str, int] = {}
        self.selfrec_item_index: Dict[str, int] = {}
        self.idx_to_item_id: Dict[int, int] = {}

    # ------------------------------------------------------------------
    def _build_model(self, conf: SelfRecConf, training_set: list, test_set: list):
        """Instantiate the official model.

        Subclasses implement this and must do their ``from model.graph...``
        import inside a :func:`official_imports` block.
        """
        raise NotImplementedError

    def _build_conf(self) -> SelfRecConf:
        return SelfRecConf({
            "model": {"name": self.model_key, "type": "graph"},
            "item.ranking.topN": [self.n_recommend],
            "embedding.size": self.emb_size,
            "max.epoch": self.max_epoch,
            "batch.size": self.batch_size,
            "learning.rate": self.lr,
            "reg.lambda": self.reg,
            "output": os.path.join(BASE_DIR, "results", "selfrec_output") + os.sep,
            "training.set": "<in-memory>",
            "test.set": "<in-memory>",
            self.model_key: self.model_params,
        })

    @staticmethod
    def _to_triples(df: pd.DataFrame) -> list:
        """SELFRec expects ``[user_id_str, item_id_str, weight]`` rows."""
        return [
            [str(u), str(i), 1.0]
            for u, i in zip(df["user_id"].to_numpy(), df["item_id"].to_numpy())
        ]

    def _split_train_val(self, ratings_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Carve a validation slice out of the training interactions."""
        if self.val_frac <= 0:
            return ratings_df, ratings_df
        shuffled = ratings_df.sample(frac=1.0, random_state=self.seed)
        n_val = max(1, int(len(shuffled) * self.val_frac))
        return shuffled.iloc[n_val:].reset_index(drop=True), shuffled.iloc[:n_val].reset_index(drop=True)

    # ------------------------------------------------------------------
    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        _seed_everything(self.seed)

        train_part, val_part = self._split_train_val(ratings_df)
        training_set = self._to_triples(train_part)
        test_set = self._to_triples(val_part)

        conf = self._build_conf()
        self.model = self._build_model(conf, training_set, test_set)

        # Every SELFRec train() ends with `self.user_emb = self.best_user_emb`,
        # but best_* is only assigned inside fast_evaluation(). SGL skips that
        # for its first 5 epochs, so a short run would end on AttributeError.
        # Priming via the model's own save() guarantees the attribute exists;
        # fast_evaluation overwrites it as soon as it runs.
        self.model.save()

        # The official training loop, unmodified.
        self.model.train()

        data = self.model.data
        self.selfrec_user_index = dict(data.user)
        self.selfrec_item_index = dict(data.item)
        self.idx_to_item_id = {idx: int(name) for name, idx in data.item.items()}

        user_emb, item_emb = self.model.user_emb, self.model.item_emb
        self.user_emb = user_emb.detach().cpu().numpy()
        self.item_emb = item_emb.detach().cpu().numpy()

    # ------------------------------------------------------------------
    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude: Optional[Set[int]] = None,
    ) -> Tuple[List[int], List[float]]:
        exclude = exclude or set()
        key = str(user_id)
        if self.user_emb is None or key not in self.selfrec_user_index:
            return [], []

        scores = self.item_emb @ self.user_emb[self.selfrec_user_index[key]]

        # Score the full catalog, then drop the user's training history — the
        # same candidate generation every other model in the comparison uses.
        excluded_idx = [
            self.selfrec_item_index[str(i)]
            for i in exclude
            if str(i) in self.selfrec_item_index
        ]
        if excluded_idx:
            scores = scores.copy()
            scores[excluded_idx] = -np.inf

        n = min(n, len(scores))
        top_idx = np.argpartition(-scores, n - 1)[:n] if n < len(scores) else np.arange(len(scores))
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        items, out_scores = [], []
        for idx in top_idx:
            if not np.isfinite(scores[idx]):
                continue
            items.append(self.idx_to_item_id[int(idx)])
            out_scores.append(float(scores[idx]))
        return items, out_scores
