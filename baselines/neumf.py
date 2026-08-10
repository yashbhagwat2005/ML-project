"""
NeuMF (NCF) baseline.

Paper : Neural Collaborative Filtering (WWW'17) — https://arxiv.org/abs/1708.05031
Code  : this repository's own ``ncf_model.NeuMF`` — the paper's GMF + MLP fusion
        architecture. The authors' repository
        (hexiangnan/neural_collaborative_filtering) is Theano + Keras 1.x and
        cannot be installed on this Python version; see ``external/README.md``.

Trained here as a standalone baseline on the shared id-space split, using the
paper's point-wise objective: binary cross-entropy over observed interactions
against ``n_negatives`` uniformly sampled unobserved items per positive — the
same negative-sampling convention as ``data_loader.NEG_SAMPLES``.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .base_recommender import BaseRecommender

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


class NeuMF(BaseRecommender):
    """
    Parameters
    ----------
    emb_dim      : GMF / MLP embedding width
    mlp_layers   : MLP tower widths
    dropout      : MLP dropout
    n_epochs     : training epochs
    batch_size   : SGD batch size
    lr           : Adam learning rate
    n_negatives  : sampled negatives per observed interaction
    """

    name = "NeuMF"

    def __init__(
        self,
        emb_dim: int = 32,
        mlp_layers: Optional[List[int]] = None,
        dropout: float = 0.2,
        n_epochs: int = 20,
        batch_size: int = 256,
        lr: float = 0.001,
        n_negatives: int = 4,
        n_recommend: int = 30,
        seed: int = 42,
    ):
        self.emb_dim = emb_dim
        self.mlp_layers = list(mlp_layers) if mlp_layers else [64, 32, 16]
        self.dropout = dropout
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.n_negatives = n_negatives
        self.n_recommend = n_recommend
        self.seed = seed

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.user_idx: Dict[int, int] = {}
        self.item_idx: Dict[int, int] = {}
        self.idx_item: Dict[int, int] = {}
        self.scores_matrix: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    def _sample_negatives(
        self, users: np.ndarray, positives: Dict[int, Set[int]], n_items: int, rng
    ) -> np.ndarray:
        """Uniform negatives, resampled until they fall outside the user's history."""
        negatives = rng.integers(0, n_items, size=len(users))
        for attempt in range(20):
            clashes = np.array([
                int(neg) in positives.get(int(u), ()) for u, neg in zip(users, negatives)
            ])
            if not clashes.any():
                break
            negatives[clashes] = rng.integers(0, n_items, size=int(clashes.sum()))
        return negatives

    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        from ncf_model import NeuMF as NeuMFNet

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        users = sorted(ratings_df["user_id"].unique())
        items = sorted(ratings_df["item_id"].unique())
        self.user_idx = {u: i for i, u in enumerate(users)}
        self.item_idx = {it: j for j, it in enumerate(items)}
        self.idx_item = {j: int(it) for it, j in self.item_idx.items()}
        n_users, n_items = len(users), len(items)

        pos_u = ratings_df["user_id"].map(self.user_idx).to_numpy(np.int64)
        pos_i = ratings_df["item_id"].map(self.item_idx).to_numpy(np.int64)
        positives: Dict[int, Set[int]] = {}
        for u, i in zip(pos_u, pos_i):
            positives.setdefault(int(u), set()).add(int(i))

        self.model = NeuMFNet(
            n_users, n_items,
            emb_dim=self.emb_dim, mlp_layers=self.mlp_layers, dropout=self.dropout,
        ).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.BCELoss()

        for _ in range(self.n_epochs):
            # Fresh negatives each epoch, as in the paper's training procedure.
            rep_u = np.repeat(pos_u, self.n_negatives)
            neg_i = self._sample_negatives(rep_u, positives, n_items, rng)

            batch_u = np.concatenate([pos_u, rep_u])
            batch_i = np.concatenate([pos_i, neg_i])
            labels = np.concatenate([
                np.ones(len(pos_u), dtype=np.float32),
                np.zeros(len(rep_u), dtype=np.float32),
            ])

            order = rng.permutation(len(batch_u))
            batch_u, batch_i, labels = batch_u[order], batch_i[order], labels[order]

            self.model.train()
            for start in range(0, len(batch_u), self.batch_size):
                end = start + self.batch_size
                u = torch.from_numpy(batch_u[start:end]).long().to(self.device)
                i = torch.from_numpy(batch_i[start:end]).long().to(self.device)
                y = torch.from_numpy(labels[start:end]).float().to(self.device)

                optimizer.zero_grad()
                loss = criterion(self.model(u, i), y)
                loss.backward()
                optimizer.step()

        self.model.eval()
        with torch.no_grad():
            all_items = torch.arange(n_items, dtype=torch.long, device=self.device)
            scores = np.empty((n_users, n_items), dtype=np.float32)
            for u in range(n_users):
                u_rep = torch.full((n_items,), u, dtype=torch.long, device=self.device)
                scores[u] = self.model(u_rep, all_items).cpu().numpy()
        self.scores_matrix = scores

    # ------------------------------------------------------------------
    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude: Optional[Set[int]] = None,
    ) -> Tuple[List[int], List[float]]:
        exclude = exclude or set()
        if self.scores_matrix is None or user_id not in self.user_idx:
            return [], []

        scores = self.scores_matrix[self.user_idx[user_id]]

        excluded_idx = [self.item_idx[i] for i in exclude if i in self.item_idx]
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
            items.append(self.idx_item[int(idx)])
            out_scores.append(float(scores[idx]))
        return items, out_scores
