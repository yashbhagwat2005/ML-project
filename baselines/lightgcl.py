"""
LightGCL baseline.

Paper : LightGCL: Simple Yet Effective Graph Contrastive Learning for
        Recommendation (ICLR'23) — https://arxiv.org/abs/2302.08191
Code  : https://github.com/HKUDS/LightGCL — the authors' own ``model.py`` and
        ``utils.py``, vendored verbatim under ``external/lightgcl``.

Upstream ships its training loop as a top-level script (``main.py``) that reads
pickled matrices from disk and parses argv, so it cannot be imported. This
adapter reproduces that script's setup and training steps against the project's
in-memory split, calling the authors' unmodified ``LightGCL`` module and
``TrnData`` sampler. The sequence below mirrors ``main.py`` lines 42-115:
degree-normalise the adjacency, low-rank SVD it, then train with per-epoch
negative resampling.
"""

from __future__ import annotations

import os
import random
import sys
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.utils.data as torch_data

from ._official import official_imports
from .base_recommender import BaseRecommender

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIGHTGCL_DIR = os.path.join(BASE_DIR, "external", "lightgcl")


class LightGCL(BaseRecommender):
    """Parameters mirror ``external/lightgcl/parser.py`` defaults."""

    name = "LightGCL"

    def __init__(
        self,
        d: int = 64,
        gnn_layer: int = 2,
        temp: float = 0.2,
        lambda1: float = 0.2,
        lambda2: float = 1e-7,
        dropout: float = 0.0,
        lr: float = 1e-3,
        q: int = 5,
        epoch: int = 100,
        inter_batch: int = 4096,
        batch_user: int = 256,
        n_recommend: int = 30,
        seed: int = 42,
    ):
        self.d = d
        self.gnn_layer = gnn_layer
        self.temp = temp
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.dropout = dropout
        self.lr = lr
        self.q = q
        self.epoch = epoch
        self.inter_batch = inter_batch
        self.batch_user = batch_user
        self.n_recommend = n_recommend
        self.seed = seed

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.user_idx: Dict[int, int] = {}
        self.item_idx: Dict[int, int] = {}
        self.idx_item: Dict[int, int] = {}
        self.user_emb: Optional[np.ndarray] = None
        self.item_emb: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    def fit(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        with official_imports(LIGHTGCL_DIR):
            from model import LightGCL as OfficialLightGCL
            from utils import TrnData, scipy_sparse_mat_to_torch_sparse_tensor

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        users = sorted(ratings_df["user_id"].unique())
        items = sorted(ratings_df["item_id"].unique())
        self.user_idx = {u: i for i, u in enumerate(users)}
        self.item_idx = {it: j for j, it in enumerate(items)}
        self.idx_item = {j: int(it) for it, j in self.item_idx.items()}

        rows = ratings_df["user_id"].map(self.user_idx).to_numpy(np.int64)
        cols = ratings_df["item_id"].map(self.item_idx).to_numpy(np.int64)
        train = sp.coo_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(len(users), len(items)),
        )
        train_csr = (train != 0).astype(np.float32)

        # main.py: degree-normalise the adjacency in place
        rowD = np.array(train.sum(1)).squeeze()
        colD = np.array(train.sum(0)).squeeze()
        for i in range(len(train.data)):
            train.data[i] = train.data[i] / pow(rowD[train.row[i]] * colD[train.col[i]], 0.5)

        train = train.tocoo()
        train_data = TrnData(train)
        train_loader = torch_data.DataLoader(
            train_data, batch_size=self.inter_batch, shuffle=True, num_workers=0
        )

        adj_norm = scipy_sparse_mat_to_torch_sparse_tensor(train).coalesce().to(self.device)

        # main.py: low-rank SVD reconstruction for the global view
        adj = scipy_sparse_mat_to_torch_sparse_tensor(train).coalesce().to(self.device)
        svd_u, s, svd_v = torch.svd_lowrank(adj, q=self.q)
        u_mul_s = svd_u @ torch.diag(s)
        v_mul_s = svd_v @ torch.diag(s)
        del s

        self.model = OfficialLightGCL(
            adj_norm.shape[0], adj_norm.shape[1], self.d, u_mul_s, v_mul_s,
            svd_u.T, svd_v.T, train_csr, adj_norm, self.gnn_layer, self.temp,
            self.lambda1, self.lambda2, self.dropout, self.batch_user, self.device,
        )
        self.model.to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), weight_decay=0, lr=self.lr)

        for _ in range(self.epoch):
            train_loader.dataset.neg_sampling()
            for uids, pos, neg in train_loader:
                uids = uids.long().to(self.device)
                pos = pos.long().to(self.device)
                neg = neg.long().to(self.device)
                iids = torch.concat([pos, neg], dim=0)

                optimizer.zero_grad()
                loss, _, _ = self.model(uids, iids, pos, neg)
                loss.backward()
                optimizer.step()

        # E_u / E_i are populated by the final training forward pass.
        with torch.no_grad():
            self.user_emb = self.model.E_u.detach().cpu().numpy()
            self.item_emb = self.model.E_i.detach().cpu().numpy()

    # ------------------------------------------------------------------
    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude: Optional[Set[int]] = None,
    ) -> Tuple[List[int], List[float]]:
        exclude = exclude or set()
        if self.user_emb is None or user_id not in self.user_idx:
            return [], []

        scores = self.item_emb @ self.user_emb[self.user_idx[user_id]]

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
