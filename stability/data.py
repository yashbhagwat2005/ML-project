"""KuaiRec preparation for the stability-aware simulation (plan Section 7.2).

- true quality r_ui = min(watch_ratio, 2) / 2 on the small matrix (fully observed, in [0, 1])
- predicted relevance s_hat_ui from a matrix factorisation trained on the big matrix
- provider = video author; authors with >= eligible_min_videos small-matrix videos may be strategic
"""
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch


@dataclass
class KuaiData:
    user_ids: np.ndarray        # (m,) original user ids of the small matrix
    video_ids: np.ndarray       # (n,) original video ids of the small matrix
    r: np.ndarray               # (m, n) true quality in [0, 1]
    s_hat: np.ndarray           # (m, n) predicted relevance from MF
    owner: np.ndarray           # (n,) provider index per video, 0..N-1
    provider_ids: np.ndarray    # (N,) original author ids
    eligible: np.ndarray        # (N,) bool: may be strategic
    proxy_clickbait: np.ndarray  # (n,) short-play share per video (for calibration)


def _read_matrix(path):
    return pd.read_csv(path, usecols=["user_id", "video_id", "watch_ratio"])


def load_small_matrix(root):
    df = _read_matrix(os.path.join(root, "small_matrix.csv"))
    df["watch_ratio"] = df["watch_ratio"].fillna(0.0)
    return df


def build_quality_matrix(df, user_ids, video_ids):
    """Dense (m, n) matrix of min(watch_ratio, 2) / 2, aligned to the given id order."""
    u_index = {u: i for i, u in enumerate(user_ids)}
    v_index = {v: j for j, v in enumerate(video_ids)}
    r = np.full((len(user_ids), len(video_ids)), np.nan)
    rows = df["user_id"].map(u_index).to_numpy()
    cols = df["video_id"].map(v_index).to_numpy()
    keep = ~(pd.isna(rows) | pd.isna(cols))
    r[rows[keep].astype(int), cols[keep].astype(int)] = np.clip(df["watch_ratio"].to_numpy()[keep], 0, 2) / 2
    return r


def train_mf(big_df, n_users_idx, n_items_idx, dim, epochs, lr, batch, reg, seed):
    """Matrix factorisation on the big matrix, explicit squared loss on clipped watch ratio / 2.

    L2 regularisation is applied only to the embedding rows in each batch. (Adam's weight_decay
    would shrink every row on every step, collapsing the factors so only the biases survive.)
    """
    torch.manual_seed(seed)
    u = torch.tensor(big_df["u"].to_numpy(), dtype=torch.long)
    i = torch.tensor(big_df["i"].to_numpy(), dtype=torch.long)
    y = torch.tensor(np.clip(big_df["watch_ratio"].to_numpy(), 0, 2) / 2, dtype=torch.float32)
    P = torch.nn.Embedding(n_users_idx, dim)
    Q = torch.nn.Embedding(n_items_idx, dim)
    bu = torch.nn.Embedding(n_users_idx, 1)
    bi = torch.nn.Embedding(n_items_idx, 1)
    for emb in (P, Q):
        torch.nn.init.normal_(emb.weight, std=0.05)
    for emb in (bu, bi):
        torch.nn.init.zeros_(emb.weight)
    params = list(P.parameters()) + list(Q.parameters()) + list(bu.parameters()) + list(bi.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    n = len(y)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        order = torch.randperm(n, generator=g)
        for start in range(0, n, batch):
            idx = order[start:start + batch]
            ui, ii = u[idx], i[idx]
            pred = (P(ui) * Q(ii)).sum(1) + bu(ui).squeeze(1) + bi(ii).squeeze(1)
            pu, qi = P(ui), Q(ii)
            loss = torch.mean((torch.sigmoid(pred) - y[idx]) ** 2) + reg * ((pu ** 2).sum(1) + (qi ** 2).sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        U = P.weight.numpy()
        V = Q.weight.numpy()
        bu_ = bu.weight.numpy().ravel()
        bi_ = bi.weight.numpy().ravel()
    return U, V, bu_, bi_


def predicted_matrix(U, V, bu, bi, u_idx, i_idx):
    """Sigmoid(raw score) for the requested (user, item) index grid, in [0, 1]."""
    raw = U[u_idx] @ V[i_idx].T + bu[u_idx][:, None] + bi[i_idx][None, :]
    return 1.0 / (1.0 + np.exp(-raw))


def load_kuairec(cfg, seed=0):
    root = cfg["root"]
    small = load_small_matrix(root)
    big = _read_matrix(os.path.join(root, "big_matrix.csv"))
    big["watch_ratio"] = big["watch_ratio"].fillna(0.0)

    user_ids = np.array(sorted(small["user_id"].unique()))
    video_ids = np.array(sorted(small["video_id"].unique()))

    # Index spaces for MF: big matrix users and videos, large enough to cover the small matrix.
    big_users = np.array(sorted(big["user_id"].unique()))
    big_videos = np.array(sorted(big["video_id"].unique()))
    u_map = {u: k for k, u in enumerate(big_users)}
    v_map = {v: k for k, v in enumerate(big_videos)}
    big = big.assign(u=big["user_id"].map(u_map), i=big["video_id"].map(v_map))
    U, V, bu, bi = train_mf(big, len(big_users), len(big_videos), cfg["mf_dim"], cfg["mf_epochs"],
                            cfg["mf_lr"], cfg["mf_batch"], cfg["mf_reg"], seed)

    u_idx = np.array([u_map[u] for u in user_ids])
    v_idx = np.array([v_map[v] for v in video_ids])
    s_hat = predicted_matrix(U, V, bu, bi, u_idx, v_idx)
    r = build_quality_matrix(small, user_ids, video_ids)
    if np.isnan(r).any():
        r = np.nan_to_num(r, nan=0.0)   # unobserved pairs (the small matrix is ~99.6% dense)

    # Providers: video authors.
    item = pd.read_csv(os.path.join(root, "item_daily_features.csv"),
                       usecols=lambda c: c in {"video_id", "author_id", "play_cnt", "short_time_play_cnt",
                                               "report_cnt", "reduce_similar_cnt"})
    item = item.groupby("video_id").agg(**{
        "author_id": ("author_id", "first"),
        **({"play_cnt": ("play_cnt", "sum")} if "play_cnt" in item else {}),
        **({"short_time_play_cnt": ("short_time_play_cnt", "sum")} if "short_time_play_cnt" in item else {}),
        **({"report_cnt": ("report_cnt", "sum")} if "report_cnt" in item else {}),
        **({"reduce_similar_cnt": ("reduce_similar_cnt", "sum")} if "reduce_similar_cnt" in item else {}),
    }).reset_index()
    item = item.set_index("video_id").reindex(video_ids)
    if item["author_id"].isna().any():
        missing = int(item["author_id"].isna().sum())
        raise ValueError(f"{missing} small-matrix videos have no author in item_daily_features.csv")
    author = item["author_id"].astype(np.int64).to_numpy()

    provider_ids, owner = np.unique(author, return_inverse=True)
    counts = np.bincount(owner, minlength=len(provider_ids))
    eligible = counts >= cfg["eligible_min_videos"]

    play = item["play_cnt"].fillna(0).to_numpy() if "play_cnt" in item else np.ones(len(video_ids))
    short = item["short_time_play_cnt"].fillna(0).to_numpy() if "short_time_play_cnt" in item else np.zeros(len(video_ids))
    proxy = np.divide(short, np.maximum(play, 1.0))

    return KuaiData(user_ids=user_ids, video_ids=video_ids, r=r, s_hat=s_hat,
                    owner=owner.astype(np.int64), provider_ids=provider_ids,
                    eligible=eligible, proxy_clickbait=proxy)
