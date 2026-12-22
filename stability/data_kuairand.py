"""KuaiRand-Pure preparation for the stability-aware simulation (second dataset).

KuaiRand is not a dense matrix like KuaiRec's small matrix. Its unbiased part is the log of
RANDOMLY EXPOSED videos (is_rand = 1): about 0.57% of user-video pairs. So the ground truth is
available only for the videos a user was randomly shown, and each user's candidate set is that
slate:

- true quality r_ui = min(watch_ratio, 2) / 2 on the user's randomly exposed videos
  (the same definition as for KuaiRec; watch_ratio = play_time_ms / duration_ms)
- candidates: only the user's randomly exposed videos. `cand` is the (m, n) bool mask; r and
  s_hat of non-candidates are never ranked (see sim.minmax_rows and sim.scores)
- predicted relevance s_hat from the same matrix factorisation as for KuaiRec (same settings,
  not tuned), trained on the platform's standard (non-random) logs. Pairs that occur in the random
  log are removed from the training data so that no ground truth leaks into the predictor
- provider = video author; authors with >= eligible_min_videos candidate videos may be strategic
- users: a random sample of n_users users with at least min_slate randomly exposed videos
"""
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import predicted_matrix, train_mf


@dataclass
class KuaiRandData:
    user_ids: np.ndarray
    video_ids: np.ndarray
    r: np.ndarray               # (m, n) true quality; 0 where the video is not a candidate
    s_hat: np.ndarray           # (m, n) predicted relevance
    cand: np.ndarray            # (m, n) bool: the user's randomly exposed videos
    owner: np.ndarray           # (n,) provider index per video
    provider_ids: np.ndarray
    eligible: np.ndarray        # (N,) bool
    proxy_clickbait: np.ndarray  # (n,) unused here (zeros); kept so the cache has the KuaiRec fields


def _quality(df):
    wr = (df["play_time_ms"] / df["duration_ms"].replace(0, np.nan)).fillna(0.0)
    return np.clip(wr.to_numpy(), 0, 2) / 2


def load_kuairand(cfg, seed=0):
    root = cfg["root"]
    cols = ["user_id", "video_id", "play_time_ms", "duration_ms"]
    rnd = pd.read_csv(os.path.join(root, "log_random_4_22_to_5_08_pure.csv"), usecols=cols)
    std = pd.concat([pd.read_csv(os.path.join(root, f), usecols=cols) for f in
                     ("log_standard_4_08_to_4_21_pure.csv", "log_standard_4_22_to_5_08_pure.csv")],
                    ignore_index=True)
    rnd["r"] = _quality(rnd)
    std["watch_ratio"] = (std["play_time_ms"] / std["duration_ms"].replace(0, np.nan)).fillna(0.0)
    rnd = rnd.groupby(["user_id", "video_id"], as_index=False)["r"].mean()      # 53 repeated pairs

    # users with a long enough slate; a seeded random sample of them
    slate = rnd.groupby("user_id").size()
    eligible_users = np.array(sorted(slate.index[slate >= cfg["min_slate"]]))
    n_users = min(cfg["n_users"], len(eligible_users))
    user_ids = np.sort(np.random.default_rng(seed).choice(eligible_users, size=n_users, replace=False))
    rnd = rnd[rnd["user_id"].isin(user_ids)]
    video_ids = np.array(sorted(rnd["video_id"].unique()))       # videos some sampled user can be shown

    # predictor: trained on the standard logs without any pair of the (whole) random log
    all_rnd_pairs = pd.read_csv(os.path.join(root, "log_random_4_22_to_5_08_pure.csv"),
                                usecols=["user_id", "video_id"]).drop_duplicates().assign(_in_random=1)
    std = std.merge(all_rnd_pairs, on=["user_id", "video_id"], how="left")
    leak = int(std["_in_random"].notna().sum())
    std = std[std["_in_random"].isna()].drop(columns="_in_random")
    big_users = np.array(sorted(set(std["user_id"]) | set(user_ids)))
    big_videos = np.array(sorted(set(std["video_id"]) | set(video_ids)))
    u_map = {u: k for k, u in enumerate(big_users)}
    v_map = {v: k for k, v in enumerate(big_videos)}
    std = std.assign(u=std["user_id"].map(u_map), i=std["video_id"].map(v_map))
    U, V, bu, bi = train_mf(std, len(big_users), len(big_videos), cfg["mf_dim"], cfg["mf_epochs"],
                            cfg["mf_lr"], cfg["mf_batch"], cfg["mf_reg"], seed)
    u_idx = np.array([u_map[u] for u in user_ids])
    v_idx = np.array([v_map[v] for v in video_ids])
    s_hat = predicted_matrix(U, V, bu, bi, u_idx, v_idx)

    # true quality and candidates
    ui = {u: k for k, u in enumerate(user_ids)}
    vi = {v: k for k, v in enumerate(video_ids)}
    rows = rnd["user_id"].map(ui).to_numpy()
    colsv = rnd["video_id"].map(vi).to_numpy()
    r = np.zeros((len(user_ids), len(video_ids)), dtype=np.float32)
    cand = np.zeros_like(r, dtype=bool)
    r[rows, colsv] = rnd["r"].to_numpy()
    cand[rows, colsv] = True

    # providers: video authors
    basic = pd.read_csv(os.path.join(root, "video_features_basic_pure.csv"), usecols=["video_id", "author_id"])
    author = basic.set_index("video_id").reindex(video_ids)["author_id"]
    if author.isna().any():
        raise ValueError(f"{int(author.isna().sum())} candidate videos have no author")
    provider_ids, owner = np.unique(author.astype(np.int64).to_numpy(), return_inverse=True)
    counts = np.bincount(owner, minlength=len(provider_ids))
    eligible = counts >= cfg["eligible_min_videos"]

    print(f"[kuairand] users={len(user_ids)} videos={len(video_ids)} providers={len(provider_ids)} "
          f"slate size mean={cand.sum(1).mean():.1f} min={cand.sum(1).min()}  "
          f"standard-log pairs removed because they are in the random log: {leak}")
    return KuaiRandData(user_ids=user_ids, video_ids=video_ids, r=r, s_hat=s_hat, cand=cand,
                        owner=owner.astype(np.int64), provider_ids=provider_ids, eligible=eligible,
                        proxy_clickbait=np.zeros(len(video_ids)))
