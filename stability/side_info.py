"""Platform-side signals that the multi-stakeholder baselines need (CPFair, PMOEA).

The main method uses none of these. They are read from the dataset files and aligned to the
user and video order of the prepared cache (`data/<dataset>/prepared.npz`), then cached:

    user_activity  (m,)   number of interactions of the user in the platform's own (non-random) log
    item_popularity (n,)  total play count of the video
    topics         (n, T) 0/1 video category membership

KuaiRec: big matrix, item_daily_features.csv, item_categories.csv.
KuaiRand: the two standard logs, video_features_statistic_pure.csv, the `tag` of the basic features.

All three are properties of users and videos, not of the providers' strategies, so they do not
change when a provider cheats.
"""
import ast
import os

import numpy as np
import pandas as pd

from .paths import CACHE, DATASET, SIDE_CACHE


def _build_kuairec(user_ids, video_ids, root="data/kuairec/KuaiRec 2.0/data"):
    big = pd.read_csv(os.path.join(root, "big_matrix.csv"), usecols=["user_id"])
    act = big["user_id"].value_counts()
    user_activity = act.reindex(user_ids).fillna(0).to_numpy(dtype=np.float64)

    daily = pd.read_csv(os.path.join(root, "item_daily_features.csv"), usecols=["video_id", "play_cnt"])
    pop = daily.groupby("video_id")["play_cnt"].sum().reindex(video_ids).fillna(0).to_numpy(dtype=np.float64)

    cat = pd.read_csv(os.path.join(root, "item_categories.csv"))
    feats = {int(v): ast.literal_eval(f) for v, f in zip(cat["video_id"], cat["feat"])}
    return user_activity, pop, [feats.get(int(v), []) for v in video_ids]


def _build_kuairand(user_ids, video_ids, root="data/kuairand/KuaiRand-Pure/data"):
    std = pd.concat([pd.read_csv(os.path.join(root, f), usecols=["user_id"]) for f in
                     ("log_standard_4_08_to_4_21_pure.csv", "log_standard_4_22_to_5_08_pure.csv")])
    user_activity = std["user_id"].value_counts().reindex(user_ids).fillna(0).to_numpy(dtype=np.float64)

    stat = pd.read_csv(os.path.join(root, "video_features_statistic_pure.csv"), usecols=["video_id", "play_cnt"])
    pop = stat.groupby("video_id")["play_cnt"].sum().reindex(video_ids).fillna(0).to_numpy(dtype=np.float64)

    basic = pd.read_csv(os.path.join(root, "video_features_basic_pure.csv"), usecols=["video_id", "tag"])
    tags = {int(v): ([] if pd.isna(t) else [int(x) for x in str(t).split(",") if x.strip().lstrip("-").isdigit()])
            for v, t in zip(basic["video_id"], basic["tag"])}
    return user_activity, pop, [tags.get(int(v), []) for v in video_ids]


def build():
    d = np.load(CACHE, allow_pickle=True)
    user_ids, video_ids = d["user_ids"], d["video_ids"]
    user_activity, pop, per_video = (_build_kuairand if DATASET == "kuairand" else _build_kuairec)(user_ids, video_ids)

    kinds = sorted({c for fs in per_video for c in fs})
    col = {c: j for j, c in enumerate(kinds)}
    topics = np.zeros((len(video_ids), len(kinds)), dtype=np.float32)
    for i, fs in enumerate(per_video):
        for c in fs:
            topics[i, col[c]] = 1.0

    os.makedirs(os.path.dirname(SIDE_CACHE), exist_ok=True)
    np.savez_compressed(SIDE_CACHE, user_activity=user_activity, item_popularity=pop, topics=topics)
    print(f"[side_info:{DATASET}] users={len(user_ids)} videos={len(video_ids)} topics={len(kinds)} "
          f"videos_without_topic={int((topics.sum(1) == 0).sum())}")


class SideInfo:
    def __init__(self, user_activity, item_popularity, topics):
        self.user_activity, self.item_popularity, self.topics = user_activity, item_popularity, topics


def load(cfg=None):
    """`cfg` is accepted so callers can pass the run's configuration; the dataset is chosen by
    STABILITY_DATASET (see paths.py)."""
    if not os.path.exists(SIDE_CACHE):
        build()
    d = np.load(SIDE_CACHE)
    return SideInfo(d["user_activity"], d["item_popularity"], d["topics"])


if __name__ == "__main__":
    build()
