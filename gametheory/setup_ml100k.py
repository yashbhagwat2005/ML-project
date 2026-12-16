"""Shared ml-100k state for the comparison: split, NCF scores and candidate pools.
Everything here reproduces what main.py does, so the KS selector, the baselines and the game-theoretic method see the same data.
"""
import os

import numpy as np
import pandas as pd
import torch

from main import SEED, TEST_FRAC, build_canonical_split, generate_full_r_hat
from data_loader import MovieLensData
from ncf_inference import get_pure_signal, load_trained_model, model_path

DATASET = "ml-100k"


def load_state():
    """Split, NCF matrix and evaluation users, as in main.run_dataset."""
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    data = MovieLensData(dataset=DATASET)
    split = build_canonical_split(data, TEST_FRAC[DATASET])
    model = load_trained_model(data, save_path=model_path(DATASET))
    R_hat = generate_full_r_hat(model, data.n_users, data.n_items)
    return data, split, R_hat


def candidate_pool(data, R_hat, user_idx, size):
    """Top-`size` unseen items by NCF score: the same ordering the KS pipeline uses."""
    sig = get_pure_signal(R_hat[user_idx], data.user_history.get(user_idx, set()))
    items = np.asarray(sig["item_indices"][:size], dtype=np.int64)
    scores = np.asarray(sig["scores"][:size], dtype=np.float64)
    return items, scores


def df_to_id_space(data, rec_idx):
    return {data.idx2user[int(u)]: [data.idx2item[int(i)] for i in recs]
            for u, recs in rec_idx.items() if int(u) in data.idx2user}
