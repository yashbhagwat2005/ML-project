"""
compare_models.py
=================
Orchestrates the full comparison of MSRS vs FAS-MOEA vs all baselines.

Usage
-----
    python compare_models.py --dataset ml-100k
    python compare_models.py --dataset ml-1m
    python compare_models.py --dataset ml-100k --msrs_results results/msrs_recs.json

Outputs (in results/tables/ and results/figures/) — all MSRS-vs-baselines comparisons.

Per-stakeholder tables + top-n figures (paper Section 5 multi-stakeholder framing):
    stakeholder_consumer_<ds> — Precision, Recall, NDCG, MAP, F1, Diversity,
                                Explainability, Novelty, Serendipity
    stakeholder_producer_<ds> — Provider Reach, Catalog/Long-tail Coverage,
                                Mean Provider Exposure, Provider Gini,
                                Provider Exposure Error (Eq. 12)
    stakeholder_system_<ds>   — Fairness (Eq. 7), Exposure Gini, JS Divergence,
                                Genre Coverage, System Utility

Original paper artifacts (kept for continuity):
    Table 3  — Precision, Recall, NDCG, MAP, F1  at @10
    Table 4  — Diversity, Explainability, Novelty, Fairness, Serendipity at @10
    Figure 5 — Top-n accuracy metric curves (n = 5, 10, 15, 20, 25, 30)
    Figure 6 — Top-n beyond-accuracy metric curves
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

# ── project imports ──────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

from baselines import (
    PMOEA, CHMAOR, MaORAIMF, MOREM, CMOEAPeNN,
    AEMCNsga2, MOEAMiAE, CrossGCL, DCRLRec,
)
from baselines.base_recommender import BaseRecommender
from evaluation import Evaluator, TopNEvaluator
from evaluation import CONSUMER_METRICS, PRODUCER_METRICS, SYSTEM_METRICS, LOWER_IS_BETTER
from evaluation.topn_evaluator import TOP_N_VALUES
from fasmoea import FASMOEARunner


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_ml100k(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load MovieLens 100K ratings and item metadata."""
    ml_dir = os.path.join(data_dir, "ml-100k")
    ratings = pd.read_csv(
        os.path.join(ml_dir, "u.data"),
        sep="\t", header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    # Item metadata (genres as pipe-separated in u.item)
    genre_names = [
        "unknown", "Action", "Adventure", "Animation", "Children",
        "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
        "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
        "Sci-Fi", "Thriller", "War", "Western",
    ]
    items = pd.read_csv(
        os.path.join(ml_dir, "u.item"),
        sep="|", header=None, encoding="latin-1",
        names=["item_id", "title", "release_date", "video_date", "imdb_url"] + genre_names,
    )
    items["genres"] = items.apply(
        lambda row: [g for g in genre_names if row[g] == 1], axis=1
    )
    items = items[["item_id", "genres"]]
    return ratings, items


def load_ml1m(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load MovieLens 1M ratings and item metadata."""
    ml_dir = os.path.join(data_dir, "ml-1m")
    ratings = pd.read_csv(
        os.path.join(ml_dir, "ratings.dat"),
        sep="::", header=None, engine="python",
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    movies = pd.read_csv(
        os.path.join(ml_dir, "movies.dat"),
        sep="::", header=None, engine="python",
        names=["item_id", "title", "genres_str"], encoding="latin-1",
    )
    movies["genres"] = movies["genres_str"].apply(
        lambda s: [g.strip() for g in s.split("|") if g.strip()]
    )
    items = movies[["item_id", "genres"]]
    return ratings, items


LOADERS = {"ml-100k": load_ml100k, "ml-1m": load_ml1m}


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------

def split_train_test(
    ratings_df: pd.DataFrame,
    test_frac: float = 0.2,
    min_ratings: int = 20,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[int, Set[int]], Dict[int, List[int]]]:
    """
    80/20 (or 75/25 for 1M) user-level holdout split.
    Relevant ground truth = items rated >= 4 in the test set.
    Returns (train_df, ground_truth, user_train_histories).
    """
    rng = np.random.default_rng(seed)
    train_rows: list = []
    test_gt: Dict[int, Set[int]] = {}

    for uid, grp in ratings_df.groupby("user_id"):
        if len(grp) < min_ratings:
            train_rows.append(grp)
            continue
        shuffled = grp.sample(frac=1, random_state=int(rng.integers(0, 10000)))
        n_test = max(1, int(len(shuffled) * test_frac))
        test_part = shuffled.iloc[:n_test]
        train_part = shuffled.iloc[n_test:]
        train_rows.append(train_part)
        # Ground truth: held-out items with rating >= 4
        relevant = set(test_part[test_part["rating"] >= 4]["item_id"].tolist())
        if relevant:
            test_gt[int(uid)] = relevant

    train_df = pd.concat(train_rows, ignore_index=True)
    user_histories: Dict[int, List[int]] = {}
    for uid, grp in train_df.groupby("user_id"):
        user_histories[int(uid)] = grp["item_id"].tolist()

    return train_df, test_gt, user_histories


# ---------------------------------------------------------------------------
# Item feature matrix (SVD on rating matrix for diversity / explainability)
# ---------------------------------------------------------------------------

def build_item_features(
    train_df: pd.DataFrame,
    n_components: int = 64,
) -> Tuple[np.ndarray, Dict[int, int]]:
    """Build (n_items, n_factors) item feature matrix via truncated SVD."""
    items = sorted(train_df["item_id"].unique())
    users = sorted(train_df["user_id"].unique())
    item_idx = {it: j for j, it in enumerate(items)}
    user_idx = {u: i for i, u in enumerate(users)}

    R = np.zeros((len(users), len(items)), dtype=np.float32)
    for _, row in train_df.iterrows():
        u = user_idx[row["user_id"]]
        it = item_idx[row["item_id"]]
        R[u, it] = float(row["rating"])

    n_comp = min(n_components, min(R.shape) - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    # Item features = V^T columns (item-factor matrix)
    svd.fit(R)
    item_features = svd.components_.T  # (n_items, n_comp)
    return item_features.astype(np.float32), item_idx


# ---------------------------------------------------------------------------
# MSRS result loading
# ---------------------------------------------------------------------------

def load_msrs_results(path: str) -> Optional[Dict[int, List[int]]]:
    """Load pre-computed MSRS recommendation lists from a JSON file."""
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): list(v) for k, v in raw.items()}


# ---------------------------------------------------------------------------
# Save results helpers
# ---------------------------------------------------------------------------

def _save_table(df: pd.DataFrame, name: str, out_dir: str = None) -> None:
    base = out_dir if out_dir is not None else RESULTS_DIR
    path = os.path.join(base, "tables", f"{name}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path)
    print(f"  Saved {path}")


def _print_table(df: pd.DataFrame, title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")
    print(df.to_string())


# ---------------------------------------------------------------------------
# Reusable building blocks (shared by main.py and the standalone CLI)
# ---------------------------------------------------------------------------

# Display order — baselines, then FAS-MOEA variants, then MSRS (added separately)
BASELINE_ORDER = [
    "PMOEA", "CHMAOR", "MaORA-IMF", "MOREM", "CMOEA-PeNN",
    "AE-MC+NSGA-II", "MOEA-MIAE", "CrossGCL", "DCRLRec",
    "FAS-MOEA (Item-CF)", "FAS-MOEA (User-CF)",
]


def build_models(
    pop_size: int = 50,
    n_generations: int = 100,
    n_recommend: int = 30,
    seed: int = 42,
) -> Dict[str, BaseRecommender]:
    """Instantiate all 9 baselines + the 2 FAS-MOEA variants.

    CrossGCL and DCRLRec are gradient-trained, not evolutionary, so
    ``n_generations`` does not apply to them. They get an equivalent budget via
    a training-epoch count, configurable with COMPARE_GNN_EPOCHS.
    """
    common = dict(seed=seed, n_recommend=n_recommend)
    gnn_epochs = int(os.environ.get("COMPARE_GNN_EPOCHS", "60"))
    return {
        "PMOEA":        PMOEA(pop_size=pop_size, n_generations=n_generations, **common),
        "CHMAOR":       CHMAOR(pop_size=pop_size, n_generations=n_generations, **common),
        "MaORA-IMF":    MaORAIMF(pop_size=pop_size, n_generations=n_generations, **common),
        "MOREM":        MOREM(pop_size=pop_size, n_generations=n_generations, **common),
        "CMOEA-PeNN":   CMOEAPeNN(pop_size=pop_size, n_generations=n_generations, **common),
        "AE-MC+NSGA-II":AEMCNsga2(pop_size=pop_size, n_generations=n_generations, **common),
        "MOEA-MIAE":    MOEAMiAE(sub_pop_size=pop_size, n_generations=n_generations, **common),
        "CrossGCL":     CrossGCL(n_epochs=gnn_epochs, **common),
        "DCRLRec":      DCRLRec(n_epochs=max(20, gnn_epochs // 2), **common),
        "FAS-MOEA (Item-CF)": FASMOEARunner(
            cf_mode="item", pop_size=pop_size, n_generations=n_generations, **common),
        "FAS-MOEA (User-CF)": FASMOEARunner(
            cf_mode="user", pop_size=pop_size, n_generations=n_generations, **common),
    }


def build_evaluator(
    train_df: pd.DataFrame,
    items_df: pd.DataFrame,
    ground_truth: Dict[int, Set[int]],
    user_train_histories: Dict[int, List[int]],
) -> Tuple[Evaluator, TopNEvaluator]:
    """Build the shared Evaluator + TopNEvaluator for one dataset split."""
    from fasmoea.fasmoea_model import derive_interaction_hours

    item_features, item_feat_idx = build_item_features(train_df)
    evaluator = Evaluator(
        ratings_df=train_df,
        items_df=items_df,
        test_ground_truth=ground_truth,
        user_train_histories=user_train_histories,
        item_features=item_features,
        item_index=item_feat_idx,
        interaction_hours=derive_interaction_hours(train_df),
        serendipity_threshold=3.5,
    )
    return evaluator, TopNEvaluator(evaluator)


def _metric_at_k(metrics_at_k: Dict[str, float], metric_base: str, k: int) -> float:
    """Look up a metric by base name, trying the ``Base@k`` key then the static key."""
    for key in (f"{metric_base}@{k}", metric_base):
        if key in metrics_at_k:
            return metrics_at_k[key]
    return float("nan")


def _stakeholder_table(
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]],
    order: List[str],
    metric_bases: List[str],
    k: int = 10,
) -> pd.DataFrame:
    """Build a per-stakeholder table (rows = models, cols = metrics) at cutoff k."""
    rows = {}
    for model_name in order:
        km = all_topn_results[model_name].get(k, {})
        rows[model_name] = {
            (f"{mb}@{k}" if f"{mb}@{k}" in km else mb): _metric_at_k(km, mb, k)
            for mb in metric_bases
        }
    return pd.DataFrame(rows).T


def _msrs_focus_summary(
    table: pd.DataFrame,
    stakeholder: str,
    dataset: str,
    out_dir: str,
) -> Optional[pd.DataFrame]:
    """MSRS-vs-best-baseline summary for one stakeholder table.

    For every metric column, compares MSRS against the best of all other models
    (baselines + FAS-MOEA), honouring lower-is-better metrics, and reports the
    percentage improvement and whether MSRS wins. Keeps every stakeholder's
    output centred on the MSRS comparison.
    """
    if "MSRS" not in table.index:
        return None

    others = table.drop(index="MSRS")
    if others.empty:
        return None

    rows = {}
    for col in table.columns:
        base = col.split("@")[0]
        lower_better = base in LOWER_IS_BETTER
        msrs_val = float(table.loc["MSRS", col])
        comp = others[col].dropna()
        if comp.empty:
            continue
        best_model = comp.idxmin() if lower_better else comp.idxmax()
        best_val = float(comp.loc[best_model])

        if lower_better:
            wins = msrs_val <= best_val
            improvement = (best_val - msrs_val) / abs(best_val) * 100 if best_val != 0 else 0.0
        else:
            wins = msrs_val >= best_val
            improvement = (msrs_val - best_val) / abs(best_val) * 100 if best_val != 0 else 0.0

        rows[col] = {
            "MSRS": round(msrs_val, 4),
            "Best baseline": round(best_val, 4),
            "Best model": best_model,
            "MSRS improvement %": round(improvement, 2),
            "MSRS wins": bool(wins),
        }

    if not rows:
        return None

    summary = pd.DataFrame(rows).T
    dataset_label = dataset.upper().replace("-", " ")
    _print_table(summary, f"MSRS vs Best Baseline — {stakeholder.capitalize()} Stakeholder ({dataset_label})")
    _save_table(summary, f"msrs_vs_baselines_{stakeholder}_{dataset}", out_dir=out_dir)
    return summary


def _build_tables(
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]],
    dataset: str,
    out_dir: str,
) -> Dict[str, pd.DataFrame]:
    """Build, print, and save one table per stakeholder (consumer/producer/system).

    Also emits the paper's original Table 3 (accuracy) and Table 4
    (beyond-accuracy) as subsets of the consumer stakeholder, for continuity.
    """
    # Preserve a stable, paper-like row order
    order = [m for m in BASELINE_ORDER if m in all_topn_results]
    if "MSRS" in all_topn_results:
        order.append("MSRS")

    dataset_label = dataset.upper().replace("-", " ")

    # ---- Per-stakeholder tables (all metrics for each stakeholder) ----
    consumer_tbl = _stakeholder_table(all_topn_results, order, CONSUMER_METRICS)
    producer_tbl = _stakeholder_table(all_topn_results, order, PRODUCER_METRICS)
    system_tbl = _stakeholder_table(all_topn_results, order, SYSTEM_METRICS)

    _print_table(consumer_tbl, f"Consumer-Stakeholder Metrics @10 ({dataset_label})")
    _print_table(producer_tbl, f"Producer-Stakeholder Metrics @10 ({dataset_label})")
    _print_table(system_tbl, f"System-Stakeholder Metrics @10 ({dataset_label})")
    _save_table(consumer_tbl, f"stakeholder_consumer_{dataset}", out_dir=out_dir)
    _save_table(producer_tbl, f"stakeholder_producer_{dataset}", out_dir=out_dir)
    _save_table(system_tbl, f"stakeholder_system_{dataset}", out_dir=out_dir)

    # MSRS-focused comparison summary for each stakeholder (MSRS vs best of all
    # baselines + FAS-MOEA). Skipped automatically if MSRS is not present.
    _msrs_focus_summary(consumer_tbl, "consumer", dataset, out_dir)
    _msrs_focus_summary(producer_tbl, "producer", dataset, out_dir)
    _msrs_focus_summary(system_tbl, "system", dataset, out_dir)

    # ---- Original paper tables (kept for continuity) ----
    table3 = _stakeholder_table(
        all_topn_results, order, ["Precision", "Recall", "NDCG", "MAP", "F1-Score"])
    table4 = _stakeholder_table(
        all_topn_results, order, ["Diversity", "Explainability", "Novelty", "Fairness", "Serendipity"])
    _save_table(table3, f"table3_accuracy_{dataset}", out_dir=out_dir)
    _save_table(table4, f"table4_beyond_accuracy_{dataset}", out_dir=out_dir)

    return {
        "consumer": consumer_tbl,
        "producer": producer_tbl,
        "system": system_tbl,
    }


def run_full_comparison(
    dataset: str,
    train_df: pd.DataFrame,
    items_df: pd.DataFrame,
    ground_truth: Dict[int, Set[int]],
    user_train_histories: Dict[int, List[int]],
    out_dir: str,
    msrs_recs: Optional[Dict[int, List[int]]] = None,
    msrs_predicted_ratings: Optional[Dict[int, Dict[int, float]]] = None,
    n_recommend: int = 30,
    pop_size: int = 50,
    n_generations: int = 100,
    seed: int = 42,
    make_figures: bool = True,
) -> Dict[str, Dict[int, Dict[str, float]]]:
    """
    Core comparison routine shared by main.py and the standalone CLI.

    Fits all baselines + FAS-MOEA on ``train_df`` (id-space), evaluates them and
    (optionally) a pre-computed MSRS recommendation dict against ``ground_truth``,
    then writes Tables 3/4, raw pickles, and figures into ``out_dir``.

    Returns all_topn_results.
    """
    os.makedirs(os.path.join(out_dir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
    predictions_dir = os.path.join(out_dir, "predictions")
    os.makedirs(predictions_dir, exist_ok=True)

    test_user_ids = list(ground_truth.keys())
    print(f"      Users: {len(user_train_histories):,}  |  Test users: {len(test_user_ids):,}")
    print(f"      Train ratings: {len(train_df):,}")

    evaluator, topn_eval = build_evaluator(
        train_df, items_df, ground_truth, user_train_histories
    )

    models = build_models(pop_size, n_generations, n_recommend, seed)

    print("  Training and evaluating baselines + FAS-MOEA ...")
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]] = {}

    for model_name, model in models.items():
        t0 = time.time()
        print(f"    -> {model_name} ...", end=" ", flush=True)
        model.fit(train_df, items_df)
        recs, pred_r = model.recommend_all(
            test_user_ids, n=n_recommend, user_histories=user_train_histories
        )

        safe_model_name = model_name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus").lower()
        rec_path = os.path.join(predictions_dir, f"{safe_model_name}_recommendations.json")
        with open(rec_path, "w", encoding="utf-8") as f:
            json.dump({str(k): [int(i) for i in v] for k, v in recs.items()}, f, indent=2)

        topn_res = topn_eval.evaluate_all(recs, predicted_ratings=pred_r)
        all_topn_results[model_name] = topn_res
        print(f"done ({time.time() - t0:.0f}s)  F1@10={topn_res[10].get('F1-Score', 0):.4f}  "
              f"Fairness@10={topn_res[10].get('Fairness', 0):.4f}")

    # MSRS (pre-computed elsewhere; passed in id-space)
    if msrs_recs:
        print("    -> MSRS ...", end=" ", flush=True)
        msrs_topn = topn_eval.evaluate_all(msrs_recs, predicted_ratings=msrs_predicted_ratings)
        all_topn_results["MSRS"] = msrs_topn
        print(f"done  F1@10={msrs_topn[10].get('F1-Score', 0):.4f}  "
              f"Fairness@10={msrs_topn[10].get('Fairness', 0):.4f}")

    # Tables
    _build_tables(all_topn_results, dataset, out_dir)

    # Raw pickles (per-dataset)
    import pickle
    with open(os.path.join(out_dir, f"topn_results_{dataset}.pkl"), "wb") as f:
        pickle.dump(all_topn_results, f)

    if make_figures:
        try:
            from plot_results import generate_all_figures
            generate_all_figures(dataset, all_topn_results, out_dir=out_dir)
        except Exception as e:
            print(f"  WARNING: figure generation failed: {e}")

    print(f"\n  Comparison complete for {dataset} -> {out_dir}")
    return all_topn_results


# ---------------------------------------------------------------------------
# Standalone experiment (baselines + FAS-MOEA only, optional MSRS from JSON)
# ---------------------------------------------------------------------------

def run_experiment(
    dataset: str,
    msrs_recs_path: Optional[str],
    n_recommend: int = 30,
    pop_size: int = 50,
    n_generations: int = 100,
    seed: int = 42,
    verbose: bool = True,
) -> None:
    """
    Standalone entry point that loads its own split from the raw dataset files.
    For the full MSRS + FAS-MOEA + baselines pipeline on both datasets, run
    ``python main.py`` instead.
    """
    loader = LOADERS.get(dataset)
    if loader is None:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose: {list(LOADERS)}")

    print(f"\n[1/2] Loading {dataset} ...")
    ratings_df, items_df = loader(DATA_DIR)
    test_frac = 0.2 if dataset == "ml-100k" else 0.25
    train_df, ground_truth, user_train_histories = split_train_test(
        ratings_df, test_frac=test_frac, seed=seed
    )

    msrs_recs_path = msrs_recs_path or os.path.join(RESULTS_DIR, "msrs_recs.json")
    msrs_recs = load_msrs_results(msrs_recs_path)
    if msrs_recs is None:
        print(f"  (no MSRS results at {msrs_recs_path} — running baselines + FAS-MOEA only)")

    out_dir = os.path.join(RESULTS_DIR, dataset)
    print("[2/2] Running comparison ...")
    run_full_comparison(
        dataset=dataset,
        train_df=train_df,
        items_df=items_df,
        ground_truth=ground_truth,
        user_train_histories=user_train_histories,
        out_dir=out_dir,
        msrs_recs=msrs_recs,
        n_recommend=n_recommend,
        pop_size=pop_size,
        n_generations=n_generations,
        seed=seed,
    )
    print(f"\n✓ Experiment complete for {dataset}.")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FAS-MOEA vs Baselines comparison")
    parser.add_argument("--dataset", choices=list(LOADERS), default="ml-100k")
    parser.add_argument("--msrs_results", default=None,
                        help="Path to MSRS recommendations JSON ({user_id: [item_ids]})")
    parser.add_argument("--pop_size", type=int, default=50)
    parser.add_argument("--n_generations", type=int, default=100)
    parser.add_argument("--n_recommend", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_experiment(
        dataset=args.dataset,
        msrs_recs_path=args.msrs_results,
        n_recommend=args.n_recommend,
        pop_size=args.pop_size,
        n_generations=args.n_generations,
        seed=args.seed,
    )
