"""
compare_models.py
=================
Orchestrates the comparison of OMNI-BAR against the three two-sided fairness
re-ranking baselines: FairRec, FairRec+ and CPFair. Every baseline wraps its
paper's official
implementation (see ``external/README.md``) and is trained on the same split,
with the same seed, the same candidate generation, and the same top-K
evaluation, so the only difference between them is the model.

Usage
-----
    python compare_models.py --dataset ml-100k
    python compare_models.py --dataset ml-1m
    python compare_models.py --dataset ml-100k --omnibar_results results/omnibar_recs.json

Set ``BASELINE_EPOCHS`` to override every baseline's epoch budget at once
(useful for quick runs — these are CPU-only full-graph GNNs).

Outputs, written under ``results/<dataset>/``
---------------------------------------------
tables/
    stakeholder_{consumer,producer,system}_<ds>.csv  per-stakeholder metrics @10
    accuracy_<ds>.csv / beyond_accuracy_<ds>.csv     consumer metric splits @10
    omnibar_vs_baselines_{...}_<ds>.csv                 OMNI-BAR vs best baseline
    all_metrics_<ds>.csv                             every metric at every cutoff
    significance_<ds>.csv                            paired tests vs OMNI-BAR
figures/    the 13 comparison plots (see plot_results.py)
predictions/<model>_recommendations.json
topn_results_<ds>.pkl, peruser_results_<ds>.pkl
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

import yaml

from baselines import (
    MOEAMIAE,
    PMOEA,
    BPR, BaseScores, CPFair, FairRec, FairRecPlus, FairSort, LightGCL, LightGCN,
    NeuMF, PMMF, PureNCF,
)
from baselines.base_recommender import BaseRecommender
from evaluation import Evaluator, TopNEvaluator, derive_interaction_hours
from evaluation import (
    CONSUMER_METRICS, CONSUMER_ACCURACY_METRICS, CONSUMER_BEYOND_METRICS,
    PRODUCER_METRICS, SYSTEM_METRICS, LOWER_IS_BETTER,
)

CONFIG_DIR = os.path.join(BASE_DIR, "configs")

#: The proposed model's row name, and the prefix shared by its selector variants
#: (e.g. "OMNI-BAR (KS)": same Pareto fronts, Kalai-Smorodinsky selector).
PROPOSED = "OMNI-BAR"


def _is_proposed(name: str) -> bool:
    return name == PROPOSED or name.startswith(PROPOSED + " (")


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
# OMNI-BAR result loading
# ---------------------------------------------------------------------------

def load_msrs_results(path: str) -> Optional[Dict[int, List[int]]]:
    """Load pre-computed OMNI-BAR recommendation lists from a JSON file."""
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

# Display order — baselines first, then OMNI-BAR (added separately after evaluation)
#: Baselines to run. ``SKIP_BASELINES`` (comma-separated names) drops rows from
#: this list without editing code -- e.g. SKIP_BASELINES="P-MMF" for a run where
#: P-MMF's identity-provider cost (~64 s/user) is prohibitive.
BASELINE_ORDER = [
    b for b in ["Pure NCF", "BPR", "NeuMF", "LightGCN", "LightGCL",
                "FairRec", "FairRec+", "CPFair", "P-MMF", "FairSort", "MOEA-MIAE", "PMOEA"]
    if b not in {
        x.strip() for x in os.environ.get("SKIP_BASELINES", "").split(",") if x.strip()
    }
]

#: Adapter class per baseline; each wraps that paper's official implementation.
BASELINE_CLASSES = {
    "Pure NCF": PureNCF,
    "BPR": BPR,
    "NeuMF": NeuMF,
    "LightGCN": LightGCN,
    "LightGCL": LightGCL,
    "FairRec": FairRec,
    "FairRec+": FairRecPlus,
    "CPFair": CPFair,
    "P-MMF": PMMF,
    "FairSort": FairSort,
    "MOEA-MIAE": MOEAMIAE,
    "PMOEA": PMOEA,
}

#: Baselines that LEARN their own model from the interaction graph, rather than
#: re-ranking the shared NCF scores. They take no ``base_scores`` argument, and
#: their hyperparameters are passed flat from the config's ``params``/top level.
LEARNER_BASELINES = {"BPR", "NeuMF", "LightGCN", "LightGCL"}

#: Config file stem per baseline (names contain characters YAML paths can't use).
BASELINE_CONFIG_STEM = {
    "Pure NCF": "purencf",
    "BPR": "bpr",
    "NeuMF": "neumf",
    "LightGCN": "lightgcn",
    "LightGCL": "lightgcl",
    "FairRec": "fairrec",
    "FairRec+": "fairrecplus",
    "CPFair": "cpfair",
    "P-MMF": "pmmf",
    "FairSort": "fairsort",
    "MOEA-MIAE": "moea_miae",
    "PMOEA": "pmoea",
}


def load_baseline_config(name: str) -> dict:
    """Load ``configs/<name>.yaml`` — the official hyperparameters per baseline."""
    stem = BASELINE_CONFIG_STEM.get(name, name.lower())
    path = os.path.join(CONFIG_DIR, f"{stem}.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_models(
    n_recommend: int = 30,
    seed: int = 42,
    base_scores: Optional[BaseScores] = None,
) -> Dict[str, BaseRecommender]:
    """Instantiate all five baselines from their config files.

    Every model gets the same seed, the same recommendation-list length, and the
    same base relevance scores, so the only thing that differs between them —
    and between them and OMNI-BAR — is the re-ranking strategy.

    ``base_scores`` carries the NCF relevance matrix that OMNI-BAR also re-ranks.
    It is required: all three baselines are re-rankers, not learners.
    """
    models: Dict[str, BaseRecommender] = {}
    for name in BASELINE_ORDER:
        cfg = load_baseline_config(name)
        params = dict(cfg.get("params", {}))
        common = dict(n_recommend=n_recommend, seed=seed)

        if name in ("LightGCN", "BPR"):
            # SELFRec-style config: shared training settings live at the top level.
            models[name] = BASELINE_CLASSES[name](
                model_params=params,
                emb_size=cfg["emb_size"],
                max_epoch=cfg["max_epoch"],
                batch_size=cfg["batch_size"],
                lr=cfg["lr"],
                reg=cfg["reg"],
                val_frac=cfg["val_frac"],
                **common,
            )
        elif name in LEARNER_BASELINES:
            # LightGCL takes its hyperparameters flat.
            models[name] = BASELINE_CLASSES[name](**params, **common)
        else:
            # Re-rankers all need the shared NCF relevance matrix.
            models[name] = BASELINE_CLASSES[name](base_scores=base_scores, **common, **params)
    return models


def build_evaluator(
    train_df: pd.DataFrame,
    items_df: pd.DataFrame,
    ground_truth: Dict[int, Set[int]],
    user_train_histories: Dict[int, List[int]],
) -> Tuple[Evaluator, TopNEvaluator]:
    """Build the shared Evaluator + TopNEvaluator for one dataset split."""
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
    """OMNI-BAR-vs-best-baseline summary for one stakeholder table.

    For every metric column, compares OMNI-BAR against the best of all other models
    baselines, honouring lower-is-better metrics, and reports the
    percentage improvement and whether OMNI-BAR wins. Keeps every stakeholder's
    output centred on the OMNI-BAR comparison.
    """
    if "OMNI-BAR" not in table.index:
        return None

    # Baselines only: OMNI-BAR's own selector variants are not rivals here.
    others = table.drop(index=[m for m in table.index if _is_proposed(m)])
    if others.empty:
        return None

    rows = {}
    for col in table.columns:
        base = col.split("@")[0]
        lower_better = base in LOWER_IS_BETTER
        omnibar_val = float(table.loc["OMNI-BAR", col])
        comp = others[col].dropna()
        if comp.empty:
            continue
        best_model = comp.idxmin() if lower_better else comp.idxmax()
        best_val = float(comp.loc[best_model])

        if lower_better:
            wins = omnibar_val <= best_val
            improvement = (best_val - omnibar_val) / abs(best_val) * 100 if best_val != 0 else 0.0
        else:
            wins = omnibar_val >= best_val
            improvement = (omnibar_val - best_val) / abs(best_val) * 100 if best_val != 0 else 0.0

        rows[col] = {
            "OMNI-BAR": round(omnibar_val, 4),
            "Best baseline": round(best_val, 4),
            "Best model": best_model,
            "OMNI-BAR improvement %": round(improvement, 2),
            "OMNI-BAR wins": bool(wins),
        }

    if not rows:
        return None

    summary = pd.DataFrame(rows).T
    dataset_label = dataset.upper().replace("-", " ")
    _print_table(summary, f"OMNI-BAR vs Best Baseline — {stakeholder.capitalize()} Stakeholder ({dataset_label})")
    _save_table(summary, f"omnibar_vs_baselines_{stakeholder}_{dataset}", out_dir=out_dir)
    return summary


def _selector_comparison(
    table: pd.DataFrame,
    stakeholder: str,
    dataset: str,
    out_dir: str,
) -> Optional[pd.DataFrame]:
    """Head-to-head of OMNI-BAR's Pareto-front selectors for one stakeholder table.

    Every variant row (e.g. "OMNI-BAR (KS)") is compared with "OMNI-BAR", the
    existing closest-to-ideal heuristic. Both pick from the same NSGA-II fronts,
    so any difference here is due to the selection rule alone.
    """
    variants = [m for m in table.index if _is_proposed(m) and m != PROPOSED]
    if PROPOSED not in table.index or not variants:
        return None

    rows = []
    for variant in variants:
        for col in table.columns:
            lower_better = col.split("@")[0] in LOWER_IS_BETTER
            base_val = float(table.loc[PROPOSED, col])
            var_val = float(table.loc[variant, col])
            diff = var_val - base_val
            change = diff / abs(base_val) * 100 if base_val != 0 else 0.0
            rows.append({
                "Metric": col,
                "Selector": variant,
                f"{PROPOSED} (existing)": round(base_val, 4),
                "Variant": round(var_val, 4),
                "Difference": round(diff, 4),
                "Change %": round(change, 2),
                "Lower is better": lower_better,
                "Variant better": bool(diff < 0 if lower_better else diff > 0),
            })

    summary = pd.DataFrame(rows).set_index("Metric")
    dataset_label = dataset.upper().replace("-", " ")
    _print_table(summary, f"Pareto selector head-to-head — {stakeholder.capitalize()} "
                          f"Stakeholder ({dataset_label})")
    _save_table(summary, f"selector_comparison_{stakeholder}_{dataset}", out_dir=out_dir)
    return summary


def _build_tables(
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]],
    dataset: str,
    out_dir: str,
) -> Dict[str, pd.DataFrame]:
    """Build, print, and save one table per stakeholder (consumer/producer/system).

    Also emits the accuracy / beyond-accuracy splits of the consumer stakeholder
    and a long-format CSV holding every metric at every cutoff.
    """
    # Preserve a stable, paper-like row order
    order = [m for m in BASELINE_ORDER if m in all_topn_results]
    if "OMNI-BAR" in all_topn_results:
        order.append("OMNI-BAR")
    # Selector variants of OMNI-BAR (same fronts, different selection rule).
    order += sorted(m for m in all_topn_results if _is_proposed(m) and m != PROPOSED)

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

    # OMNI-BAR-focused comparison summary for each stakeholder (OMNI-BAR vs best of all
    # baselines). Skipped automatically if OMNI-BAR is not present.
    _msrs_focus_summary(consumer_tbl, "consumer", dataset, out_dir)
    _msrs_focus_summary(producer_tbl, "producer", dataset, out_dir)
    _msrs_focus_summary(system_tbl, "system", dataset, out_dir)

    # Existing heuristic vs Kalai-Smorodinsky (and any other selector variant).
    _selector_comparison(consumer_tbl, "consumer", dataset, out_dir)
    _selector_comparison(producer_tbl, "producer", dataset, out_dir)
    _selector_comparison(system_tbl, "system", dataset, out_dir)

    # ---- Accuracy / beyond-accuracy splits at @10 ----
    accuracy_tbl = _stakeholder_table(all_topn_results, order, CONSUMER_ACCURACY_METRICS)
    beyond_tbl = _stakeholder_table(all_topn_results, order, CONSUMER_BEYOND_METRICS)
    _save_table(accuracy_tbl, f"accuracy_{dataset}", out_dir=out_dir)
    _save_table(beyond_tbl, f"beyond_accuracy_{dataset}", out_dir=out_dir)

    # ---- Every metric at every cutoff, long format ----
    _save_all_metrics_csv(all_topn_results, order, dataset, out_dir)

    return {
        "consumer": consumer_tbl,
        "producer": producer_tbl,
        "system": system_tbl,
    }


def _save_all_metrics_csv(
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]],
    order: List[str],
    dataset: str,
    out_dir: str,
) -> pd.DataFrame:
    """Write one long-format CSV holding every model/cutoff/metric value."""
    rows = []
    for model_name in order:
        for k, metrics_at_k in sorted(all_topn_results[model_name].items()):
            for metric_key, value in metrics_at_k.items():
                base = metric_key.split("@")[0]
                rows.append({
                    "Model": model_name,
                    "K": k,
                    "Metric": base,
                    "MetricKey": metric_key,
                    "Value": value,
                })
    df = pd.DataFrame(rows)
    path = os.path.join(out_dir, "tables", f"all_metrics_{dataset}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  Saved {path}  ({len(df):,} rows)")
    return df


def run_full_comparison(
    dataset: str,
    train_df: pd.DataFrame,
    items_df: pd.DataFrame,
    ground_truth: Dict[int, Set[int]],
    user_train_histories: Dict[int, List[int]],
    out_dir: str,
    omnibar_recs: Optional[Dict[int, List[int]]] = None,
    omnibar_predicted_ratings: Optional[Dict[int, Dict[int, float]]] = None,
    extra_omnibar: Optional[Dict[str, Tuple[Dict[int, List[int]], Dict[int, Dict[int, float]]]]] = None,
    n_recommend: int = 30,
    seed: int = 42,
    make_figures: bool = True,
    base_scores: Optional[BaseScores] = None,
) -> Dict[str, Dict[int, Dict[str, float]]]:
    """
    Core comparison routine shared by main.py and the standalone CLI.

    Fits all three baselines on ``train_df`` (id-space), evaluates them and
    (optionally) a pre-computed OMNI-BAR recommendation dict against ``ground_truth``,
    then writes tables, CSVs, raw pickles, significance tests, and figures into
    ``out_dir``.

    ``extra_omnibar`` maps a variant name (e.g. "OMNI-BAR (KS)") to its
    (recs, predicted_ratings): the same OMNI-BAR run with a different Pareto-front
    selector. Each is evaluated as its own row and tested against OMNI-BAR.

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

    models = build_models(n_recommend, seed, base_scores=base_scores)

    print("  Training and evaluating baselines ...")
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]] = {}
    all_peruser_results: Dict[str, Dict[int, Dict[str, Dict[int, float]]]] = {}

    for model_name, model in models.items():
        t0 = time.time()
        print(f"    -> {model_name} ...", end=" ", flush=True)
        model.fit(train_df, items_df)
        recs, pred_r = model.recommend_all(
            test_user_ids, n=n_recommend, user_histories=user_train_histories
        )

        rec_path = os.path.join(predictions_dir, f"{model_name.lower()}_recommendations.json")
        with open(rec_path, "w", encoding="utf-8") as f:
            json.dump({str(k): [int(i) for i in v] for k, v in recs.items()}, f, indent=2)

        all_topn_results[model_name] = topn_eval.evaluate_all(recs, predicted_ratings=pred_r)
        all_peruser_results[model_name] = topn_eval.evaluate_per_user_all(
            recs, predicted_ratings=pred_r)
        print(f"done ({time.time() - t0:.0f}s)  "
              f"F1@10={all_topn_results[model_name][10].get('F1@10', 0):.4f}  "
              f"Fairness@10={all_topn_results[model_name][10].get('Fairness@10', 0):.4f}")

    # OMNI-BAR (pre-computed elsewhere; passed in id-space)
    if omnibar_recs:
        print("    -> OMNI-BAR ...", end=" ", flush=True)
        all_topn_results["OMNI-BAR"] = topn_eval.evaluate_all(
            omnibar_recs, predicted_ratings=omnibar_predicted_ratings)
        all_peruser_results["OMNI-BAR"] = topn_eval.evaluate_per_user_all(
            omnibar_recs, predicted_ratings=omnibar_predicted_ratings)
        print(f"done  F1@10={all_topn_results['OMNI-BAR'][10].get('F1@10', 0):.4f}  "
              f"Fairness@10={all_topn_results['OMNI-BAR'][10].get('Fairness@10', 0):.4f}")

    for variant, (v_recs, v_pred) in (extra_omnibar or {}).items():
        if not v_recs:
            continue
        print(f"    -> {variant} ...", end=" ", flush=True)
        all_topn_results[variant] = topn_eval.evaluate_all(v_recs, predicted_ratings=v_pred)
        all_peruser_results[variant] = topn_eval.evaluate_per_user_all(
            v_recs, predicted_ratings=v_pred)
        print(f"done  F1@10={all_topn_results[variant][10].get('F1@10', 0):.4f}  "
              f"Fairness@10={all_topn_results[variant][10].get('Fairness@10', 0):.4f}")

    # Tables + long-format CSV
    _build_tables(all_topn_results, dataset, out_dir)

    # Raw pickles (per-dataset)
    import pickle
    with open(os.path.join(out_dir, f"topn_results_{dataset}.pkl"), "wb") as f:
        pickle.dump(all_topn_results, f)
    with open(os.path.join(out_dir, f"peruser_results_{dataset}.pkl"), "wb") as f:
        pickle.dump(all_peruser_results, f)

    # Paired significance tests of every baseline against OMNI-BAR
    if "OMNI-BAR" in all_peruser_results:
        try:
            from significance_test import run_significance_tests
            run_significance_tests(dataset, all_peruser_results, out_dir=out_dir)
        except Exception as e:
            print(f"  WARNING: significance testing failed: {e}")

    if make_figures:
        try:
            from plot_results import generate_all_figures
            generate_all_figures(dataset, all_topn_results, out_dir=out_dir)
        except Exception as e:
            print(f"  WARNING: figure generation failed: {e}")

    print(f"\n  Comparison complete for {dataset} -> {out_dir}")
    return all_topn_results


# ---------------------------------------------------------------------------
# Standalone experiment (baselines only, optional OMNI-BAR loaded from JSON)
# ---------------------------------------------------------------------------

def run_experiment(
    dataset: str,
    omnibar_recs_path: Optional[str],
    n_recommend: int = 30,
    seed: int = 42,
    verbose: bool = True,
) -> None:
    """
    Standalone entry point that loads its own split from the raw dataset files.
    For the full OMNI-BAR + baselines pipeline on both datasets, run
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

    omnibar_recs_path = omnibar_recs_path or os.path.join(RESULTS_DIR, "omnibar_recs.json")
    omnibar_recs = load_msrs_results(omnibar_recs_path)
    if omnibar_recs is None:
        print(f"  (no OMNI-BAR results at {omnibar_recs_path} — running baselines only)")

    out_dir = os.path.join(RESULTS_DIR, dataset)
    print("[2/2] Running comparison ...")
    run_full_comparison(
        dataset=dataset,
        train_df=train_df,
        items_df=items_df,
        ground_truth=ground_truth,
        user_train_histories=user_train_histories,
        out_dir=out_dir,
        omnibar_recs=omnibar_recs,
        n_recommend=n_recommend,
        seed=seed,
    )
    print(f"\n[OK] Experiment complete for {dataset}.")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OMNI-BAR vs baselines comparison")
    parser.add_argument("--dataset", choices=list(LOADERS), default="ml-100k")
    parser.add_argument("--omnibar_results", default=None,
                        help="Path to OMNI-BAR recommendations JSON ({user_id: [item_ids]})")
    parser.add_argument("--n_recommend", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_experiment(
        dataset=args.dataset,
        omnibar_recs_path=args.omnibar_results,
        n_recommend=args.n_recommend,
        seed=args.seed,
    )
