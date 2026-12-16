"""
recompute_metrics.py
====================
Recompute the evaluation metrics for EVERY model from the recommendation lists
already saved in ``results/<dataset>/predictions/*_recommendations.json``, then
refresh the tables, the pickles, the figures and the significance tests.

No model is trained and no model is run. This exists so a metric added after a
long run can be backfilled onto that run's results in seconds instead of hours.

It is safe to re-run: the split is rebuilt deterministically (``SEED = 42``,
``TEST_FRAC`` from main.py) and the item features come from ``build_item_features``
(TruncatedSVD, ``random_state=42``), so it reproduces the exact context the
original run used.

Usage
-----
    python recompute_metrics.py                    # every dataset under results/
    python recompute_metrics.py --dataset ml-100k
    python recompute_metrics.py --dataset ml-100k --verify-only
"""

import argparse
import glob
import json
import os
import pickle

import pandas as pd

import main as M
from compare_models import _build_tables, build_evaluator
from data_loader import MovieLensData
from evaluation.topn_evaluator import TOP_N_VALUES
from plot_results import generate_all_figures
from significance_test import run_significance_tests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

#: prediction-file stem -> display name used in every table, figure and pickle.
STEM_TO_MODEL = {
    "pure ncf": "Pure NCF", "bpr": "BPR", "neumf": "NeuMF",
    "lightgcn": "LightGCN", "lightgcl": "LightGCL",
    "fairrec": "FairRec", "fairrec+": "FairRec+", "cpfair": "CPFair",
    "p-mmf": "P-MMF", "pmmf": "P-MMF", "fairsort": "FairSort", "omnibar": "OMNI-BAR", "omnibar_ks": "OMNI-BAR (KS)", "msrs": "OMNI-BAR",   # legacy pre-rename files
}


def load_predictions(dataset, data):
    """Load every saved recommendation list, converting OMNI-BAR out of idx-space."""
    out = {}
    pattern = os.path.join(RESULTS_DIR, dataset, "predictions", "*_recommendations.json")
    for path in sorted(glob.glob(pattern)):
        stem = os.path.basename(path)[: -len("_recommendations.json")].lower()
        model = STEM_TO_MODEL.get(stem)
        if model is None:
            print(f"  [skip] unrecognised prediction file: {os.path.basename(path)}")
            continue
        with open(path, "r", encoding="utf-8") as f:
            recs = {int(k): v for k, v in json.load(f).items()}
        if stem in ("omnibar", "omnibar_ks", "msrs"):
            # OMNI-BAR writes idx-space; every baseline writes id-space.
            recs = {data.idx2user[u]: [data.idx2item[int(i)] for i in v]
                    for u, v in recs.items()}
        out[model] = recs
    return out


def recompute(dataset, verify_only=False):
    out_dir = os.path.join(RESULTS_DIR, dataset)
    print(f"\n=== Recomputing metrics for {dataset} ===")

    data = MovieLensData(dataset=dataset)
    split = M.build_canonical_split(data, M.TEST_FRAC[dataset])
    items_for_eval = data.items_df.reset_index()[["item_id", "genres"]]
    evaluator, topn_eval = build_evaluator(
        split["train_df_id"], items_for_eval,
        split["ground_truth_id"], split["train_history_id"],
    )

    predictions = load_predictions(dataset, data)
    if not predictions:
        print("  No prediction files found — nothing to do.")
        return
    print(f"  Models found: {', '.join(predictions)}")

    # --- Gate: the split must reproduce the numbers already on disk ----------
    table = os.path.join(out_dir, "tables", f"stakeholder_consumer_{dataset}.csv")
    if os.path.exists(table):
        stored = pd.read_csv(table, index_col=0)
        probe = next(iter(predictions))
        got = topn_eval.evaluate_all(predictions[probe])[10]
        drift = [
            (m, float(stored.loc[probe, m]), float(got[m]))
            for m in ("Precision@10", "NDCG@10")
            if m in stored.columns and probe in stored.index
            and abs(float(stored.loc[probe, m]) - float(got[m])) > 5e-4
        ]
        if drift:
            for m, exp, act in drift:
                print(f"  !! {probe} {m}: stored {exp:.4f} vs recomputed {act:.4f}")
            raise SystemExit(
                "  ABORT: the rebuilt split does not reproduce the stored numbers, so "
                "any backfilled metric would be computed against a different split."
            )
        print(f"  [gate] split verified against {probe}: stored numbers reproduce exactly")
    if verify_only:
        return

    # --- Recompute everything ----------------------------------------------
    all_topn, all_peruser = {}, {}
    for model, recs in predictions.items():
        all_topn[model] = topn_eval.evaluate_all(recs)
        all_peruser[model] = topn_eval.evaluate_per_user_all(recs)
        print(f"  {model:<10} recomputed at K = {TOP_N_VALUES}")

    os.makedirs(os.path.join(out_dir, "tables"), exist_ok=True)
    with open(os.path.join(out_dir, f"topn_results_{dataset}.pkl"), "wb") as f:
        pickle.dump(all_topn, f)
    with open(os.path.join(out_dir, f"peruser_results_{dataset}.pkl"), "wb") as f:
        pickle.dump(all_peruser, f)

    # Reuse the run's own table builder rather than reimplementing it, so the
    # stakeholder tables, the accuracy/beyond splits, the OMNI-BAR-focus summaries
    # and the long-format CSV all stay byte-identical in structure to a real run.
    _build_tables(all_topn, dataset, out_dir)

    generate_all_figures(dataset, all_topn, out_dir=out_dir)
    if "OMNI-BAR" in all_peruser:
        run_significance_tests(dataset, all_peruser, out_dir=out_dir)
    print(f"  Done: {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None, help="ml-100k / ml-1m (default: all found)")
    ap.add_argument("--verify-only", action="store_true",
                    help="only check that the split reproduces the stored numbers")
    args = ap.parse_args()

    if args.dataset:
        datasets = [args.dataset]
    else:
        datasets = [
            d for d in sorted(os.listdir(RESULTS_DIR))
            if d in M.TEST_FRAC
            and os.path.isdir(os.path.join(RESULTS_DIR, d, "predictions"))
        ]
    for ds in datasets:
        recompute(ds, verify_only=args.verify_only)


if __name__ == "__main__":
    main()
