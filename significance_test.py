"""
significance_test.py
====================
Paired statistical tests of every baseline against OMNI-BAR.

For each (metric, cutoff, baseline) the per-user scores of OMNI-BAR and the baseline
are paired over the users both models scored, then compared with:

  * a paired t-test (``scipy.stats.ttest_rel``) — parametric, assumes the
    per-user differences are roughly normal;
  * a Wilcoxon signed-rank test (``scipy.stats.wilcoxon``) — non-parametric,
    the safer read when that assumption is shaky, which it often is for
    per-user ranking metrics.

Both are reported so the conclusion does not rest on the normality assumption.

Only metrics that decompose to one value per user can be paired this way (see
``evaluation.stakeholder_metrics.PAIRED_TESTABLE_METRICS``): Precision, Recall,
F1, MAP, NDCG, Novelty, Serendipity, Genre Entropy, ILD, and DOPM. Catalog
Coverage, Fairness, and the Gini / divergence indices are computed across the
whole user population at once — a single number per model, with no per-user
decomposition — so no paired test applies to them and they are omitted here.

Usage
-----
    python significance_test.py --dataset ml-100k

Reads ``results/<dataset>/peruser_results_<dataset>.pkl`` (written by
compare_models.py) and writes ``results/<dataset>/tables/significance_<ds>.csv``.
"""

from __future__ import annotations

import argparse
import os
import pickle
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

PROPOSED = "OMNI-BAR"
ALPHA = 0.05


def _paired_vectors(
    proposed: Dict[int, float],
    baseline: Dict[int, float],
) -> tuple:
    """Align two per-user score dicts onto their common users."""
    common = sorted(set(proposed) & set(baseline))
    if not common:
        return np.array([]), np.array([])
    return (
        np.array([proposed[u] for u in common], dtype=float),
        np.array([baseline[u] for u in common], dtype=float),
    )


def _test_pair(a: np.ndarray, b: np.ndarray) -> dict:
    """Run both paired tests on aligned score vectors ``a`` (OMNI-BAR) and ``b``."""
    result = {
        "n_users": len(a),
        "omnibar_mean": float(np.mean(a)) if len(a) else float("nan"),
        "baseline_mean": float(np.mean(b)) if len(b) else float("nan"),
        "mean_difference": float(np.mean(a - b)) if len(a) else float("nan"),
        "t_stat": float("nan"),
        "t_pvalue": float("nan"),
        "wilcoxon_stat": float("nan"),
        "wilcoxon_pvalue": float("nan"),
    }
    if len(a) < 2:
        return result

    # Identical vectors have zero variance, and Wilcoxon rejects an all-zero
    # difference outright; both mean "no measurable difference", not an error.
    if np.allclose(a, b):
        result["t_pvalue"] = 1.0
        result["wilcoxon_pvalue"] = 1.0
        return result

    t_stat, t_p = stats.ttest_rel(a, b)
    result["t_stat"], result["t_pvalue"] = float(t_stat), float(t_p)

    try:
        w_stat, w_p = stats.wilcoxon(a, b)
        result["wilcoxon_stat"], result["wilcoxon_pvalue"] = float(w_stat), float(w_p)
    except ValueError:
        # Raised when every pairwise difference is zero after filtering.
        result["wilcoxon_pvalue"] = 1.0

    return result


def run_significance_tests(
    dataset: str,
    all_peruser_results: Dict[str, Dict[int, Dict[str, Dict[int, float]]]],
    out_dir: Optional[str] = None,
    alpha: float = ALPHA,
) -> pd.DataFrame:
    """Compare every baseline against OMNI-BAR and write the results to CSV.

    ``all_peruser_results`` is ``{model: {k: {metric_key: {user_id: value}}}}``,
    as produced by ``TopNEvaluator.evaluate_per_user_all``.
    """
    out_dir = out_dir or os.path.join(RESULTS_DIR, dataset)

    if PROPOSED not in all_peruser_results:
        print(f"  [significance] No {PROPOSED} results — skipping paired tests.")
        return pd.DataFrame()

    proposed_results = all_peruser_results[PROPOSED]
    baselines = [m for m in all_peruser_results if m != PROPOSED]

    rows: List[dict] = []
    for k in sorted(proposed_results):
        for metric_key, proposed_scores in proposed_results[k].items():
            for baseline in baselines:
                baseline_scores = all_peruser_results[baseline].get(k, {}).get(metric_key)
                if not baseline_scores:
                    continue

                a, b = _paired_vectors(proposed_scores, baseline_scores)
                result = _test_pair(a, b)

                rows.append({
                    "Dataset": dataset,
                    "K": k,
                    "Metric": metric_key.split("@")[0],
                    "MetricKey": metric_key,
                    "Baseline": baseline,
                    "Comparison": f"{PROPOSED} vs {baseline}",
                    **result,
                    "omnibar_better": result["mean_difference"] > 0,
                    "significant_ttest": result["t_pvalue"] < alpha,
                    "significant_wilcoxon": result["wilcoxon_pvalue"] < alpha,
                })

    df = pd.DataFrame(rows)
    path = os.path.join(out_dir, "tables", f"significance_{dataset}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  Saved {path}  ({len(df):,} comparisons)")

    _print_summary(df, dataset, alpha)
    return df


def _print_summary(df: pd.DataFrame, dataset: str, alpha: float, k: int = 10) -> None:
    """Print the @k slice: which metrics OMNI-BAR wins, and whether significantly."""
    if df.empty:
        return
    at_k = df[df["K"] == k]
    if at_k.empty:
        return

    print(f"\n{'=' * 78}")
    print(f"  Paired significance vs {PROPOSED} @{k} — {dataset.upper()}  (alpha={alpha})")
    print(f"{'=' * 78}")
    print(f"  {'Metric':<16}{'Baseline':<12}{'OMNI-BAR':>9}{'Base':>9}{'Diff':>10}"
          f"{'t-p':>10}{'W-p':>10}  sig")
    for _, r in at_k.iterrows():
        sig = "**" if (r["significant_ttest"] and r["significant_wilcoxon"]) else \
              "*" if (r["significant_ttest"] or r["significant_wilcoxon"]) else ""
        print(f"  {r['Metric']:<16}{r['Baseline']:<12}"
              f"{r['omnibar_mean']:>9.4f}{r['baseline_mean']:>9.4f}"
              f"{r['mean_difference']:>+10.4f}"
              f"{r['t_pvalue']:>10.2e}{r['wilcoxon_pvalue']:>10.2e}  {sig}")
    print("  ** significant under both tests, * under one")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paired significance tests of each baseline against OMNI-BAR.")
    parser.add_argument("--dataset", default="ml-100k", choices=["ml-100k", "ml-1m"])
    parser.add_argument("--alpha", type=float, default=ALPHA)
    args = parser.parse_args()

    out_dir = os.path.join(RESULTS_DIR, args.dataset)
    path = os.path.join(out_dir, f"peruser_results_{args.dataset}.pkl")
    if not os.path.exists(path):
        print(f"\nNo per-user results at {path}")
        print(f"Run first:  python compare_models.py --dataset {args.dataset}")
        raise SystemExit(1)

    with open(path, "rb") as f:
        all_peruser_results = pickle.load(f)

    run_significance_tests(args.dataset, all_peruser_results,
                           out_dir=out_dir, alpha=args.alpha)
    print("\nDone.")


if __name__ == "__main__":
    main()
