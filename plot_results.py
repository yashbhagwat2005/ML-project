"""
plot_results.py
===============
Generate MSRS-comparison figures (MSRS vs FAS-MOEA vs baselines):

  Figure 5 — Top-n accuracy metric scatter/line plots (Precision, Recall, NDCG, MAP, F1)
  Figure 6 — Top-n beyond-accuracy scatter/line plots (Diversity, Explainability, Novelty, Fairness, Serendipity)

FAS-MOEA-only diagnostics (Pareto fronts, hypervolume evolution) are intentionally
omitted — the focus is MSRS, and every figure here compares all models against it.

Usage
-----
    python plot_results.py --dataset ml-100k
    python plot_results.py --dataset ml-1m

Can also be called programmatically via generate_all_figures().
"""

from __future__ import annotations

import argparse
import math
import os
import pickle
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

TOP_N_VALUES = [5, 10, 15, 20, 25, 30]

# ── Colour / marker / line-style palette ─────────────────────────────────────
MODEL_COLORS = {
    "PMOEA":              "#e41a1c",
    "CHMAOR":             "#ff7f00",
    "MaORA-IMF":          "#a65628",
    "MOREM":              "#984ea3",
    "CMOEA-PeNN":         "#999999",
    "AE-MC+NSGA-II":      "#4daf4a",
    "MOEA-MIAE":          "#f781bf",
    "CrossGCL":           "#377eb8",
    "DCRLRec":            "#1b9e77",
    "FAS-MOEA (Item-CF)": "#d95f02",
    "FAS-MOEA (User-CF)": "#e7298a",
    "MSRS":               "#000000",
}

MODEL_MARKERS = {
    "PMOEA":              "o",
    "CHMAOR":             "s",
    "MaORA-IMF":          "^",
    "MOREM":              "D",
    "CMOEA-PeNN":         "v",
    "AE-MC+NSGA-II":      "P",
    "MOEA-MIAE":          "X",
    "CrossGCL":           "h",
    "DCRLRec":            "*",
    "FAS-MOEA (Item-CF)": "<",
    "FAS-MOEA (User-CF)": ">",
    "MSRS":               "8",
}

LINE_STYLES = {
    "PMOEA":              "--",
    "CHMAOR":             "-.",
    "MaORA-IMF":          ":",
    "MOREM":              "--",
    "CMOEA-PeNN":         "-.",
    "AE-MC+NSGA-II":      ":",
    "MOEA-MIAE":          "--",
    "CrossGCL":           "-.",
    "DCRLRec":            ":",
    "FAS-MOEA (Item-CF)": "-",
    "FAS-MOEA (User-CF)": "-",
    "MSRS":               "-",
}

MODEL_ORDER = [
    "PMOEA", "CHMAOR", "MaORA-IMF", "MOREM", "CMOEA-PeNN",
    "AE-MC+NSGA-II", "MOEA-MIAE", "CrossGCL", "DCRLRec",
    "FAS-MOEA (Item-CF)", "FAS-MOEA (User-CF)", "MSRS",
]


def _style(name: str) -> dict:
    return dict(
        color=MODEL_COLORS.get(name, "grey"),
        marker=MODEL_MARKERS.get(name, "o"),
        linestyle=LINE_STYLES.get(name, "-"),
        linewidth=2.5 if ("FAS-MOEA" in name or name == "MSRS") else 1.5,
        markersize=8 if ("FAS-MOEA" in name or name == "MSRS") else 6,
        zorder=5 if ("FAS-MOEA" in name or name == "MSRS") else 3,
    )


def _lookup(metrics_at_k: dict, metric_base: str, k: int) -> float:
    """
    Try metric keys in priority order:
      1. "Precision@5"  — k-specific key from compute_all_metrics (accuracy metrics)
      2. "Precision"    — static key (used for Diversity, Fairness, etc.)
    """
    for key in (f"{metric_base}@{k}", metric_base):
        if key in metrics_at_k:
            return metrics_at_k[key]
    return float("nan")


# ---------------------------------------------------------------------------
# Core multi-subplot figure generator (Figures 5 & 6)
# ---------------------------------------------------------------------------

def _plot_topn_group(
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]],
    metric_bases: List[str],
    subplot_labels: List[str],
    fig_name: str,
    dataset_label: str,
) -> None:
    """
    One figure with len(metric_bases) subplots, each showing a metric vs top-n.
    metric_bases: base names — _lookup handles both k-specific and static keys.
    """
    os.makedirs(FIG_DIR, exist_ok=True)
    ncols = len(metric_bases)
    fig, axes = plt.subplots(1, ncols, figsize=(4.2 * ncols, 4.2), squeeze=False)
    axes = axes[0]

    for ax_idx, (mb, label) in enumerate(zip(metric_bases, subplot_labels)):
        ax = axes[ax_idx]
        for model_name in MODEL_ORDER:
            if model_name not in all_topn_results:
                continue
            topn_res = all_topn_results[model_name]
            ys = [_lookup(topn_res.get(k, {}), mb, k) for k in TOP_N_VALUES]
            ax.plot(TOP_N_VALUES, ys, label=model_name, **_style(model_name))

        ax.set_xlabel("Top-N", fontsize=11)
        ax.set_ylabel(label, fontsize=11)
        ax.set_xticks(TOP_N_VALUES)
        ax.tick_params(labelsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_title(f"({chr(97 + ax_idx)}) {label}", fontsize=11, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=min(6, len(labels)),
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.14),
        frameon=True,
    )
    fig.suptitle(
        f"{fig_name.replace('_', ' ').title()} — {dataset_label}",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"{fig_name}_{dataset_label.replace(' ', '_').lower()}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Figure 5 — Top-n accuracy metrics
# ---------------------------------------------------------------------------

def plot_figure5(
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]],
    dataset_label: str,
) -> None:
    """Figure 5: Precision, Recall, NDCG, MAP, F1 vs top-n (all models)."""
    _plot_topn_group(
        all_topn_results,
        metric_bases=["Precision", "Recall", "NDCG", "MAP", "F1-Score"],
        subplot_labels=["Precision", "Recall", "NDCG", "MAP", "F1-Score"],
        fig_name="figure5_topn_accuracy",
        dataset_label=dataset_label,
    )


# ---------------------------------------------------------------------------
# Figure 6 — Top-n beyond-accuracy metrics
# ---------------------------------------------------------------------------

def plot_figure6(
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]],
    dataset_label: str,
) -> None:
    """Figure 6: Diversity, Explainability, Novelty, Fairness, Serendipity vs top-n."""
    _plot_topn_group(
        all_topn_results,
        metric_bases=["Diversity", "Explainability", "Novelty", "Fairness", "Serendipity"],
        subplot_labels=["Diversity", "Explainability", "Novelty", "Fairness", "Serendipity"],
        fig_name="figure6_topn_beyond_accuracy",
        dataset_label=dataset_label,
    )


# ---------------------------------------------------------------------------
# Per-stakeholder top-n figures (consumer / producer / system)
# ---------------------------------------------------------------------------

def plot_consumer_stakeholder(all_topn_results, dataset_label) -> None:
    """Consumer stakeholder: accuracy + list-experience metrics vs top-n."""
    _plot_topn_group(
        all_topn_results,
        metric_bases=["Precision", "Recall", "NDCG", "MAP", "F1-Score",
                      "Diversity", "Explainability", "Novelty", "Serendipity"],
        subplot_labels=["Precision", "Recall", "NDCG", "MAP", "F1-Score",
                        "Diversity", "Explainability", "Novelty", "Serendipity"],
        fig_name="stakeholder_consumer",
        dataset_label=dataset_label,
    )


def plot_producer_stakeholder(all_topn_results, dataset_label) -> None:
    """Producer/provider stakeholder: item-side exposure equity vs top-n."""
    _plot_topn_group(
        all_topn_results,
        metric_bases=["ProviderReach", "CatalogCoverage", "LongTailCoverage",
                      "MeanProviderExposure", "ProviderGini", "ProviderExposureError"],
        subplot_labels=["Provider Reach", "Catalog Coverage", "Long-tail Coverage",
                        "Mean Provider Exposure", "Provider Gini ↓", "Provider Exposure Error ↓"],
        fig_name="stakeholder_producer",
        dataset_label=dataset_label,
    )


def plot_system_stakeholder(all_topn_results, dataset_label) -> None:
    """System/platform stakeholder: balancing indices vs top-n."""
    _plot_topn_group(
        all_topn_results,
        metric_bases=["Fairness", "ExposureGini", "JSDivergence",
                      "GenreCoverage", "SystemUtility"],
        subplot_labels=["Fairness", "Exposure Gini ↓", "JS Divergence ↓",
                        "Genre Coverage", "System Utility"],
        fig_name="stakeholder_system",
        dataset_label=dataset_label,
    )


# ---------------------------------------------------------------------------
# Bonus: Fairness bar chart (system-stakeholder highlight for MSRS)
# ---------------------------------------------------------------------------

def plot_fairness_bar(
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]],
    dataset_label: str,
    k: int = 10,
) -> None:
    """Bar chart: Fairness@K across all models — highlights MSRS vs baselines."""
    os.makedirs(FIG_DIR, exist_ok=True)
    present = [m for m in MODEL_ORDER if m in all_topn_results]
    scores = [_lookup(all_topn_results[m].get(k, {}), "Fairness", k) for m in present]
    colors = [MODEL_COLORS.get(m, "grey") for m in present]
    edge_widths = [2.5 if ("FAS-MOEA" in m or m == "MSRS") else 0.5 for m in present]

    fig, ax = plt.subplots(figsize=(max(10, len(present) * 0.9), 4.5))
    bars = ax.bar(present, scores, color=colors, edgecolor="black", linewidth=edge_widths)
    ax.set_ylabel(f"Fairness@{k}", fontsize=12)
    ax.set_title(f"System-Stakeholder Fairness@{k} — {dataset_label}", fontsize=12, fontweight="bold")
    valid = [s for s in scores if not math.isnan(s)]
    ax.set_ylim(0, min(1.05, max(valid, default=1.0) * 1.15))
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels(present, rotation=35, ha="right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, scores):
        if not math.isnan(val):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"fairness_bar_{dataset_label.replace(' ', '_').lower()}_k{k}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Bonus: Serendipity bar chart
# ---------------------------------------------------------------------------

def plot_serendipity_bar(
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]],
    dataset_label: str,
    k: int = 10,
) -> None:
    """Bar chart: Serendipity@K across all models."""
    os.makedirs(FIG_DIR, exist_ok=True)
    present = [m for m in MODEL_ORDER if m in all_topn_results]
    scores = [_lookup(all_topn_results[m].get(k, {}), "Serendipity", k) for m in present]
    colors = [MODEL_COLORS.get(m, "grey") for m in present]
    edge_widths = [2.5 if ("FAS-MOEA" in m or m == "MSRS") else 0.5 for m in present]

    fig, ax = plt.subplots(figsize=(max(10, len(present) * 0.9), 4.5))
    bars = ax.bar(present, scores, color=colors, edgecolor="black", linewidth=edge_widths)
    ax.set_ylabel(f"Serendipity@{k}", fontsize=12)
    ax.set_title(f"System-Stakeholder Serendipity@{k} — {dataset_label}", fontsize=12, fontweight="bold")
    valid = [s for s in scores if not math.isnan(s)]
    ax.set_ylim(0, min(1.05, max(valid, default=1.0) * 1.15))
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels(present, rotation=35, ha="right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, scores):
        if not math.isnan(val):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.002,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"serendipity_bar_{dataset_label.replace(' ', '_').lower()}_k{k}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Main entry-point — generate ALL figures for one dataset
# ---------------------------------------------------------------------------

def generate_all_figures(
    dataset: str,
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]],
    out_dir: str = None,
) -> None:
    """
    Called by main.py / compare_models.py after the comparison completes.
    Generates Figures 5 & 6 plus bonus Fairness and Serendipity bar charts —
    all MSRS-vs-baselines comparisons.

    out_dir : if given, figures are written to <out_dir>/figures instead of the
              default results/figures (used for per-dataset result folders).
    """
    global FIG_DIR
    prev_fig_dir = FIG_DIR
    if out_dir is not None:
        FIG_DIR = os.path.join(out_dir, "figures")

    dataset_label = dataset.upper().replace("-", " ")
    print(f"\n  [plot_results] Generating all figures for {dataset_label} ...")
    os.makedirs(FIG_DIR, exist_ok=True)

    try:
        plot_figure5(all_topn_results, dataset_label)
        plot_figure6(all_topn_results, dataset_label)
        # Per-stakeholder top-n figures (consumer / producer / system)
        plot_consumer_stakeholder(all_topn_results, dataset_label)
        plot_producer_stakeholder(all_topn_results, dataset_label)
        plot_system_stakeholder(all_topn_results, dataset_label)
        plot_fairness_bar(all_topn_results, dataset_label)
        plot_serendipity_bar(all_topn_results, dataset_label)
        print(f"  All figures saved to {FIG_DIR}")
    finally:
        FIG_DIR = prev_fig_dir


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regenerate paper figures from saved results.")
    parser.add_argument("--dataset", default="ml-100k", choices=["ml-100k", "ml-1m"])
    args = parser.parse_args()

    topn_path = os.path.join(RESULTS_DIR, f"topn_results_{args.dataset}.pkl")

    if not os.path.exists(topn_path):
        print(f"\nNo results found at {topn_path}")
        print(f"Run first:  python compare_models.py --dataset {args.dataset}")
        raise SystemExit(1)

    with open(topn_path, "rb") as f:
        all_topn_results = pickle.load(f)

    generate_all_figures(args.dataset, all_topn_results)
    print("Done.")
