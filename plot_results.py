"""
plot_results.py
===============
Publication-quality figures comparing OMNI-BAR against FairRec, FairRec+ and CPFair.

The 13 comparison figures
-------------------------
Twelve metric-vs-Top-N line plots (Top-N on the x-axis):
    Precision@K, Recall@K, F1@K, MAP@K, NDCG@K, Novelty@K, Serendipity@K,
    ILD@K, Genre Entropy@K, Long Tail Coverage@K, Fairness@K, DOPM@K
plus one Catalog Coverage bar chart at K=10.

Also emitted: grouped accuracy / beyond-accuracy overviews and the three
per-stakeholder panels (consumer / producer / system).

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
from typing import Dict, List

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
    "Pure NCF": "#17becf",   # cyan dashed reference line, as in the paper figures
    "BPR":      "#8c564b",
    "NeuMF":    "#e377c2",
    "LightGCN": "#1f77b4",
    "LightGCL": "#2ca02c",
    "FairRec":  "#ff7f00",
    "FairRec+": "#377eb8",
    "CPFair":   "#4daf4a",
    "P-MMF":    "#984ea3",
    "FairSort": "#a65628",
    "OMNI-BAR":     "#e41a1c",   # the proposed model: bold red, as in the paper figures
    "OMNI-BAR (KS)": "#111111",  # same fronts, Kalai-Smorodinsky selector
}

MODEL_MARKERS = {
    "Pure NCF": "<",
    "BPR":      "h",
    "NeuMF":    "d",
    "LightGCN": "P",
    "LightGCL": "X",
    "FairRec":  "o",
    "FairRec+": "s",
    "CPFair":   "^",
    "P-MMF":    "D",
    "FairSort": "v",
    "OMNI-BAR":     "*",
    "OMNI-BAR (KS)": "p",
}

LINE_STYLES = {
    "Pure NCF": "--",
    "BPR":      ":",
    "NeuMF":    ":",
    "LightGCN": ":",
    "LightGCL": ":",
    "FairRec":  "-",
    "FairRec+": "-",
    "CPFair":   "-",
    "P-MMF":    "-",
    "FairSort": "-",
    "OMNI-BAR":     "-",
    "OMNI-BAR (KS)": "-.",
}

MODEL_ORDER = ["Pure NCF", "BPR", "NeuMF", "LightGCN", "LightGCL",
               "FairRec", "FairRec+", "CPFair", "P-MMF", "FairSort", "OMNI-BAR", "OMNI-BAR (KS)"]

#: Legend text. Only OMNI-BAR differs from its dict key, which stays "OMNI-BAR"
#: everywhere else so it keeps matching the tables and pickles.
LEGEND_LABELS = {"OMNI-BAR": "OMNI-BAR (Proposed)",
                 "OMNI-BAR (KS)": "OMNI-BAR (KS selector)"}


def _legend_label(name: str) -> str:
    return LEGEND_LABELS.get(name, name)


def _style(name: str) -> dict:
    proposed = name.startswith("OMNI-BAR")
    return dict(
        color=MODEL_COLORS.get(name, "grey"),
        marker=MODEL_MARKERS.get(name, "o"),
        linestyle=LINE_STYLES.get(name, "-"),
        linewidth=2.5 if proposed else 1.5,
        markersize=11 if proposed else 6,
        zorder=5 if proposed else 3,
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
            ax.plot(TOP_N_VALUES, ys, label=_legend_label(model_name), **_style(model_name))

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
# Grouped overview figures (accuracy / beyond-accuracy)
# ---------------------------------------------------------------------------

def plot_accuracy_overview(
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]],
    dataset_label: str,
) -> None:
    """Precision, Recall, F1, MAP, NDCG vs top-n, side by side."""
    _plot_topn_group(
        all_topn_results,
        metric_bases=["Precision", "Recall", "F1", "MAP", "NDCG"],
        subplot_labels=["Precision", "Recall", "F1-Score", "MAP", "NDCG"],
        fig_name="overview_accuracy",
        dataset_label=dataset_label,
    )


def plot_beyond_accuracy_overview(
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]],
    dataset_label: str,
) -> None:
    """Novelty, Serendipity, ILD, Genre Entropy, Long-tail Coverage vs top-n."""
    _plot_topn_group(
        all_topn_results,
        metric_bases=["Novelty", "Serendipity", "ILD", "GenreEntropy", "LongTailCoverage"],
        subplot_labels=["Novelty", "Serendipity", "ILD (Genre Diversity)",
                        "Genre Entropy", "Long-tail Coverage"],
        fig_name="overview_beyond_accuracy",
        dataset_label=dataset_label,
    )


# ---------------------------------------------------------------------------
# Per-stakeholder top-n figures (consumer / producer / system)
# ---------------------------------------------------------------------------

def plot_consumer_stakeholder(all_topn_results, dataset_label) -> None:
    """Consumer stakeholder: accuracy + list-experience metrics vs top-n."""
    _plot_topn_group(
        all_topn_results,
        metric_bases=["Precision", "Recall", "F1", "MAP", "NDCG",
                      "Novelty", "Serendipity", "GenreEntropy", "ILD"],
        subplot_labels=["Precision", "Recall", "F1-Score", "MAP", "NDCG",
                        "Novelty", "Serendipity", "Genre Entropy", "ILD"],
        fig_name="stakeholder_consumer",
        dataset_label=dataset_label,
    )


def plot_producer_stakeholder(all_topn_results, dataset_label) -> None:
    """Producer/provider stakeholder: item-side exposure equity vs top-n."""
    _plot_topn_group(
        all_topn_results,
        metric_bases=["DOPM", "ProviderReach", "CatalogCoverage", "LongTailCoverage",
                      "MeanProviderExposure", "ProviderGini", "ProviderExposureError"],
        subplot_labels=["DOPM", "Provider Reach", "Catalog Coverage", "Long-tail Coverage",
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
# Single-metric figures — one per requested comparison plot
# ---------------------------------------------------------------------------

def plot_metric_vs_topn(
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]],
    metric_base: str,
    axis_label: str,
    dataset_label: str,
    file_stem: str,
) -> None:
    """One publication-size figure: ``metric`` vs Top-N, one line per model."""
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 4.6))

    for model_name in MODEL_ORDER:
        if model_name not in all_topn_results:
            continue
        topn_res = all_topn_results[model_name]
        ys = [_lookup(topn_res.get(k, {}), metric_base, k) for k in TOP_N_VALUES]
        ax.plot(TOP_N_VALUES, ys, label=_legend_label(model_name), **_style(model_name))

    ax.set_xlabel("Top-N Recommendations", fontsize=12)
    ax.set_ylabel(Y_AXIS_LABELS.get(axis_label, axis_label), fontsize=12)
    ax.set_xticks(TOP_N_VALUES)
    ax.tick_params(labelsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_title(f"{axis_label} vs Top-N Recommendations — {dataset_label}",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=8.5, frameon=True, ncol=2)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"{file_stem}_{dataset_label.replace(' ', '_').lower()}.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


def plot_metric_bar(
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]],
    metric_base: str,
    axis_label: str,
    dataset_label: str,
    file_stem: str,
    k: int = 10,
) -> None:
    """One publication-size bar chart of ``metric``@k across all models."""
    os.makedirs(FIG_DIR, exist_ok=True)
    present = [m for m in MODEL_ORDER if m in all_topn_results]
    scores = [_lookup(all_topn_results[m].get(k, {}), metric_base, k) for m in present]
    colors = [MODEL_COLORS.get(m, "grey") for m in present]
    edge_widths = [2.5 if m == "OMNI-BAR" else 0.5 for m in present]

    fig, ax = plt.subplots(figsize=(max(7.0, len(present) * 1.05), 4.6))
    bars = ax.bar(present, scores, color=colors, edgecolor="black", linewidth=edge_widths)
    ax.set_ylabel(f"{axis_label}@{k}", fontsize=12)
    ax.set_title(f"{axis_label}@{k} — {dataset_label}", fontsize=12, fontweight="bold")

    valid = [s for s in scores if not math.isnan(s)]
    ax.set_ylim(0, max(valid, default=1.0) * 1.18)
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([_legend_label(m) for m in present], rotation=25, ha="right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    span = max(valid, default=1.0)
    for bar, val in zip(bars, scores):
        if not math.isnan(val):
            ax.text(bar.get_x() + bar.get_width() / 2, val + span * 0.015,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"{file_stem}_{dataset_label.replace(' ', '_').lower()}_k{k}.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


#: The 12 vs-Top-N figures: (metric key base, axis label, output file stem).
#: Descriptive y-axis names (the reference figures label the axis with the
#: quantity, and the title with the metric).
Y_AXIS_LABELS = {
    "ILD@K (Genre Diversity)": "Intra-List Diversity",
    "DOPM@K": "DOPM Score",
    "Catalog Coverage@K": "Catalog Coverage",
    "Long Tail Coverage@K": "Long Tail Coverage",
    "Genre Entropy@K": "Genre Entropy",
    "Serendipity@K": "Serendipity Score",
    "Serendipity@K (ungated)": "Serendipity (no relevance gate)",
    "Novelty@K": "Novelty Score",
    "Fairness@K": "Fairness Score",
    "Producer (HDB) Fairness@K": "Producer HDB Fairness",
}

METRIC_FIGURES = [
    ("Precision",        "Precision@K",           "01_precision"),
    ("Recall",           "Recall@K",              "02_recall"),
    ("F1",               "F1@K",                  "03_f1"),
    ("MAP",              "MAP@K",                 "04_map"),
    ("NDCG",             "NDCG@K",                "05_ndcg"),
    ("Novelty",          "Novelty@K",             "06_novelty"),
    ("Serendipity",      "Serendipity@K",         "07_serendipity"),
    ("SerendipityUngated", "Serendipity@K (ungated)", "07b_serendipity_ungated"),
    ("ILD",              "ILD@K (Genre Diversity)", "08_ild"),
    ("GenreEntropy",     "Genre Entropy@K",       "09_genre_entropy"),
    ("LongTailCoverage", "Long Tail Coverage@K",  "10_long_tail_coverage"),
    ("CatalogCoverage",  "Catalog Coverage@K",    "11_catalog_coverage"),
    ("Fairness",         "Fairness@K",            "12_fairness"),
    ("DOPM",             "DOPM@K",                "13_dopm"),
    ("ProducerHDBFairness", "Producer (HDB) Fairness@K", "14_producer_hdb_fairness"),
]

#: Axes of the K=10 radar. Every entry must be higher-is-better, since the
#: radar min-max normalises each axis across models and reads "further out =
#: better". Lower-is-better metrics (Gini, JS divergence) are therefore excluded
#: rather than silently inverted.
RADAR_METRICS = [
    ("Precision", "Precision"),
    ("NDCG", "NDCG"),
    ("Novelty", "Novelty"),
    ("Serendipity", "Serendipity"),
    ("ILD", "ILD"),
    ("LongTailCoverage", "Long-Tail Cov."),
    ("Fairness", "Fairness"),
    ("DOPM", "DOPM"),
    ("ProducerHDBFairness", "HDB Fairness"),
]


def plot_metric_radar(
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]],
    dataset_label: str,
    k: int = 10,
) -> None:
    """Normalised multi-metric radar at a fixed K.

    Each axis is min-max normalised ACROSS MODELS, so the shape shows relative
    standing on every metric at once -- the one figure where a re-ranker's
    trade-off profile is visible as a shape rather than as 14 separate lines.

    The normalisation is per-axis and relative, so a large area means "ahead of
    the other models here", never an absolute score. An axis where every model
    ties collapses to a constant and is drawn at the midpoint.
    """
    os.makedirs(FIG_DIR, exist_ok=True)
    present = [m for m in MODEL_ORDER if m in all_topn_results]
    if not present:
        return

    labels = [lbl for _, lbl in RADAR_METRICS]
    raw = np.array([
        [_lookup(all_topn_results[m].get(k, {}), base, k) for base, _ in RADAR_METRICS]
        for m in present
    ], dtype=float)

    # Min-max per axis across models; an all-equal (or all-NaN) axis -> 0.5.
    lo = np.nanmin(raw, axis=0)
    hi = np.nanmax(raw, axis=0)
    span = hi - lo
    norm = np.where(span > 0, (raw - lo) / np.where(span > 0, span, 1.0), 0.5)
    norm = np.nan_to_num(norm, nan=0.0)

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]                                  # close the polygon

    fig, ax = plt.subplots(figsize=(8.5, 8.5), subplot_kw={"polar": True})
    for i, model in enumerate(present):
        vals = norm[i].tolist() + [norm[i][0]]
        is_omnibar = model.startswith("OMNI-BAR")
        ax.plot(angles, vals, label=_legend_label(model),
                color=MODEL_COLORS.get(model, "grey"),
                linestyle=LINE_STYLES.get(model, "-"),
                linewidth=3.0 if is_omnibar else 1.4,
                marker=MODEL_MARKERS.get(model, "o"),
                markersize=8 if is_omnibar else 4,
                zorder=5 if is_omnibar else 2)
        if is_omnibar:
            ax.fill(angles, vals, color=MODEL_COLORS.get(model, "grey"), alpha=0.12, zorder=1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["", "", "", ""])
    ax.grid(alpha=0.4)
    ax.set_title(f"K={k} Normalized Metric Radar — {dataset_label}",
                 fontsize=13, fontweight="bold", pad=28)
    ax.legend(loc="upper right", bbox_to_anchor=(1.34, 1.10), fontsize=9)

    out = os.path.join(FIG_DIR, f"15_metric_radar_{dataset_label.replace(' ', '_').lower()}_k{k}.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


def plot_comparison_figures(
    all_topn_results: Dict[str, Dict[int, Dict[str, float]]],
    dataset_label: str,
) -> None:
    """The 13 OMNI-BAR-vs-baselines comparison figures (all metric-vs-Top-N lines)."""
    for metric_base, axis_label, file_stem in METRIC_FIGURES:
        plot_metric_vs_topn(
            all_topn_results, metric_base, axis_label, dataset_label, file_stem)

    # Catalog coverage additionally as a bar chart at K=10, for the tables.
    plot_metric_bar(
        all_topn_results, "CatalogCoverage", "Catalog Coverage",
        dataset_label, "11b_catalog_coverage_bar")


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

    Generates the 13 single-metric comparison figures, plus grouped accuracy /
    beyond-accuracy overviews and the three per-stakeholder panels.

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
        plot_comparison_figures(all_topn_results, dataset_label)
        plot_accuracy_overview(all_topn_results, dataset_label)
        plot_beyond_accuracy_overview(all_topn_results, dataset_label)
        plot_consumer_stakeholder(all_topn_results, dataset_label)
        plot_producer_stakeholder(all_topn_results, dataset_label)
        plot_system_stakeholder(all_topn_results, dataset_label)
        plot_metric_radar(all_topn_results, dataset_label)
        print(f"  All figures saved to {FIG_DIR}")
    finally:
        FIG_DIR = prev_fig_dir


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regenerate figures from saved results.")
    parser.add_argument("--dataset", default="ml-100k", choices=["ml-100k", "ml-1m"])
    args = parser.parse_args()

    out_dir = os.path.join(RESULTS_DIR, args.dataset)
    topn_path = os.path.join(out_dir, f"topn_results_{args.dataset}.pkl")

    if not os.path.exists(topn_path):
        print(f"\nNo results found at {topn_path}")
        print(f"Run first:  python compare_models.py --dataset {args.dataset}")
        raise SystemExit(1)

    with open(topn_path, "rb") as f:
        all_topn_results = pickle.load(f)

    generate_all_figures(args.dataset, all_topn_results, out_dir=out_dir)
    print("Done.")
