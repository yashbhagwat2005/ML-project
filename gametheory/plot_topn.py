"""Top-N curves for BARGAIN-Rec against the KS selector and the baselines (ml-100k).

Reads metrics_all_k.csv written by run_bargain_ml100k. One figure per metric, metric
against Top-N (5 to 30), one line per method, in the same style as the OMNI-BAR figures.

    python -m gametheory.plot_topn --run results/ml-100k/gametheory/bargain_k30
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Methods drawn on every figure, with a style each (colour, marker, line).
STYLE = {
    "BARGAIN-Rec (KS)": dict(color="#1f4e9c", marker="*", ls="-", lw=2.6, ms=11),
    "BARGAIN-Rec (Nash)": dict(color="#6baed6", marker="P", ls="-", lw=2.2, ms=9),
    "KS selector (OMNI-BAR)": dict(color="#111111", marker="p", ls="-.", lw=2.2, ms=9),
    "OMNI-BAR (heuristic)": dict(color="#e31a1c", marker="^", ls="-", lw=1.8, ms=8),
    "Pure NCF": dict(color="#17becf", marker="<", ls="--", lw=1.8, ms=8),
    "BPR": dict(color="#7f7f7f", marker="o", ls=":", lw=1.4, ms=6),
    "LightGCN": dict(color="#a6761d", marker="s", ls=":", lw=1.4, ms=6),
    "NeuMF": dict(color="#8c564b", marker="D", ls=":", lw=1.4, ms=6),
}

# Metric key in the evaluator -> figure title.
METRICS = [
    ("Precision", "Precision@K"),
    ("Recall", "Recall@K"),
    ("F1", "F1@K"),
    ("MAP", "MAP@K"),
    ("NDCG", "NDCG@K"),
    ("Novelty", "Novelty@K"),
    ("Serendipity", "Serendipity@K"),
    ("ILD", "ILD@K (Genre Diversity)"),
    ("GenreEntropy", "Genre Entropy@K"),
    ("Fairness", "Fairness@K"),
    ("DOPM", "DOPM@K"),
    ("LongTailCoverage", "Long Tail Coverage@K"),
    ("CatalogCoverage", "Catalog Coverage@K"),
]


def curve_figure(table, metric, title, out_path):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    sub = table[table.metric == metric]
    if sub.empty:
        plt.close(fig)
        return False
    for method, style in STYLE.items():
        series = sub[sub.method == method].sort_values("k")
        if series.empty:
            continue
        ax.plot(series.k, series.value, label=method, color=style["color"], marker=style["marker"],
                linestyle=style["ls"], linewidth=style["lw"], markersize=style["ms"])
    ax.set_title(f"{title} vs Top-N Recommendations, ML 100K (40 users)", fontweight="bold")
    ax.set_xlabel("Top-N Recommendations")
    ax.set_ylabel(title.replace("@K", "@K").split(" vs")[0])
    ax.set_xticks([5, 10, 15, 20, 25, 30])
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def coverage_bar(table, out_path):
    """Catalog Coverage@10 bar chart, as in the OMNI-BAR figure set."""
    sub = table[(table.metric == "CatalogCoverage") & (table.k == 10)]
    names = [m for m in ["Pure NCF", "OMNI-BAR (heuristic)", "KS selector (OMNI-BAR)",
                         "BARGAIN-Rec (KS)", "BARGAIN-Rec (Nash)"] if m in set(sub.method)]
    vals = [float(sub[sub.method == m].value.iloc[0]) for m in names]
    colors = [STYLE[m]["color"] for m in names]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(range(len(names)), vals, color=colors, edgecolor="black")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Catalog Coverage@10")
    ax.set_title("Catalog Coverage@10, ML 100K (40 users)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join("results", "ml-100k", "gametheory", "bargain_k30"))
    args = ap.parse_args()

    table = pd.read_csv(os.path.join(args.run, "metrics_all_k.csv"))
    fig_dir = os.path.join(args.run, "figures_topn")
    os.makedirs(fig_dir, exist_ok=True)
    written = []
    for metric, title in METRICS:
        name = f"{metric.lower()}_vs_topn.png"
        if curve_figure(table, metric, title, os.path.join(fig_dir, name)):
            written.append(name)
    coverage_bar(table, os.path.join(fig_dir, "catalog_coverage_at10_bar.png"))
    written.append("catalog_coverage_at10_bar.png")
    print(f"wrote {len(written)} figures to {fig_dir}")
    print("metrics available:", sorted(table.metric.unique()))


if __name__ == "__main__":
    main()
