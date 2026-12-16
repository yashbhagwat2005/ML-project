"""Plots for the BARGAIN-Rec run, read from the CSVs that run_bargain_ml100k writes.

    python -m gametheory.plot_bargain --run results/ml-100k/gametheory/bargain
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

METRICS = ["NDCG@10", "Recall@10", "Precision@10", "Fairness@10", "Serendipity@10", "Diversity@10"]
ORDER = ["BARGAIN-Rec (KS)", "BARGAIN-Rec (Nash)", "KS selector (OMNI-BAR)", "OMNI-BAR (heuristic)",
         "Pure NCF", "BPR", "LightGCN", "LightGCL", "NeuMF", "CPFair", "FairRec", "FairRec+", "FairSort"]
HIGHLIGHT = {"BARGAIN-Rec (KS)": "#1f77b4", "BARGAIN-Rec (Nash)": "#6baed6"}


def metric_bars(metrics, out_path):
    table = metrics[metrics.metric.isin(METRICS)].pivot(index="method", columns="metric", values="value")
    table = table.reindex([m for m in ORDER if m in table.index])
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, metric in zip(axes.flat, METRICS):
        vals = table[metric]
        colors = [HIGHLIGHT.get(m, "#bdbdbd") for m in vals.index]
        ax.barh(vals.index, vals.values, color=colors)
        ax.invert_yaxis()
        ax.set_title(metric)
        ax.tick_params(axis="y", labelsize=8)
        for y, v in enumerate(vals.values):
            ax.text(v, y, f" {v:.3f}", va="center", fontsize=7)
    fig.suptitle("ml-100k, 40 users: BARGAIN-Rec vs KS selector and baselines (list length 10)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def game_plots(game, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    nash = game[game.method == "BARGAIN-Rec (Nash)"].set_index("user")
    ks = game[game.method == "BARGAIN-Rec (KS)"].set_index("user")
    users = nash.index.intersection(ks.index)
    labels = ["Nash", "KS"]

    ax = axes[0]
    ax.boxplot([nash.loc[users, "min_gain"], ks.loc[users, "min_gain"]], tick_labels=labels)
    ax.set_title("Worst player's normalised gain (min_k g_k)")
    ax.set_ylabel("min gain")

    ax = axes[1]
    ax.boxplot([nash.loc[users, "spread"], ks.loc[users, "spread"]], tick_labels=labels)
    ax.set_title("Spread between players (max g - min g)")
    ax.set_ylabel("spread")

    ax = axes[2]
    ax.scatter(nash.loc[users, "min_gain"], ks.loc[users, "min_gain"], s=18)
    lo = min(nash.loc[users, "min_gain"].min(), ks.loc[users, "min_gain"].min())
    hi = max(nash.loc[users, "min_gain"].max(), ks.loc[users, "min_gain"].max())
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=0.8)
    ax.set_xlabel("Nash min gain")
    ax.set_ylabel("KS min gain")
    ax.set_title("Per-user worst gain: Nash vs KS\n(above the line = KS better)")

    fig.suptitle("BARGAIN-Rec solutions per user (40 users)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def tradeoff_plot(metrics, out_path):
    """Every method on the same axes: accuracy against serendipity and against fairness."""
    table = metrics[metrics.metric.isin(["NDCG@10", "Serendipity@10", "Fairness@10"])]
    table = table.pivot(index="method", columns="metric", values="value")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, xcol, title in ((axes[0], "Serendipity@10", "Accuracy vs serendipity"),
                            (axes[1], "Fairness@10", "Accuracy vs fairness")):
        for name, row in table.iterrows():
            ours = name.startswith("BARGAIN-Rec")
            ax.scatter(row[xcol], row["NDCG@10"], s=90 if ours else 45,
                       color=HIGHLIGHT.get(name, "#777777"),
                       edgecolor="black" if ours else "none",
                       zorder=3 if ours else 2)
            ax.annotate(name, (row[xcol], row["NDCG@10"]), fontsize=8,
                        xytext=(5, 3), textcoords="offset points")
        ax.set_xlabel(xcol)
        ax.set_ylabel("NDCG@10 (higher = more accurate)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    fig.suptitle("Trade-off across methods, ml-100k, 40 users (BARGAIN-Rec highlighted)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join("results", "ml-100k", "gametheory", "bargain"))
    args = ap.parse_args()

    fig_dir = os.path.join(args.run, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    metrics = pd.read_csv(os.path.join(args.run, "metrics_at_10.csv"))
    game = pd.read_csv(os.path.join(args.run, "game_per_user.csv"))

    metric_bars(metrics, os.path.join(fig_dir, "bargain_metrics_at_10.png"))
    game_plots(game, os.path.join(fig_dir, "bargain_game_per_user.png"))
    tradeoff_plot(metrics, os.path.join(fig_dir, "bargain_tradeoff_vs_baselines.png"))
    print(f"wrote {fig_dir}")


if __name__ == "__main__":
    main()
