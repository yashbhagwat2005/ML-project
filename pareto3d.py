"""
pareto3d.py
===========
Real Pareto front plot for MSRS only.

MSRS's per-user NSGA-II search (genetic_algorithm.py::run_nsga2_optimization)
optimizes two objectives simultaneously — DOPM (genre novelty) and Serendipity
— and already returns the full set of non-dominated solutions found for each
user. This module combines that real optimization output across a sample of
users into one scatter showing the MSRS trade-off curve.

This intentionally does NOT plot any baseline — every other figure in this
project (plot_results.py) already compares MSRS against all of them; this one
is MSRS-only, keeping Pareto-front diagnostics scoped to the proposed model.

Usage
-----
    python pareto3d.py --dataset ml-100k
    python pareto3d.py --dataset ml-1m

Can also be called programmatically via generate_msrs_pareto_front().
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

MSRS_COLOR = "#000000"       # same as MODEL_COLORS["MSRS"] in plot_results.py
FRONTIER_COLOR = "#e41a1c"   # highlight colour for the combined non-dominated front


# ---------------------------------------------------------------------------
# Non-dominated frontier extraction
# ---------------------------------------------------------------------------

def _non_dominated_mask(points: np.ndarray) -> np.ndarray:
    """
    Boolean mask over ``points`` (n, m), True where the point is not dominated
    by any other point. All objectives (DOPM, Serendipity) are
    maximized, matching the sign convention already used in
    genetic_algorithm.py (pymoo minimizes the negated objectives internally;
    the returned pareto_metrics are already the un-negated, maximize-me values).

    O(n^2) — fine here since n is bounded by MSRS_PARETO_SAMPLE * pop_size
    (a few thousand points at most).
    """
    n = len(points)
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        if dominated[i]:
            continue
        # j dominates i if j >= i on every objective and > on at least one.
        at_least_as_good = np.all(points >= points[i], axis=1)
        strictly_better = np.any(points > points[i], axis=1)
        dominators = at_least_as_good & strictly_better
        dominators[i] = False
        if np.any(dominators):
            dominated[i] = True
    return ~dominated


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def generate_msrs_pareto_front(
    dataset: str,
    pareto_fronts: Dict[int, List[Dict[str, float]]],
    out_dir: str = None,
) -> None:
    """
    Render the combined MSRS Pareto front (DOPM vs Serendipity) across a sample
    of users and save it to ``<out_dir>/figures``.

    pareto_fronts : {user_id -> [{"dopm":, "serendipity":}, ...]} as captured by
                    main.py::run_msrs_pipeline for a sample of evaluation users
                    (MSRS_PARETO_SAMPLE).
    out_dir       : if given, the figure is written to <out_dir>/figures instead
                    of the default results/figures (per-dataset result folders).
    """
    fig_dir = os.path.join(out_dir, "figures") if out_dir is not None else os.path.join(RESULTS_DIR, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    dataset_label = dataset.upper().replace("-", " ")

    points = [
        (sol["dopm"], sol["serendipity"])
        for solutions in pareto_fronts.values()
        for sol in solutions
    ]
    if not points:
        print(f"  [pareto] No MSRS Pareto solutions to plot for {dataset_label} - skipping.")
        return

    points = np.asarray(points, dtype=np.float64)
    frontier_mask = _non_dominated_mask(points)

    fig, ax = plt.subplots(figsize=(8, 6.5))

    dominated = points[~frontier_mask]
    frontier = points[frontier_mask]
    # Sort the frontier so it can be drawn as a monotone trade-off curve.
    frontier = frontier[np.argsort(frontier[:, 0])]

    if len(dominated) > 0:
        ax.scatter(
            dominated[:, 0], dominated[:, 1],
            c="lightgrey", s=16, alpha=0.55,
            label=f"MSRS sampled solutions (n={len(dominated)})",
        )
    ax.plot(
        frontier[:, 0], frontier[:, 1],
        color=MSRS_COLOR, linewidth=1.2, alpha=0.7, zorder=2,
    )
    ax.scatter(
        frontier[:, 0], frontier[:, 1],
        c=FRONTIER_COLOR, s=48, alpha=0.95, edgecolor=MSRS_COLOR, linewidth=0.5,
        label=f"MSRS non-dominated front (n={len(frontier)})", zorder=3,
    )

    ax.set_xlabel("DOPM Score", fontsize=11)
    ax.set_ylabel("Serendipity Score", fontsize=11)
    ax.set_title(f"MSRS Pareto Front - {dataset_label}\n"
                 f"({len(pareto_fronts)} users, {len(points)} solutions)",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3, linestyle="--", linewidth=0.6)

    out = os.path.join(fig_dir, f"pareto_msrs_{dataset.replace(' ', '_').lower()}.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [pareto] Saved {out}")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regenerate the MSRS Pareto front from cached results.")
    parser.add_argument("--dataset", default="ml-100k", choices=["ml-100k", "ml-1m"])
    args = parser.parse_args()

    pareto_path = os.path.join(RESULTS_DIR, args.dataset, "predictions", "msrs_pareto_fronts.json")
    if not os.path.exists(pareto_path):
        print(f"\nNo cached Pareto fronts found at {pareto_path}")
        print(f"Run first:  python main.py   (with DATASETS={args.dataset})")
        raise SystemExit(1)

    with open(pareto_path, "r", encoding="utf-8") as f:
        pareto_fronts_raw = json.load(f)
    pareto_fronts = {int(k): v for k, v in pareto_fronts_raw.items()}

    generate_msrs_pareto_front(args.dataset, pareto_fronts, out_dir=os.path.join(RESULTS_DIR, args.dataset))
    print("Done.")
