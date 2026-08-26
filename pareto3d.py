"""
pareto3d.py
===========
Real 3D Pareto front plot for OMNI-BAR only.

OMNI-BAR's per-user NSGA-II search (genetic_algorithm.py::run_nsga2_optimization)
optimizes three objectives simultaneously — DOPM (genre novelty), Serendipity,
and CAPE fairness — and already returns the full set of non-dominated solutions
found for each user. This module combines that real optimization output across a
sample of users into one 3D scatter showing the OMNI-BAR trade-off surface.

This intentionally does NOT plot any baseline — every other figure in this
project (plot_results.py) already compares OMNI-BAR against all of them; this one
is OMNI-BAR-only, keeping Pareto-front diagnostics scoped to the proposed model.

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
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the '3d' projection)
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

OMNIBAR_COLOR = "#000000"       # same as MODEL_COLORS["OMNI-BAR"] in plot_results.py
FRONTIER_COLOR = "#e41a1c"   # highlight colour for the combined non-dominated front


# ---------------------------------------------------------------------------
# Non-dominated frontier extraction
# ---------------------------------------------------------------------------

def _non_dominated_mask(points: np.ndarray) -> np.ndarray:
    """
    Boolean mask over ``points`` (n, m), True where the point is not dominated
    by any other point. All objectives (DOPM, Serendipity, CAPE) are
    maximized, matching the sign convention already used in
    genetic_algorithm.py (pymoo minimizes the negated objectives internally;
    the returned pareto_metrics are already the un-negated, maximize-me values).

    O(n^2) — fine here since n is bounded by OMNIBAR_PARETO_SAMPLE * pop_size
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
    Render the combined OMNI-BAR 3D Pareto front (DOPM / Serendipity / CAPE fairness)
    across a sample of users and save it to ``<out_dir>/figures``.

    pareto_fronts : {user_id -> [{"dopm":, "serendipity":, "fairness":}, ...]} as captured by
                    main.py::run_msrs_pipeline for a sample of evaluation users
                    (OMNIBAR_PARETO_SAMPLE).
    out_dir       : if given, the figure is written to <out_dir>/figures instead
                    of the default results/figures (per-dataset result folders).
    """
    fig_dir = os.path.join(out_dir, "figures") if out_dir is not None else os.path.join(RESULTS_DIR, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    dataset_label = dataset.upper().replace("-", " ")

    points = [
        (sol["dopm"], sol["serendipity"], sol.get("fairness", 0.0))
        for solutions in pareto_fronts.values()
        for sol in solutions
    ]
    if not points:
        print(f"  [pareto] No OMNI-BAR Pareto solutions to plot for {dataset_label} - skipping.")
        return

    points = np.asarray(points, dtype=np.float64)
    frontier_mask = _non_dominated_mask(points)

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    dominated = points[~frontier_mask]
    frontier = points[frontier_mask]

    if len(dominated) > 0:
        ax.scatter(
            dominated[:, 0], dominated[:, 1], dominated[:, 2],
            c="lightgrey", s=14, alpha=0.5, depthshade=True,
            label=f"OMNI-BAR sampled solutions (n={len(dominated)})",
        )
    ax.scatter(
        frontier[:, 0], frontier[:, 1], frontier[:, 2],
        c=FRONTIER_COLOR, s=45, alpha=0.95, edgecolor=OMNIBAR_COLOR, linewidth=0.4,
        label=f"OMNI-BAR non-dominated front (n={len(frontier)})", depthshade=True,
    )

    ax.set_xlabel("DOPM Score", fontsize=11, labelpad=10)
    ax.set_ylabel("Serendipity Score", fontsize=11, labelpad=10)
    ax.set_zlabel("CAPE Fairness", fontsize=11, labelpad=10)
    ax.view_init(elev=22, azim=-60)
    ax.set_title(f"OMNI-BAR Pareto Front - {dataset_label}\n"
                 f"({len(pareto_fronts)} users, {len(points)} solutions)",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)

    out = os.path.join(fig_dir, f"pareto3d_msrs_{dataset.replace(' ', '_').lower()}.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.8)
    plt.close(fig)
    print(f"  [pareto] Saved {out}")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regenerate the OMNI-BAR Pareto front from cached results.")
    parser.add_argument("--dataset", default="ml-100k", choices=["ml-100k", "ml-1m"])
    args = parser.parse_args()

    pareto_path = os.path.join(RESULTS_DIR, args.dataset, "predictions", "omnibar_pareto_fronts.json")
    if not os.path.exists(pareto_path):
        print(f"\nNo cached Pareto fronts found at {pareto_path}")
        print(f"Run first:  python main.py   (with DATASETS={args.dataset})")
        raise SystemExit(1)

    with open(pareto_path, "r", encoding="utf-8") as f:
        pareto_fronts_raw = json.load(f)
    pareto_fronts = {int(k): v for k, v in pareto_fronts_raw.items()}

    generate_msrs_pareto_front(args.dataset, pareto_fronts, out_dir=os.path.join(RESULTS_DIR, args.dataset))
    print("Done.")
