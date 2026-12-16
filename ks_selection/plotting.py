"""Pareto front with every selection method marked and the nadir->ideal line.

Plotted in RAW units (each objective in its natural direction). The KS
reference line is a straight segment from nadir to ideal; normalisation is
affine per objective, so it is straight in raw space too.

Layout: a 3-D panel when there are exactly three objectives, plus one 2-D
projection per objective pair (so the plot generalises past three objectives).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .core import METHOD_LABELS, SelectionResult, _to_raw

# Fixed categorical order (never cycled); a distinct marker per method is the
# secondary encoding, so identity never rests on colour alone.
_STYLE = {
    "existing":     ("#2a78d6", "s"),
    "knee":         ("#eb6834", "^"),
    "max_hv":       ("#1baf7a", "D"),
    "nash":         ("#eda100", "P"),
    "equal_weight": ("#e87ba4", "v"),
    "ks_strict":    ("#008300", "*"),
    "ks_robust":    ("#4a3aa7", "X"),
}
_FRONT = "#a3a39b"
_INK = "#3a3a36"


def plot_selection(result: SelectionResult, path: str, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if result.status != "ok":
        raise ValueError(f"nothing to plot for a front with status {result.status!r}")

    cfg = result.config
    raw = result.front.raw
    labels = [o.label for o in cfg.objectives]
    m = cfg.n_objectives
    pairs = list(combinations(range(m), 2))
    lines = {
        mode: (_to_raw(r.nadir, cfg), _to_raw(r.ideal, cfg))
        for mode, r in result.reference_points.items()
    }

    n_panels = len(pairs) + (1 if m == 3 else 0)
    cols = min(n_panels, 2)
    rows = int(np.ceil(n_panels / cols))
    fig = plt.figure(figsize=(6.2 * cols, 5.2 * rows + 1.0), dpi=150)

    def draw(ax, dims):
        ax.scatter(*[raw[:, k] for k in dims], s=14, c=_FRONT, alpha=0.7,
                   linewidths=0, label=f"Pareto front ({len(raw)})", zorder=1)
        for mode, ls in (("strict", "-"), ("robust", "--")):
            nadir, ideal = lines[mode]
            ax.plot(*[[nadir[k], ideal[k]] for k in dims], ls=ls, lw=1.6, c=_INK,
                    label=f"nadir -> ideal ({mode})", zorder=2)
            ax.scatter(*[[nadir[k]] for k in dims], marker="o", s=40, facecolors="white",
                       edgecolors=_INK, linewidths=1.4, zorder=3)
            ax.scatter(*[[ideal[k]] for k in dims], marker="o", s=40, c=_INK, zorder=3)
        # Draw larger markers first so a smaller one on the same point stays visible.
        for size_rank, method in enumerate(METHOD_LABELS):
            r = result.method_picks[method]
            color, marker = _STYLE[method]
            ax.scatter(*[[raw[r, k]] for k in dims], s=260 - 25 * size_rank, marker=marker,
                       c=color, edgecolors="white", linewidths=1.2, zorder=4 + size_rank,
                       label=f"{METHOD_LABELS[method]} (pos {result.front.positions[r]})")

    panel = 1
    if m == 3:
        ax = fig.add_subplot(rows, cols, panel, projection="3d")
        draw(ax, (0, 1, 2))
        ax.set_xlabel(labels[0], fontsize=8)
        ax.set_ylabel(labels[1], fontsize=8)
        ax.set_zlabel(labels[2], fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title("3-D front", fontsize=10, color=_INK)
        panel += 1
    for i, j in pairs:
        ax = fig.add_subplot(rows, cols, panel)
        draw(ax, (i, j))
        ax.set_xlabel(labels[i], fontsize=9)
        ax.set_ylabel(labels[j], fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, color="#e4e3dc", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"{labels[i]} vs {labels[j]}", fontsize=10, color=_INK)
        panel += 1

    handles, legend_labels = fig.axes[-1].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    agree = "strict and robust KS AGREE" if result.strict_robust_agree else \
        "WARNING: strict and robust KS DISAGREE"
    fig.suptitle(f"{title}  -  {agree}".strip(" -"), fontsize=11, color=_INK)
    fig.tight_layout(rect=(0, 0.1, 1, 0.97))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
