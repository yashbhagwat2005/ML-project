"""Rival selection rules, run on the same cleaned front as KS.

Every function takes the front in the ORIENTED space (all objectives maximised)
or its strict normalisation, and returns (chosen_row, per_row_scores). Ties are
broken by rounding scores to ``decimals`` and then taking the lowest row index,
so every rule is deterministic.
"""
from __future__ import annotations

import numpy as np


def _argbest(scores: np.ndarray, decimals: int, maximize: bool) -> int:
    s = np.round(scores, decimals)
    s = np.where(np.isnan(s), -np.inf if maximize else np.inf, s)
    return int(np.argmax(s) if maximize else np.argmin(s))  # first occurrence wins ties


def dominated_mask(oriented: np.ndarray) -> np.ndarray:
    """True for rows weakly dominated (>= everywhere, > somewhere) by another row."""
    ge = np.all(oriented[None, :, :] >= oriented[:, None, :], axis=2)  # [i, j]: j >= i
    gt = np.any(oriented[None, :, :] > oriented[:, None, :], axis=2)
    return np.any(ge & gt, axis=1)


# ---------------------------------------------------------------------------
# 1. The existing OMNI-BAR heuristic
# ---------------------------------------------------------------------------

def existing_heuristic(oriented: np.ndarray, decimals: int):
    """Verbatim port of genetic_algorithm.py::run_nsga2_optimization's selector.

    Works in pymoo's minimisation space, normalises each objective by its range
    on the front (zero range -> 1.0) and picks the solution with the smallest
    Euclidean distance to the ideal point.

    Only the SELECTION_ACC_WEIGHT = 0.0 path (the default) can be reproduced:
    the optional extra NCF-relevance axis needs the chromosomes and NCF scores,
    which a saved front of objective values does not carry.
    """
    F = -oriented                                    # back to "lower is better"
    ideal_point = np.min(F, axis=0)
    max_point = np.max(F, axis=0)
    range_point = max_point - ideal_point
    range_point = np.where(range_point == 0, 1.0, range_point)
    distances = np.linalg.norm((F - ideal_point) / range_point, axis=1)
    return _argbest(distances, decimals, maximize=False), distances


# ---------------------------------------------------------------------------
# 2. Knee point
# ---------------------------------------------------------------------------

def knee_point(n: np.ndarray, active: np.ndarray, decimals: int):
    """Solution farthest beyond the hyperplane through the extreme solutions.

    The extreme solution of objective k is the one that is best on k. In 2-D the
    hyperplane is the line joining the two ends of the front, and this is the
    classic "maximum distance from the chord" knee (Das 1999; Deb & Gupta 2011).
    Distance is signed: positive means the solution bulges toward the ideal.

    If the extremes do not span a proper hyperplane (repeated extremes, or a
    normal with non-positive components), fall back to sum(n) = 1, the plane
    through the unit points in normalised space.
    """
    a = n[:, active]
    m = a.shape[1]
    if m < 2:
        scores = a.sum(axis=1) if m else np.zeros(len(n))
        return _argbest(scores, decimals, maximize=True), scores

    extremes = [int(np.lexsort((np.arange(len(a)), -a[:, k]))[0]) for k in range(m)]
    E = a[extremes]
    w = None
    if len(set(extremes)) == m and np.linalg.cond(E) < 1e12:
        w = np.linalg.solve(E, np.ones(m))       # plane: w . x = 1
        if not np.all(w > 0):
            w = None
    if w is None:
        w = np.ones(m)
    dist = (a @ w - 1.0) / np.linalg.norm(w)
    return _argbest(dist, decimals, maximize=True), dist


# ---------------------------------------------------------------------------
# 3. Maximum exclusive hypervolume contribution
# ---------------------------------------------------------------------------

def _hv_min(points: np.ndarray, ref: np.ndarray) -> float:
    """Exact hypervolume dominated by ``points`` (minimisation) w.r.t. ``ref``.

    Slices along the last objective and recurses (HSO); 2-D is a staircase sweep.
    Exact for any number of objectives. Cost grows roughly as N^(M-1): instant
    for M = 3 at a few hundred points, slow beyond M = 4 on large fronts.
    """
    pts = points[np.all(points < ref, axis=1)]
    if len(pts) == 0:
        return 0.0
    d = pts.shape[1]
    if d == 1:
        return float(ref[0] - pts[:, 0].min())
    if d == 2:
        pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
        hv, best_y = 0.0, ref[1]
        for x, y in pts:
            if y < best_y:
                hv += (ref[0] - x) * (best_y - y)
                best_y = y
        return hv
    pts = pts[np.argsort(pts[:, -1], kind="stable")]
    hv = 0.0
    for i in range(len(pts)):
        z_next = pts[i + 1, -1] if i + 1 < len(pts) else ref[-1]
        depth = z_next - pts[i, -1]
        if depth > 0:
            hv += _hv_min(pts[: i + 1, :-1], ref[:-1]) * depth
    return hv


def max_hv_contribution(n: np.ndarray, active: np.ndarray, ref_offset: float, decimals: int):
    """Solution whose removal loses the most hypervolume.

    Computed in strict-normalised space so no objective's units dominate the
    volume; the reference point sits ``ref_offset`` below the nadir on every
    active objective.
    """
    a = n[:, active]
    if a.shape[1] == 0:
        contrib = np.zeros(len(n))
        return _argbest(contrib, decimals, maximize=True), contrib
    pts = 1.0 - a                                   # minimisation, ideal at 0
    ref = np.full(a.shape[1], 1.0 + ref_offset)
    total = _hv_min(pts, ref)
    idx = np.arange(len(pts))
    contrib = np.array([total - _hv_min(pts[idx != i], ref) for i in idx])
    return _argbest(contrib, decimals, maximize=True), contrib


# ---------------------------------------------------------------------------
# 4. Nash bargaining
# ---------------------------------------------------------------------------

def nash_bargaining(oriented: np.ndarray, nadir: np.ndarray, active: np.ndarray, decimals: int):
    """Maximise prod_k (value[k] - nadir[k]) with the SAME disagreement point as KS.

    Computed as a sum of logs to avoid under/overflow; a solution at the nadir on
    any objective has product 0 (log -inf). Constant objectives are left out,
    since their gain is 0 for everyone and would zero every product.

    Nash is scale-invariant too (rescaling one objective rescales every product
    by the same factor), so it needs no normalisation. It differs from KS in the
    axiom it keeps: Nash keeps Independence of Irrelevant Alternatives, KS
    replaces it with Individual Monotonicity (see core._iia_probe).
    """
    gains = oriented[:, active] - nadir[active]
    gains = np.maximum(gains, 0.0)
    with np.errstate(divide="ignore"):
        logp = np.log(gains).sum(axis=1) if gains.shape[1] else np.zeros(len(oriented))
    return _argbest(logp, decimals, maximize=True), logp


# ---------------------------------------------------------------------------
# 5. Equal-weight scalarisation
# ---------------------------------------------------------------------------

def equal_weight(n: np.ndarray, active: np.ndarray, decimals: int):
    """Mean of the strict-normalised values (weight 1/M each, e.g. 0.33 for M=3)."""
    a = n[:, active]
    scores = a.mean(axis=1) if a.shape[1] else np.zeros(len(n))
    return _argbest(scores, decimals, maximize=True), scores
