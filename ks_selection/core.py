"""Kalai–Smorodinsky (KS) bargaining selection over a saved Pareto front.

The objectives are treated as negotiating parties. Each party has a worst
credible outcome (the nadir, its disagreement point) and a best achievable
outcome (the ideal, its aspiration point). KS picks the solution at which every
party has conceded the SAME FRACTION of its own achievable range.

On a discrete front the continuous KS point (where the nadir->ideal segment
crosses the front surface) almost never coincides with an actual solution, so we
use the standard discrete approximation: maximise the worst-off party's
normalised achievement, and among ties minimise the spread between parties.

This module is standalone: its only inputs are an (N, M) array of objective
values (plus optional per-solution ids / configurations) and a SelectionConfig.
It never touches the GA, the objectives, or the recommender.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import baselines
from .config import SelectionConfig


class InfeasibleFrontError(ValueError):
    """Raised when the hard minimums leave no solution on the front.

    The filter is never relaxed silently. ``report`` says how close the front
    came on each objective and which single candidate came closest overall.
    """

    def __init__(self, message: str, report: dict):
        super().__init__(message)
        self.report = report


# ---------------------------------------------------------------------------
# Data holders
# ---------------------------------------------------------------------------

@dataclass
class CleanFront:
    """The front after dropping non-finite rows, duplicates and infeasible rows."""

    raw: np.ndarray       # (n, M) values in their natural directions
    oriented: np.ndarray  # (n, M) same values, sign-flipped so every column is maximised
    positions: list       # row index of each solution in the caller's input
    ids: list
    params: list


@dataclass
class ReferencePoints:
    """Nadir / ideal pair, in the oriented (maximise) space."""

    mode: str             # "strict" or "robust"
    nadir: np.ndarray
    ideal: np.ndarray
    active: np.ndarray    # bool per objective: False if its range is degenerate


@dataclass
class SelectionResult:
    status: str                                   # "ok" or "too_small"
    config: SelectionConfig
    front: CleanFront
    warnings: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    reference_points: dict = field(default_factory=dict)   # mode -> ReferencePoints
    selected: dict = field(default_factory=dict)           # mode -> entry dict
    top_k: dict = field(default_factory=dict)              # mode -> [entry dict]
    strict_robust_agree: Optional[bool] = None
    method_picks: dict = field(default_factory=dict)       # method -> row index in front
    comparison: list = field(default_factory=list)
    nash_vs_ks: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        cfg = self.config
        return {
            "status": self.status,
            "objectives": [
                {"name": o.name, "key": o.key, "direction": o.direction,
                 "stakeholder": o.stakeholder, "worst_acceptable": o.worst_acceptable}
                for o in cfg.objectives
            ],
            "front_size_used": int(len(self.front.positions)),
            "dropped": self.dropped,
            "warnings": self.warnings,
            "reference_points": {
                mode: _refs_to_dict(refs, cfg) for mode, refs in self.reference_points.items()
            },
            "selected_solution": self.selected,
            "strict_robust_agree": self.strict_robust_agree,
            "top_k": self.top_k,
            "comparison": self.comparison,
            "nash_vs_ks": self.nash_vs_ks,
        }


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _warn(warnings: list, code: str, message: str, **extra) -> None:
    warnings.append({"code": code, "message": message, **extra})


def _to_raw(oriented_vec: np.ndarray, cfg: SelectionConfig) -> np.ndarray:
    """Undo the orientation (sign is +/-1, so it is its own inverse)."""
    return oriented_vec * np.array([o.sign for o in cfg.objectives])


def _named(vec, cfg: SelectionConfig) -> dict:
    return {name: float(v) for name, v in zip(cfg.names, vec)}


def _refs_to_dict(refs: ReferencePoints, cfg: SelectionConfig) -> dict:
    # Reported in RAW units so they read naturally; for a "min" objective the
    # nadir is therefore the LARGEST raw value on the front.
    return {
        "nadir": _named(_to_raw(refs.nadir, cfg), cfg),
        "ideal": _named(_to_raw(refs.ideal, cfg), cfg),
        "active": {name: bool(a) for name, a in zip(cfg.names, refs.active)},
    }


def rank_order(primary_desc: np.ndarray, secondary_asc: np.ndarray, decimals: int) -> np.ndarray:
    """Row order: primary descending, then secondary ascending, then input order.

    Rounding first means floating-point noise cannot break a genuine tie, and
    the final key (row index) makes the order fully deterministic.
    """
    p = np.round(primary_desc, decimals)
    s = np.round(secondary_asc, decimals)
    idx = np.arange(len(p))
    return np.lexsort((idx, s, -p))


# ---------------------------------------------------------------------------
# Step 0 + 1: cleaning and the feasibility filter
# ---------------------------------------------------------------------------

def _clean_front(values, ids, params, cfg: SelectionConfig, warnings: list, dropped: list) -> CleanFront:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != cfg.n_objectives:
        raise ValueError(
            f"front must have shape (N, {cfg.n_objectives}) matching the configured "
            f"objectives {cfg.names}; got {values.shape}"
        )
    n = len(values)
    ids = list(range(n)) if ids is None else list(ids)
    params = [None] * n if params is None else list(params)
    if len(ids) != n or len(params) != n:
        raise ValueError("ids and params must have one entry per solution")

    signs = np.array([o.sign for o in cfg.objectives])
    positions = np.arange(n)

    # --- NaN / inf: drop and log ---------------------------------------------
    finite = np.all(np.isfinite(values), axis=1)
    for i in positions[~finite]:
        bad = [name for name, v in zip(cfg.names, values[i]) if not np.isfinite(v)]
        dropped.append({"position": int(i), "id": ids[i], "reason": "non-finite",
                        "objectives": bad})
    if (~finite).any():
        _warn(warnings, "non_finite_dropped",
              f"dropped {int((~finite).sum())} solution(s) with NaN/inf objective values")
    positions = positions[finite]

    # Orient every objective to "maximise" before anything else is computed.
    oriented = values[positions] * signs

    # --- Deduplicate so repeats cannot bias the extremes ----------------------
    if len(positions):
        lo, hi = oriented.min(axis=0), oriented.max(axis=0)
        span = np.where(hi - lo > 0, hi - lo, 1.0)
        scaled = (oriented - lo) / span
        keep = []
        for r in range(len(positions)):
            if keep:
                diff = np.abs(scaled[keep] - scaled[r]).max(axis=1)
                hit = np.flatnonzero(diff <= cfg.dedup_tol)
                if hit.size:
                    first = keep[int(hit[0])]
                    dropped.append({"position": int(positions[r]), "id": ids[positions[r]],
                                    "reason": "duplicate",
                                    "duplicate_of": int(positions[first])})
                    continue
            keep.append(r)
        n_dup = len(positions) - len(keep)
        if n_dup:
            _warn(warnings, "duplicates_removed",
                  f"removed {n_dup} duplicate/near-duplicate solution(s) "
                  f"(tolerance {cfg.dedup_tol:g} of each objective's range)")
        positions, oriented = positions[keep], oriented[keep]

    # --- Feasibility filter on RAW values (filter first, select later) --------
    raw = oriented * signs
    feasible = np.ones(len(positions), dtype=bool)
    thresholds = [o.worst_acceptable for o in cfg.objectives]
    for k, (spec, thr) in enumerate(zip(cfg.objectives, thresholds)):
        if thr is None:
            continue
        # sign * raw >= sign * thr covers both ">= for max" and "<= for min".
        feasible &= spec.sign * raw[:, k] >= spec.sign * thr

    if not feasible.all():
        for r in np.flatnonzero(~feasible):
            misses = [
                spec.name for k, (spec, thr) in enumerate(zip(cfg.objectives, thresholds))
                if thr is not None and spec.sign * raw[r, k] < spec.sign * thr
            ]
            dropped.append({"position": int(positions[r]), "id": ids[positions[r]],
                            "reason": "below_minimum", "objectives": misses})
        _warn(warnings, "filter_removed",
              f"feasibility filter removed {int((~feasible).sum())} of {len(positions)} solution(s)")

    if len(positions) and not feasible.any():
        report = _infeasibility_report(raw, oriented, positions, ids, cfg)
        raise InfeasibleFrontError(
            "no solution on the Pareto front meets the configured minimums "
            f"({ {o.name: o.worst_acceptable for o in cfg.objectives if o.worst_acceptable is not None} }); "
            "the filter was NOT relaxed - see .report for how close the front came",
            report,
        )

    positions, oriented, raw = positions[feasible], oriented[feasible], raw[feasible]
    return CleanFront(
        raw=raw,
        oriented=oriented,
        positions=[int(p) for p in positions],
        ids=[ids[p] for p in positions],
        params=[params[p] for p in positions],
    )


def _infeasibility_report(raw, oriented, positions, ids, cfg: SelectionConfig) -> dict:
    per_objective = {}
    shortfall = np.zeros_like(raw)
    for k, spec in enumerate(cfg.objectives):
        best_raw = float(_to_raw(oriented.max(axis=0), cfg)[k])
        thr = spec.worst_acceptable
        entry = {"best_on_front": best_raw, "worst_acceptable": thr}
        if thr is not None:
            gap = max(0.0, spec.sign * (thr - best_raw))
            span = float(np.ptp(raw[:, k])) or abs(thr) or 1.0
            entry.update({
                "gap": gap,  # raw units; 0 means some solution clears this minimum alone
                "n_meeting": int((spec.sign * raw[:, k] >= spec.sign * thr).sum()),
            })
            shortfall[:, k] = np.maximum(0.0, spec.sign * (thr - raw[:, k])) / span
        per_objective[spec.name] = entry

    # Closest single candidate: smallest worst-case shortfall (as a fraction of range).
    worst = shortfall.max(axis=1)
    r = int(np.lexsort((np.arange(len(worst)), shortfall.sum(axis=1), worst))[0])
    return {
        "per_objective": per_objective,
        "closest_candidate": {
            "position": int(positions[r]),
            "id": ids[positions[r]],
            "raw": _named(raw[r], cfg),
            "shortfall_fraction_of_range": _named(shortfall[r], cfg),
        },
    }


# ---------------------------------------------------------------------------
# Step 2: nadir and ideal - the conceptual core
# ---------------------------------------------------------------------------

def compute_reference_points(oriented: np.ndarray, mode: str, cfg: SelectionConfig,
                             warnings: list) -> ReferencePoints:
    """Disagreement point (nadir) and aspiration point (ideal) for each party.

    ``oriented`` must be the CLEANED, FILTERED Pareto front with every column
    already turned into a to-be-maximised quantity.

    Bargaining reading
    ------------------
    NADIR[k] = the disagreement point of party k: the worst value objective k
        takes anywhere ON THE FRONT. If negotiation collapses and some other
        party gets its way outright, the solution that is chosen is still
        Pareto-optimal, so this is the worst k can credibly be left with.
        It is deliberately NOT the worst value in the whole population or search
        space: a threat has to be credible, and no rational negotiator settles
        on a dominated list, so those outcomes are not on the table.

    IDEAL[k] = the aspiration point of party k: the best value objective k
        reaches anywhere on the front, i.e. what k gets if it wins outright.
        No single solution normally attains all ideals at once. That is expected
        (it is exactly why there is something to negotiate) and is not a bug.

    ideal - nadir is party k's bargaining range. Normalising by it measures each
    party's gain as a fraction of what it could possibly gain, which makes
    objectives in incompatible units comparable WITHOUT inventing an exchange
    rate between them.

    Modes
    -----
    strict : nadir = min, ideal = max over the front.
    robust : nadir = low percentile, ideal = high percentile (config), so a
             single outlier solution cannot define a party's floor or ceiling
             by itself. Normalised values are clipped into [0, 1] afterwards.
    """
    if mode == "strict":
        nadir = oriented.min(axis=0)
        ideal = oriented.max(axis=0)
    elif mode == "robust":
        lo, hi = cfg.robust_percentiles
        nadir = np.percentile(oriented, lo, axis=0)
        ideal = np.percentile(oriented, hi, axis=0)
    else:
        raise ValueError(f"unknown mode {mode!r}")

    span = ideal - nadir
    scale = np.maximum(np.abs(ideal), np.abs(nadir))
    active = np.ones(len(span), dtype=bool)
    for k, spec in enumerate(cfg.objectives):
        s = scale[k] if scale[k] > 0 else 1.0
        if span[k] <= cfg.constant_range_abs_tol * max(s, 1.0):
            # A constant objective has nothing to negotiate over: it is excluded
            # from normalisation (n = 1.0 for everyone) and from the scores.
            active[k] = False
            _warn(warnings, "constant_objective",
                  f"[{mode}] '{spec.name}' is constant across the front "
                  f"(ideal == nadir == {float(_to_raw(ideal, cfg)[k]):.6g}); "
                  "excluded from normalisation, n set to 1.0",
                  mode=mode, objective=spec.name)
        elif span[k] / s < cfg.narrow_range_rel_tol:
            _warn(warnings, "narrow_range",
                  f"[{mode}] '{spec.name}' has almost no room to trade: ideal - nadir = "
                  f"{span[k]:.3g}, i.e. {span[k] / s:.2e} of its scale",
                  mode=mode, objective=spec.name)
    return ReferencePoints(mode=mode, nadir=nadir, ideal=ideal, active=active)


# ---------------------------------------------------------------------------
# Steps 3 + 4: normalise and score
# ---------------------------------------------------------------------------

def normalize(oriented: np.ndarray, refs: ReferencePoints, clip: bool) -> np.ndarray:
    """n[i][k] = (value - nadir) / (ideal - nadir): how far up its own range k got."""
    span = np.where(refs.active, refs.ideal - refs.nadir, 1.0)
    n = (oriented - refs.nadir) / span
    if clip:
        n = np.clip(n, 0.0, 1.0)
    n[:, ~refs.active] = 1.0
    return n


def ks_scores(n: np.ndarray, active: np.ndarray):
    """primary = worst-off party's achievement (maximise);
    secondary = gap between best- and worst-off party (minimise, tiebreak).

    Maximising the minimum, not merely minimising the spread: spread alone would
    happily pick (0.2, 0.2, 0.2), balanced but uniformly bad. Constant
    objectives are left out so their placeholder 1.0 cannot inflate the spread.
    """
    if not active.any():
        return np.ones(len(n)), np.zeros(len(n))
    a = n[:, active]
    return a.min(axis=1), a.max(axis=1) - a.min(axis=1)


def _tradeoff_line(n_row: np.ndarray, active: np.ndarray, cfg: SelectionConfig) -> str:
    idx = np.flatnonzero(active)
    if idx.size == 0:
        return "all objectives constant: nothing to trade"
    vals = n_row[idx]
    lo_k, hi_k = idx[int(np.argmin(vals))], idx[int(np.argmax(vals))]
    lo_v, hi_v = n_row[lo_k], n_row[hi_k]
    labels = [o.label for o in cfg.objectives]
    if hi_v - lo_v <= cfg.balanced_spread:
        return (f"balanced: every objective reaches {lo_v:.0%}-{hi_v:.0%} of its range "
                f"(weakest {labels[lo_k]})")
    return (f"favours {labels[hi_k]} ({hi_v:.0%} of range), "
            f"concedes most on {labels[lo_k]} ({lo_v:.0%})")


def _entry(r: int, rank: Optional[int], front: CleanFront, n: Optional[np.ndarray],
           primary, secondary, active, cfg: SelectionConfig) -> dict:
    e = {
        "rank": rank,
        "position": front.positions[r],
        "id": front.ids[r],
        "params": front.params[r],
        "raw": _named(front.raw[r], cfg),
    }
    if n is not None:
        e.update({
            "normalized": _named(n[r], cfg),
            "primary_min_normalized": float(primary[r]),
            "secondary_spread": float(secondary[r]),
            "tradeoff": _tradeoff_line(n[r], active, cfg),
        })
    return e


# ---------------------------------------------------------------------------
# Nash vs KS: the independence-of-irrelevant-alternatives probe
# ---------------------------------------------------------------------------

def _iia_probe(front: CleanFront, refs: ReferencePoints, ks_row: int, nash_row: int,
               cfg: SelectionConfig) -> dict:
    """Show the axiom on which Nash and KS part ways.

    Nash satisfies Independence of Irrelevant Alternatives: shrinking the
    feasible set while keeping the disagreement point and the winner leaves the
    Nash choice unchanged. KS drops IIA in favour of Individual Monotonicity:
    its reference line runs to the ideal point, so removing the solution that
    defines one party's aspiration lowers that party's ideal and can move the
    KS choice even though the removed solution was never chosen.

    For each active objective k we remove the (unchosen) solution that defines
    ideal[k], hold the nadir fixed, recompute the ideal, and re-run both.
    """
    rows = []
    o = front.oriented
    for k in np.flatnonzero(refs.active):
        spec = cfg.objectives[k]
        col = o[:, k]
        definer = int(np.lexsort((np.arange(len(col)), -col))[0])
        base = {"objective": spec.name, "removed_position": front.positions[definer]}
        if definer in (ks_row, nash_row):
            rows.append({**base, "skipped": "the aspiration-defining solution is itself "
                                             "a KS or Nash pick, so it is not irrelevant"})
            continue
        keep = np.array([r for r in range(len(o)) if r != definer])
        sub = o[keep]
        sub_refs = ReferencePoints(mode="iia", nadir=refs.nadir, ideal=sub.max(axis=0),
                                   active=refs.active & (sub.max(axis=0) - refs.nadir > 0))
        n_sub = normalize(sub, sub_refs, clip=True)
        p, s = ks_scores(n_sub, sub_refs.active)
        new_ks = int(keep[rank_order(p, s, cfg.tie_decimals)[0]])
        new_nash = int(keep[baselines.nash_bargaining(sub, refs.nadir, sub_refs.active,
                                                      cfg.tie_decimals)[0]])
        rows.append({
            **base,
            "ideal_before": float(_to_raw(refs.ideal, cfg)[k]),
            "ideal_after": float(_to_raw(sub_refs.ideal, cfg)[k]),
            "ks_changed": new_ks != ks_row,
            "ks_new_position": front.positions[new_ks],
            "nash_changed": new_nash != nash_row,
        })
    moved = [r["objective"] for r in rows if r.get("ks_changed")]
    return {
        "nash_position": front.positions[nash_row],
        "ks_position": front.positions[ks_row],
        "same_pick": nash_row == ks_row,
        "iia_trials": rows,
        "summary": (
            f"KS moved when the aspiration of {moved} was lowered; Nash never moved (IIA)"
            if moved else
            "KS did not move in any trial on this front; Nash never moves (IIA)"
        ),
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

METHOD_LABELS = {
    "existing": "Existing (closest to ideal)",
    "knee": "Knee point",
    "max_hv": "Max HV contribution",
    "nash": "Nash bargaining",
    "equal_weight": "Equal-weight sum",
    "ks_strict": "KS (strict)",
    "ks_robust": "KS (robust)",
}


def select(values, config: SelectionConfig, ids=None, params=None) -> SelectionResult:
    """Pick one solution from a Pareto front by Kalai–Smorodinsky bargaining.

    values : (N, M) array of RAW objective values, columns in config order.
    ids    : optional per-solution identifiers (default: row index).
    params : optional per-solution configuration (e.g. the chromosome).

    Raises InfeasibleFrontError if the hard minimums leave nothing.
    Deterministic: no randomness anywhere, all ties broken by input order.
    """
    cfg = config
    warnings, dropped = [], []

    # Step 1: clean + feasibility filter (before any selection).
    front = _clean_front(values, ids, params, cfg, warnings, dropped)
    result = SelectionResult(status="ok", config=cfg, front=front,
                             warnings=warnings, dropped=dropped)

    n_sol = len(front.positions)
    if n_sol < cfg.min_front_size:
        _warn(warnings, "front_too_small",
              f"only {n_sol} solution(s) remain after cleaning/filtering "
              f"(< {cfg.min_front_size}); selection is not meaningful, front returned as-is")
        result.status = "too_small"
        result.top_k = {"front_as_is": [
            _entry(r, None, front, None, None, None, None, cfg) for r in range(n_sol)
        ]}
        return result

    dominated = baselines.dominated_mask(front.oriented)
    if dominated.any():
        _warn(warnings, "dominated_solutions",
              f"{int(dominated.sum())} solution(s) are dominated by another input "
              "solution; the input may not be a true Pareto front",
              positions=[front.positions[r] for r in np.flatnonzero(dominated)])

    # Steps 2-5, twice: strict and robust.
    norm, picks = {}, {}
    for mode, clip in (("strict", False), ("robust", True)):
        refs = compute_reference_points(front.oriented, mode, cfg, warnings)
        n = normalize(front.oriented, refs, clip=clip)
        p, s = ks_scores(n, refs.active)
        order = rank_order(p, s, cfg.tie_decimals)
        result.reference_points[mode] = refs
        norm[mode] = (n, p, s, order)
        picks[f"ks_{mode}"] = int(order[0])
        result.top_k[mode] = [
            _entry(int(r), rank + 1, front, n, p, s, refs.active, cfg)
            for rank, r in enumerate(order[: cfg.top_k])
        ]
        result.selected[mode] = result.top_k[mode][0]

    result.strict_robust_agree = picks["ks_strict"] == picks["ks_robust"]
    if not result.strict_robust_agree:
        n_s, p_s, s_s, order_s = norm["strict"]
        _, _, _, order_r = norm["robust"]
        _warn(warnings, "STRICT_ROBUST_DISAGREE",
              "!! strict and robust KS selections DISAGREE "
              f"(strict -> position {front.positions[picks['ks_strict']]}, "
              f"robust -> position {front.positions[picks['ks_robust']]}). "
              "The front likely has outliers or the GA has not converged; "
              "do not trust the selection as-is.",
              strict_pick_rank_under_robust=int(np.flatnonzero(order_r == picks["ks_strict"])[0]) + 1,
              robust_pick_rank_under_strict=int(np.flatnonzero(order_s == picks["ks_robust"])[0]) + 1)

    # Baselines, all on the same cleaned front and the same strict nadir/ideal.
    refs_s = result.reference_points["strict"]
    n_s, p_s, s_s, order_s = norm["strict"]
    d = cfg.tie_decimals
    picks["existing"] = baselines.existing_heuristic(front.oriented, d)[0]
    picks["knee"] = baselines.knee_point(n_s, refs_s.active, d)[0]
    picks["max_hv"] = baselines.max_hv_contribution(n_s, refs_s.active, cfg.hv_ref_offset, d)[0]
    nash_row, nash_logp = baselines.nash_bargaining(front.oriented, refs_s.nadir, refs_s.active, d)
    picks["nash"] = nash_row
    if not np.isfinite(nash_logp[nash_row]):
        _warn(warnings, "nash_degenerate",
              "every solution sits at the nadir on at least one objective, so every Nash "
              "product is 0; the Nash pick is only the input-order tiebreak")
    picks["equal_weight"] = baselines.equal_weight(n_s, refs_s.active, d)[0]
    result.method_picks = {m: int(r) for m, r in picks.items()}

    ks_rank = np.empty(n_sol, dtype=int)
    ks_rank[order_s] = np.arange(1, n_sol + 1)
    for method in METHOD_LABELS:
        r = picks[method]
        result.comparison.append({
            "method": METHOD_LABELS[method],
            "key": method,
            "position": front.positions[r],
            "id": front.ids[r],
            "raw": _named(front.raw[r], cfg),
            "normalized_strict": _named(n_s[r], cfg),
            "min_normalized": float(p_s[r]),
            "spread": float(s_s[r]),
            "ks_strict_rank": int(ks_rank[r]),
            "same_as_ks_strict": r == picks["ks_strict"],
        })

    if cfg.iia_probe:
        result.nash_vs_ks = _iia_probe(front, refs_s, picks["ks_strict"], nash_row, cfg)
    return result


def select_from_records(records: list, config: SelectionConfig) -> SelectionResult:
    """Convenience wrapper for a saved front stored as a list of dicts.

    Objective values are read from each record by the configured ``key``.
    A record's ``id`` field (if any) becomes its id; its ``params`` field, or
    failing that every non-objective field, becomes its configuration.
    """
    keys = [o.key for o in config.objectives]
    values, ids, params = [], [], []
    for i, rec in enumerate(records):
        missing = [k for k in keys if k not in rec]
        if missing:
            raise KeyError(f"record {i} is missing objective key(s) {missing}")
        values.append([float(rec[k]) if rec[k] is not None else np.nan for k in keys])
        ids.append(rec.get("id", i))
        if "params" in rec:
            params.append(rec["params"])
        else:
            rest = {k: v for k, v in rec.items() if k not in keys and k != "id"}
            params.append(rest or None)
    values = np.asarray(values, dtype=np.float64).reshape(len(records), len(keys))
    return select(values, config, ids=ids, params=params)
