"""Edge-case tests for ks_selection.   Run:  python -m pytest ks_selection -q"""
import json

import numpy as np
import pytest

from ks_selection import InfeasibleFrontError, SelectionConfig, select
from ks_selection.baselines import _hv_min


def cfg(m=3, directions=None, limits=None, **kw):
    directions = directions or ["max"] * m
    limits = limits or [None] * m
    return SelectionConfig.from_dict({
        "objectives": [{"name": f"o{k}", "key": f"o{k}", "direction": d, "worst_acceptable": t}
                       for k, (d, t) in enumerate(zip(directions, limits))],
        **kw,
    })


def random_front(n=40, m=3, seed=0):
    """Points on the positive orthant of a sphere: mutually non-dominated."""
    x = np.abs(np.random.default_rng(seed).normal(size=(n, m)))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def codes(result):
    return {w["code"] for w in result.warnings}


def test_deterministic():
    F = random_front()
    a = json.dumps(select(F, cfg()).to_dict(), default=str)
    b = json.dumps(select(F, cfg()).to_dict(), default=str)
    assert a == b


def test_min_direction_is_equivalent_to_negated_max():
    F = random_front()
    G = F.copy()
    G[:, 1] = -G[:, 1]
    r1 = select(F, cfg())
    r2 = select(G, cfg(directions=["max", "min", "max"]))
    assert r1.selected["strict"]["position"] == r2.selected["strict"]["position"]
    assert r1.method_picks == r2.method_picks


def test_maximin_beats_pure_balance():
    # (0.2,0.2,0.2) is perfectly balanced but uniformly bad; KS must not pick it.
    F = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.2, .2, .2], [.6, .5, .55], [.9, .1, .3]])
    r = select(F, cfg())
    assert r.selected["strict"]["position"] == 4


def test_constant_objective_excluded():
    F = random_front(m=2)
    F = np.column_stack([F, np.full(len(F), 0.7)])
    r = select(F, cfg())
    assert "constant_objective" in codes(r)
    assert all(e["normalized"]["o2"] == 1.0 for e in r.top_k["strict"])
    assert not r.reference_points["strict"].active[2]


def test_narrow_range_warning():
    F = random_front()
    F[:, 0] = 1000.0 + F[:, 0] * 1e-4
    assert "narrow_range" in codes(select(F, cfg()))


def test_non_finite_dropped_and_logged():
    F = random_front()
    F[3, 1] = np.nan
    F[7, 0] = np.inf
    r = select(F, cfg())
    assert {d["position"] for d in r.dropped if d["reason"] == "non-finite"} == {3, 7}
    assert 3 not in r.front.positions and 7 not in r.front.positions


def test_duplicates_removed_before_reference_points():
    F = random_front(10)
    G = np.vstack([F, F[[2, 2, 5]], F[5] + 1e-12])
    r = select(G, cfg())
    assert len(r.front.positions) == 10
    assert sum(d["reason"] == "duplicate" for d in r.dropped) == 4


def test_filter_runs_before_nadir():
    F = random_front()
    r = select(F, cfg(limits=[0.3, None, None]))
    assert r.front.raw[:, 0].min() >= 0.3
    assert r.reference_points["strict"].nadir[0] >= 0.3


def test_infeasible_raises_with_report():
    F = random_front()
    with pytest.raises(InfeasibleFrontError) as e:
        select(F, cfg(limits=[0.9, 0.9, None]))
    rep = e.value.report
    assert set(rep["per_objective"]) == {"o0", "o1", "o2"}
    assert "closest_candidate" in rep


def test_infeasible_with_min_direction_limit():
    F = random_front()
    G = F.copy()
    G[:, 0] = -G[:, 0]
    # For a "min" objective the limit is an upper bound on the raw value.
    r = select(G, cfg(directions=["min", "max", "max"], limits=[-0.3, None, None]))
    assert r.front.raw[:, 0].max() <= -0.3


def test_too_small_returns_front_as_is():
    r = select(random_front(2), cfg())
    assert r.status == "too_small"
    assert len(r.top_k["front_as_is"]) == 2
    assert "front_too_small" in codes(r)


def test_outlier_triggers_disagreement():
    # A tight cluster plus one far outlier that single-handedly sets ideal[0].
    base = random_front(60, seed=3) * 0.5 + 0.25
    outlier = np.array([[5.0, base[:, 1].min() - 0.01, base[:, 2].min() - 0.01]])
    F = np.vstack([base, outlier])
    r = select(F, cfg())
    assert not r.strict_robust_agree
    assert "STRICT_ROBUST_DISAGREE" in codes(r)
    # Robust normalised values are clipped into [0, 1].
    for e in r.top_k["robust"]:
        assert all(0.0 <= v <= 1.0 for v in e["normalized"].values())


def test_generalises_past_three_objectives():
    r = select(random_front(20, m=5), cfg(m=5))
    assert r.status == "ok" and len(r.comparison) == 7
    assert len(r.selected["strict"]["normalized"]) == 5


def test_nash_never_moves_in_iia_probe():
    for seed in range(5):
        r = select(random_front(30, seed=seed), cfg())
        assert not any(t.get("nash_changed") for t in r.nash_vs_ks["iia_trials"])


def test_existing_heuristic_matches_ga_formula():
    F = random_front()
    r = select(F, cfg())
    Fm = -F                                     # genetic_algorithm.py works on -objectives
    ideal = Fm.min(0)
    rng = Fm.max(0) - ideal
    expected = int(np.argmin(np.linalg.norm((Fm - ideal) / rng, axis=1)))
    assert r.comparison[0]["position"] == expected


def test_hypervolume_exact():
    pts = np.array([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0]])
    assert _hv_min(pts, np.array([4.0, 4.0])) == pytest.approx(6.0)
    cube = np.array([[0.0, 0.0, 0.0]])
    assert _hv_min(cube, np.array([1.0, 2.0, 3.0])) == pytest.approx(6.0)
    two = np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    # union of [0,2]^2 x [1,2] (4) and [1,2]^2 x [0,2] (2) minus overlap [1,2]^2 x [1,2] (1)
    assert _hv_min(two, np.array([2.0, 2.0, 2.0])) == pytest.approx(5.0)
