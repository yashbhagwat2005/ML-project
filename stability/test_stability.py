"""Tests for the stability-aware simulation.  Run:  python -m pytest stability -q

All tests use a small synthetic world, so they do not need KuaiRec.
"""
import numpy as np
import pytest

from stability import loop, sim, theory
from stability.optim import RankingProblem, RoundContext, knee_select, nash_select


def tiny_world(seed=0, delta=0.3, q=0.2, a=0.8, f=0.1, c=0.2):
    rng = np.random.default_rng(seed)
    m, n, N = 30, 60, 12
    owner = np.repeat(np.arange(N), n // N)
    strategic = np.zeros(N, dtype=bool)
    strategic[:8] = True
    return sim.World(s_hat=rng.random((m, n)), r=rng.random((m, n)), owner=owner, n_providers=N,
                     strategic=strategic, K=5, delta=delta, q=q, effort_cost=c, value=1.0,
                     catch_rate=a, false_flag=f)


def tiny_cfg(rounds=3):
    return {
        "population": {"revision_rate": 0.3, "selection_intensity": 5.0},
        "stability": {"invasion_fraction": 0.2, "safety_margin": 0.0, "detector_draws": 2},
        "optimiser": {"pop_size": 8, "gen_round0": 2, "gen_later": 1, "optimisation_users": 20},
        "simulation": {"rounds": rounds},
    }


# ---------------------------------------------------------------------------
# Closed form (Propositions 2 and 3)
# ---------------------------------------------------------------------------

def test_margin_is_zero_at_min_penalty():
    for a, f, kappa, c in [(0.8, 0.1, 0.0, 0.2), (0.9, 0.2, 0.3, 0.1), (0.7, 0.05, 0.1, 0.3)]:
        P = theory.min_penalty(a, f, kappa, c)
        assert abs(theory.scaled_margin(P, a, f, kappa, c)) < 1e-12


def test_simple_case_formula():
    # kappa = 0, v E0 = 1: Delta = (a - f) P - c
    assert np.isclose(theory.scaled_margin(0.5, 0.8, 0.1, 0.0, 0.2), (0.8 - 0.1) * 0.5 - 0.2)


def test_uninformative_detector_never_stable():
    for a in (0.1, 0.5, 0.9):
        for P in np.linspace(0, 1, 11):
            for kappa in (0.0, 0.2, 0.5):
                assert theory.scaled_margin(P, a, a, kappa, 0.2) < 0


def test_attainability_matches_min_penalty_below_one():
    for a, f, kappa, c in [(0.8, 0.1, 0.0, 0.2), (0.6, 0.5, 0.0, 0.2), (0.9, 0.1, 0.5, 0.3)]:
        assert theory.honesty_attainable(a, f, kappa, c) == (theory.min_penalty(a, f, kappa, c) < 1)


# ---------------------------------------------------------------------------
# Sanity check 1: frozen exposures match the closed form
# ---------------------------------------------------------------------------

def test_frozen_margin_matches_closed_form():
    a, f, P, c = 0.8, 0.1, 0.6, 0.2
    _, margins = theory.frozen_simulation(4000, 5, P, a, f, 0.0, c, eta=0.0, beta=5, x0=0.5, seed=1)
    assert abs(np.nanmean(margins) - ((a - f) * P - c)) < 0.02


@pytest.mark.parametrize("P,grows", [(0.6, True), (0.1, False)])
def test_honesty_grows_exactly_when_margin_positive(P, grows):
    shares, _ = theory.frozen_simulation(2000, 60, P, 0.8, 0.1, 0.0, 0.2, eta=0.3, beta=5, x0=0.5, seed=2)
    assert (shares[-1] > shares[0]) == grows


# ---------------------------------------------------------------------------
# Ranking, exposure, metrics
# ---------------------------------------------------------------------------

def test_exposure_has_mean_one_and_gini_bounds():
    w = tiny_world()
    lists = sim.top_k(w.s_hat, w.K)
    E = sim.exposure(w, lists)
    assert np.isclose(E.mean(), 1.0)
    assert 0 <= sim.gini(E) <= 1
    assert sim.gini(np.ones(5)) == 0


def test_top_k_is_sorted_descending():
    S = np.random.default_rng(3).random((4, 20))
    lists = sim.top_k(S, 5)
    vals = np.take_along_axis(S, lists, axis=1)
    assert (np.diff(vals, axis=1) <= 0).all()
    assert (lists == np.argsort(-S, axis=1)[:, :5]).all()


def test_true_ndcg_is_one_for_ideal_lists():
    w = tiny_world()
    lists = sim.top_k(w.r, w.K)
    assert np.isclose(sim.true_ndcg(w, lists, w.r), 1.0)


def test_no_cheating_leaves_true_quality_unchanged():
    # Sanity check 2: with delta = q = 0, cheating changes neither observed nor true scores.
    w = tiny_world(delta=0.0, q=0.0)
    z = np.zeros(w.n_providers)
    z[:4] = 1
    assert np.allclose(sim.true_quality(w, z), np.clip(w.r, 0, 1))
    assert np.allclose(sim.observed_scores(w, z), w.s_hat)


def test_imitation_only_changes_strategic_providers():
    w = tiny_world()
    z = np.zeros(w.n_providers)
    z[w.n_providers - 1] = 1          # a non-strategic provider marked as cheating stays as is
    pi = np.random.default_rng(4).random(w.n_providers)
    z2 = sim.imitation_update(w, z, pi, eta=1.0, beta=5, rng=np.random.default_rng(5))
    assert z2[~w.strategic].tolist() == z[~w.strategic].tolist()


def test_penalty_lowers_flagged_exposure():
    w = tiny_world()
    s_norm = sim.minmax_rows(w.s_hat)
    flags = np.zeros(w.n_providers)
    flags[0] = 1
    E_no = sim.exposure(w, sim.top_k(sim.scores(w, np.array([1, 0, 0.0]), s_norm, np.zeros(w.n_providers), flags), w.K))
    E_pen = sim.exposure(w, sim.top_k(sim.scores(w, np.array([1, 0, 1.0]), s_norm, np.zeros(w.n_providers), flags), w.K))
    assert E_pen[0] < E_no[0] or E_no[0] == 0


# ---------------------------------------------------------------------------
# Selection and the constrained problem
# ---------------------------------------------------------------------------

def test_nash_select_and_fallback():
    F = np.array([[0.9, 0.5, 0.5], [0.8, 0.3, 0.7], [0.5, 0.2, 0.9]])
    d = np.array([0.4, 0.4, 0.4])
    assert nash_select(F, d) in (0, 1, 2)
    assert nash_select(F, np.array([1.0, 1.0, 1.0])) is None
    assert knee_select(F) in (0, 1, 2)


def test_constraint_problem_shapes():
    w = tiny_world()
    z = np.zeros(w.n_providers)
    z[:4] = 1
    ctx = RoundContext(w, np.arange(20), z, sim.draw_flags(w, z, np.random.default_rng(0)), None,
                       0.2, 2, np.random.default_rng(1))
    prob = RankingProblem(ctx, stability="constraint", tau=0.05)
    out = {}
    prob._evaluate(np.array([[1, 0, 0], [1, 0, 1.0]]), out)
    assert out["F"].shape == (2, 3) and out["G"].shape == (2, 1)


# ---------------------------------------------------------------------------
# Sanity check 3: determinism of the full loop
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["nsga2_stability", "relevance_only", "weighted_sum"])
def test_same_seed_same_logs(method):
    w = tiny_world()
    users = np.arange(w.s_hat.shape[0])
    a = loop.run(method, 7, w, users, tiny_cfg()).drop(columns="seconds")
    b = loop.run(method, 7, w, users, tiny_cfg()).drop(columns="seconds")
    assert a.equals(b)
