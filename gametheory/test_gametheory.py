"""Unit tests for the BARGAIN-Rec list bargaining solver.  Run:  python -m pytest gametheory -q

Toy problems use N = 6 candidates and K = 2 slots, so every deterministic list can be
enumerated and random feasible policies can be sampled. Each candidate carries three
values (consumer = DOPM, producer = serendipity, system = accuracy), as in problem.py.
No data files or trained models are needed.
"""
import itertools

import numpy as np
import pytest
import torch

from gametheory import ListProblem, SolverConfig, solve_bargaining
from gametheory.sinkhorn import decode_ranking, sinkhorn
from gametheory.solvers import (ideal_point, minimum_point, nash_objective, player_value,
                                ranking_policy)

CFG = SolverConfig(max_iter=300)   # vanilla Frank-Wolfe is sublinear; 300 steps is close enough here


def toy(seed=0, scale=(1.0, 1.0, 1.0)):
    """Three conflicting players: each candidate is good for some players, bad for others."""
    rng = np.random.default_rng(seed)
    N, K = 6, 2
    values = rng.uniform(0.0, 1.0, size=(1, N, 3)) * np.asarray(scale)
    return ListProblem(values=values, K=K)


def random_policy(problem, rng):
    Q, _ = sinkhorn(torch.tensor(np.exp(rng.normal(size=(problem.N, problem.N)))))
    return Q[None]


def all_lists(problem):
    return list(itertools.permutations(range(problem.N), problem.K))


def list_value(problem, rows):
    return problem.values[0, list(rows)].mean(0)


# --- the problem -----------------------------------------------------------------------

def test_utilities_are_list_means():
    p = toy()
    for rows in all_lists(p)[:10]:
        assert np.allclose(player_value(p, ranking_policy(p, rows)), list_value(p, rows))


def test_linear_weight_matrix_matches_utilities():
    p = toy()
    coef = np.array([0.2, -0.5, 1.3])
    rng = np.random.default_rng(0)
    for _ in range(20):
        Q = random_policy(p, rng)
        W = p.linear_weight_matrix(coef)
        lhs = float((Q[0, :, : p.K].numpy() * W).sum())
        assert np.isclose(lhs, float(coef @ player_value(p, Q)), atol=1e-9)


def test_list_problem_rejects_bad_shapes():
    with pytest.raises(ValueError):
        ListProblem(values=np.ones((1, 3, 2)), K=2)          # needs 3 players
    with pytest.raises(ValueError):
        ListProblem(values=np.ones((1, 3, 3)), K=5)          # K > N


def test_decode_ranking_recovers_a_one_hot_list():
    p = toy()
    rows = [4, 1]
    Q = ranking_policy(p, rows)[0].numpy()[:, : p.K]
    assert list(decode_ranking(Q)) == rows


# --- ideal and minimum points ----------------------------------------------------------

def test_ideal_and_minimum_bound_every_list():
    p = toy()
    ideal, worst = ideal_point(p, CFG), minimum_point(p, CFG)
    vals = np.array([list_value(p, r) for r in all_lists(p)])
    assert np.allclose(vals.max(0), ideal)
    assert np.allclose(vals.min(0), worst)


# --- the bargaining solutions ----------------------------------------------------------

@pytest.mark.parametrize("mode", ["nash", "ks"])
def test_solution_is_a_valid_list(mode):
    p = toy()
    out = solve_bargaining(p, mode, cfg=CFG)
    rows = out["rows"]
    assert len(rows) == p.K and len(set(rows.tolist())) == p.K
    pol = out["policy"]
    assert np.allclose(pol.sum(0), 1.0, atol=1e-3)      # every slot filled once
    assert pol.sum(1).max() <= 1.0 + 1e-3                # no candidate over-used


@pytest.mark.parametrize("mode", ["nash", "ks"])
def test_every_player_gains_over_disagreement(mode):
    p = toy()
    out = solve_bargaining(p, mode, cfg=CFG)
    assert (out["utilities"] > out["disagreement"]).all()
    assert (out["gains"] > 0).all()


def test_nash_beats_random_feasible_policies():
    p = toy()
    out = solve_bargaining(p, "nash", cfg=CFG)
    F = nash_objective((1 / 3, 1 / 3, 1 / 3), out["disagreement"])
    best = float(F(torch.tensor(out["utilities"])))
    rng = np.random.default_rng(1)
    for _ in range(150):
        val = float(F(torch.tensor(player_value(p, random_policy(p, rng)))))
        if np.isfinite(val):
            assert val <= best + 1e-4


def test_nash_policy_not_dominated_by_any_list():
    p = toy()
    U = solve_bargaining(p, "nash", cfg=CFG)["utilities"]
    for rows in all_lists(p):
        V = list_value(p, rows)
        assert not ((V >= U - 1e-6).all() and (V > U + 1e-4).any())


def test_ks_maximises_worst_normalised_gain():
    p = toy()
    out = solve_bargaining(p, "ks", cfg=CFG)
    span = np.maximum(out["ideal"] - out["disagreement"], 1e-12)
    best = out["gains"].min()
    rng = np.random.default_rng(3)
    for _ in range(150):
        g = (player_value(p, random_policy(p, rng)) - out["disagreement"]) / span
        assert g.min() <= best + 1e-3


def test_nash_is_invariant_to_player_units_under_reservation_points():
    """Rescaling one player's units (x1000) leaves the Nash gains and list unchanged when
    the disagreement point is a reservation fraction (it rescales with the player).
    The adversarial point is not invariant: it maximises the other players' raw sum."""
    frac = (0.3, 0.3, 0.3)
    a = solve_bargaining(toy(), "nash", disagreement="reservation", reservation=frac, cfg=CFG)
    b = solve_bargaining(toy(scale=(1.0, 1.0, 1000.0)), "nash", disagreement="reservation",
                         reservation=frac, cfg=CFG)
    assert np.allclose(a["gains"], b["gains"], atol=1e-2)
    # The Nash optimum can be a mixed policy, so compare the mass on each candidate; the
    # rounded list can flip between near-tied candidates.
    assert np.allclose(a["policy"].sum(1), b["policy"].sum(1), atol=0.1)


def test_final_list_is_ordered_by_order_score():
    p = toy()
    out = solve_bargaining(p, "nash", cfg=CFG)
    s = p.order_score[0, out["rows"]]
    assert (np.diff(s) <= 1e-12).all()


# --- disagreement points ---------------------------------------------------------------

def test_adversarial_disagreement_is_below_ideal():
    out = solve_bargaining(toy(), "nash", cfg=CFG)
    assert (out["disagreement"] <= out["ideal"] + 1e-9).all()


def test_popularity_disagreement_runs():
    p = toy()
    pop = np.arange(p.N, dtype=float)
    out = solve_bargaining(p, "nash", disagreement="popularity", popularity=pop, cfg=CFG)
    assert (out["utilities"] > out["disagreement"]).all()


def test_infeasible_reservation_is_lowered_and_reported():
    out = solve_bargaining(toy(), "nash", disagreement="reservation",
                           reservation=(1.5, 1.5, 1.5), cfg=CFG)
    assert out["lowered_disagreement"]
    assert (out["utilities"] > out["disagreement"]).all()


def test_unknown_modes_raise():
    p = toy()
    with pytest.raises(ValueError):
        solve_bargaining(p, "stackelberg", cfg=CFG)
    with pytest.raises(ValueError):
        solve_bargaining(p, "nash", disagreement="nope", cfg=CFG)
