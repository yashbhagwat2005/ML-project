"""Tests for the multi-stakeholder re-ranking baselines.  Run:  python -m pytest stability -q

Synthetic data only. The P-MMF tests compare against the authors' vendored code, so they check
that the fast solver changes nothing about the method.
"""
import importlib.util
import os

import numpy as np
import pytest

from stability import listmetrics, loop, rerankers, sim
from stability.side_info import SideInfo
from stability.test_stability import tiny_cfg, tiny_world

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def official_pmmf():
    spec = importlib.util.spec_from_file_location("official_pmmf_test", os.path.join(BASE, "external", "pmmf", "p_mmf.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_project_dual_is_feasible_and_matches_official_solver(official_pmmf):
    rng = np.random.default_rng(0)
    active = 0
    for _ in range(40):
        m = int(rng.integers(3, 40))
        rho = rng.random(m) + 0.05
        rho = (1 + 1 / m) * rho / rho.sum()
        d = rng.normal(-0.3, 1.0, m) * 10 ** rng.uniform(-2, 1)
        lam = 10 ** rng.uniform(-2, 0)
        mine = rerankers.project_dual(d, rho, lam)
        assert (np.cumsum(rho * mine) >= -lam - 1e-9).all()                 # feasible
        official = official_pmmf.CPU_layer(d, rho, lam)
        # The official solver is only accurate to ~1e-3 of the solution scale; mine is exact.
        assert np.abs(mine - official).max() <= 5e-3 * max(np.abs(official).max(), 1e-9)
        active += int((np.cumsum(rho * d) < -lam).any())
    assert active >= 5          # the constraints really were binding in some cases


def test_fast_allocation_is_identical_to_official(official_pmmf):
    rng = np.random.default_rng(3)
    n_prov, n_items, T, K = 30, 300, 64, 5
    owner = np.concatenate((np.arange(n_prov), rng.integers(0, n_prov, n_items - n_prov)))
    A = np.zeros((n_items, n_prov))
    A[np.arange(n_items), owner] = 1
    rho = (1 + 1 / n_prov) * A.sum(0) / A.sum()
    ui = rng.random((T, n_items))
    for eta in (1e-3, 5.0):
        off = official_pmmf.pmmf_allocate(ui, A, rho, K, eta=eta, alpha=0.1, lambd=0.1)
        fast = rerankers.pmmf_allocate_fast(ui, owner, n_prov, rho, K, eta, 0.1, 0.1)
        assert all(np.array_equal(a, b) for a, b in zip(off, fast))


def fake_side(world, seed=0):
    rng = np.random.default_rng(seed)
    m, n = world.s_hat.shape
    topics = (rng.random((n, 5)) < 0.4).astype(np.float32)
    topics[np.arange(n), rng.integers(0, 5, n)] = 1.0
    return SideInfo(rng.random(m) * 100 + 1, rng.random(n) * 1000, topics)


def small_rerank_cfg():
    return {
        "cpfair": {"mode": "CP", "uepsilon": 5e-6, "iepsilon": 5e-7, "topk": 10,
                   "short_head_frac": 0.2, "active_user_frac": 0.1},
        "cpfair_strong": {"mode": "CP", "uepsilon": 0.5, "iepsilon": 0.05, "topk": 10,
                          "short_head_frac": 0.2, "active_user_frac": 0.1},
        "pmmf": {"lambd": 0.1, "eta": 1e-3, "alpha": 0.1, "batch_size": 16},
        "pmoea": {"n_solutions": 6, "n_parents": 3, "p_mutation": 0.5, "generations": 2, "candidate_pool": 20},
    }


@pytest.mark.parametrize("name", rerankers.NAMES)
def test_rerankers_return_valid_lists(name):
    w = tiny_world()
    side = fake_side(w)
    s_norm = sim.minmax_rows(sim.observed_scores(w, np.zeros(w.n_providers)))
    lists = rerankers.deploy(name, w, side, s_norm, small_rerank_cfg()[name], np.random.default_rng(0))
    m, n = s_norm.shape
    assert lists.shape == (m, w.K)
    assert lists.min() >= 0 and lists.max() < n
    assert all(len(set(row)) == w.K for row in lists)           # no repeated item in a list


@pytest.mark.parametrize("method", ["cpfair", "cpfair_strong", "pmmf", "pmoea_ms"])
def test_rerank_methods_run_in_the_loop_and_are_deterministic(method, monkeypatch):
    w = tiny_world()
    monkeypatch.setattr(loop.side_info, "load", lambda cfg=None: fake_side(w))
    cfg = tiny_cfg()
    cfg["rerankers"] = small_rerank_cfg()
    users = np.arange(w.s_hat.shape[0])
    a = loop.run(method, 7, w, users, cfg)
    b = loop.run(method, 7, w, users, cfg)
    assert a.drop(columns="seconds").equals(b.drop(columns="seconds"))
    lm = a.attrs["listmetrics"]
    assert len(lm) == cfg["simulation"]["rounds"] and "provider_exposure_entropy" in lm.columns
    assert np.isnan(a[["w1", "w2", "w3"]].to_numpy()).all()     # no policy vector for a re-ranker


def test_even_exposure_gives_entropy_one_and_equal_share():
    w = tiny_world()
    N, K = w.n_providers, w.K
    m = N * 3
    # Every user gets K items from distinct, rotating providers: a perfectly even spread.
    lists = np.array([[((u * K + k) % N) * (w.s_hat.shape[1] // N) for k in range(K)] for u in range(m)])
    z = np.zeros(N)
    flags = np.zeros(N)
    r = np.random.default_rng(0).random((m, w.s_hat.shape[1]))
    E = sim.exposure(w, lists)
    out = listmetrics.compute(w, lists, z, flags, r, E)
    assert out["provider_exposure_entropy"] > 0.99
    assert out["top10pct_provider_share"] < 0.2
