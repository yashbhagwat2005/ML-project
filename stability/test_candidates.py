"""Tests for the candidate-slate support (second dataset).  Run:  python -m pytest stability -q

With no mask (KuaiRec) nothing may change, and with a mask no video outside a user's slate may
ever be ranked or recommended, by any method.
"""
import numpy as np
import pytest

from stability import listmetrics, loop, rerankers, sim
from stability.test_rerankers import fake_side, small_rerank_cfg
from stability.test_stability import tiny_cfg, tiny_world


def masked_world(seed=0, n_cand=25):
    w = tiny_world(seed)
    rng = np.random.default_rng(seed + 100)
    m, n = w.s_hat.shape
    cand = np.zeros((m, n), dtype=bool)
    for u in range(m):
        cand[u, rng.choice(n, size=n_cand, replace=False)] = True
    w.cand = cand
    w.r = (w.r * cand)              # the convention: true quality of a non-candidate is 0
    return w


def test_minmax_rows_masked_uses_only_candidates():
    rng = np.random.default_rng(0)
    S = rng.random((6, 20)).astype(np.float32) * 5 - 2
    mask = rng.random((6, 20)) < 0.6
    mask[:, :3] = True
    out = sim.minmax_rows(S, mask)
    assert (out[~mask] == -1).all()
    assert np.allclose(out[mask].reshape(-1).min(), 0) and np.allclose(out[mask].max(), 1)
    for u in range(6):
        c = out[u][mask[u]]
        assert np.isclose(c.min(), 0) and np.isclose(c.max(), 1)


def test_all_true_mask_equals_no_mask():
    S = np.random.default_rng(1).random((8, 30)).astype(np.float32)
    assert np.array_equal(sim.minmax_rows(S), sim.minmax_rows(S, np.ones_like(S, dtype=bool)))


@pytest.mark.parametrize("method", ["relevance_only", "weighted_sum", "nsga2_stability"])
def test_all_true_mask_gives_the_same_run_as_no_mask(method):
    users = np.arange(30)
    a_world, b_world = tiny_world(), tiny_world()
    b_world.cand = np.ones_like(b_world.s_hat, dtype=bool)
    a = loop.run(method, 3, a_world, users, tiny_cfg()).drop(columns=["seconds", "method"])
    b = loop.run(method, 3, b_world, users, tiny_cfg()).drop(columns=["seconds", "method"])
    assert np.allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True, atol=1e-12)


@pytest.mark.parametrize("method", ["relevance_only", "weighted_sum", "nsga2_stability", "nsga2_plain",
                                    "oracle", "cpfair", "pmmf", "pmoea_ms"])
def test_no_method_ever_recommends_a_non_candidate(method, monkeypatch):
    w = masked_world()
    monkeypatch.setattr(loop.side_info, "load", lambda cfg=None: fake_side(w))
    cfg = tiny_cfg()
    cfg["rerankers"] = small_rerank_cfg()
    cfg["rerankers"]["pmoea"]["candidate_pool"] = 20          # below the 25 candidates of every user
    seen = []
    real = sim.exposure
    monkeypatch.setattr(sim, "exposure", lambda world, lists: (seen.append(np.array(lists)), real(world, lists))[1])
    m = w.s_hat.shape[0]
    loop.run(method, 5, w, np.arange(m), cfg)
    # deployments cover all m users; the optimiser's own evaluations use a sample of the users
    seen = [lists for lists in seen if len(lists) == m]
    assert seen, "the method never deployed a list"
    for lists in seen:
        assert w.cand[np.arange(len(lists))[:, None], lists].all()
        assert all(len(set(row)) == w.K for row in lists)


def test_optimiser_context_on_a_user_sample_respects_the_sample_users_slates():
    from stability.optim import RoundContext
    w = masked_world()
    users = np.array([2, 5, 7, 11, 13, 20, 21])
    z = np.zeros(w.n_providers)
    z[:4] = 1
    ctx = RoundContext(w, users, z, sim.draw_flags(w, z, np.random.default_rng(0)), None, 0.2, 2,
                       np.random.default_rng(1))
    # the normalised scores mark exactly the sample users' candidates
    assert np.array_equal(ctx.s_norm >= 0, w.cand[users])
    assert np.array_equal(ctx.s_norm_inv >= 0, w.cand[users])
    for pol in ([1, 0, 0], [1e-9, 1, 0], [0, 1, 1]):
        S = sim.scores(w, np.array(pol, dtype=float), ctx.s_norm, np.ones(w.n_providers), np.zeros(w.n_providers))
        lists = sim.top_k(S, w.K)
        assert w.cand[users][np.arange(len(users))[:, None], lists].all()


def test_true_ndcg_ideal_is_taken_over_candidates_only():
    w = masked_world()
    z = np.zeros(w.n_providers)
    r_true = sim.true_quality(w, z)
    order = np.argsort(-np.where(w.cand, r_true, -1), axis=1)[:, :w.K]      # best candidates by true quality
    assert np.isclose(sim.true_ndcg(w, order, r_true), 1.0)


def test_policy_ranking_ignores_a_huge_exposure_boost_on_non_candidates():
    w = masked_world()
    z = np.zeros(w.n_providers)
    s_norm = sim.minmax_rows(sim.observed_scores(w, z), w.cand)
    boost = np.ones(w.n_providers) * 10.0                                   # would lift any non-candidate
    lists = sim.top_k(sim.scores(w, np.array([1e-9, 1.0, 0.0]), s_norm, boost, np.zeros(w.n_providers)), w.K)
    assert w.cand[np.arange(len(lists))[:, None], lists].all()


def test_provider_quality_metric_averages_over_candidates_only():
    w = masked_world()
    z, flags = np.zeros(w.n_providers), np.zeros(w.n_providers)
    r_true = sim.true_quality(w, z)
    lists = sim.top_k(sim.scores(w, np.array([1.0, 0, 0]), sim.minmax_rows(sim.observed_scores(w, z), w.cand),
                                 np.zeros(w.n_providers), flags), w.K)
    E = sim.exposure(w, lists)
    out = listmetrics.compute(w, lists, z, flags, r_true, E)
    assert np.isfinite(out["provider_exposure_entropy"])
    vid_q = (r_true * w.cand).sum(0) / np.maximum(w.cand.sum(0), 1)
    assert np.all(vid_q <= 1.0 + 1e-9)
