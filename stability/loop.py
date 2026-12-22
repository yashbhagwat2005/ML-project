"""The round loop of plan Section 6.5 for one method and one seed.

Every method shares the data, the starting strategies, the detector's random numbers and the
imitation random numbers for a given seed (common random numbers), so the only difference
between runs is how the ranking policy is chosen each round.
"""
import time

import numpy as np
import pandas as pd

from . import listmetrics, rerankers, sim, side_info
from .optim import RankingProblem, RoundContext, knee_select, nash_select, run_moo

METHODS = {
    # name: (algorithm, stability, margin_mode, fixed_w3, selection, sees_true_quality)
    "nsga2_plain": ("nsga2", None, "both", None, "nash", False),
    "nsga2_stability": ("nsga2", "constraint", "both", None, "nash", False),
    "nsga2_stability_objective": ("nsga2", "objective", "both", None, "nash", False),
    "nsga2_stability_now": ("nsga2", "constraint", "now", None, "nash", False),
    "nsga2_stability_inv": ("nsga2", "constraint", "inv", None, "nash", False),
    "nsga2_stability_knee": ("nsga2", "constraint", "both", None, "knee", False),
    "nsga2_fixed_penalty": ("nsga2", None, "both", 1.0, "nash", False),
    "nsga3_plain": ("nsga3", None, "both", None, "nash", False),
    "moead_plain": ("moead", None, "both", None, "nash", False),
    "weighted_sum": ("grid", None, "both", None, "sum", False),
    "relevance_only": ("fixed", None, "both", None, "fixed", False),
    "oracle": ("nsga2", None, "both", None, "nash", True),
    # Multi-stakeholder re-ranking baselines (stability/rerankers.py). They build the lists
    # directly, so they have no policy w: the 5th field names the re-ranker.
    "cpfair": ("rerank", None, "both", None, "cpfair", False),
    "cpfair_strong": ("rerank", None, "both", None, "cpfair_strong", False),
    "pmmf": ("rerank", None, "both", None, "pmmf", False),
    "pmoea_ms": ("rerank", None, "both", None, "pmoea", False),
}

RERANK = {name for name, spec in METHODS.items() if spec[0] == "rerank"}

W0 = np.array([1.0, 0.0, 0.0])   # relevance-only policy, also the bargaining disagreement point


def build_world(data, pop_cfg, K, rng):
    """World with a random strategic subset of eligible providers (plan 7.3)."""
    N = len(data.provider_ids)
    eligible = np.flatnonzero(data.eligible)
    n_strat = max(2, int(round(pop_cfg["strategic_fraction"] * len(eligible))))
    strategic = np.zeros(N, dtype=bool)
    strategic[rng.choice(eligible, size=n_strat, replace=False)] = True
    return sim.World(
        s_hat=data.s_hat, r=data.r, owner=data.owner, n_providers=N, strategic=strategic, K=K,
        cand=getattr(data, "cand", None),
        delta=pop_cfg["boost_sd_multiple"] * float(np.std(data.s_hat)),
        q=pop_cfg["quality_drop_sd_multiple"] * float(np.std(data.r)),
        effort_cost=pop_cfg["effort_cost"], value=pop_cfg["value_per_exposure"],
        catch_rate=pop_cfg["catch_rate"], false_flag=pop_cfg["false_flag_rate"])


def initial_strategies(world, rng):
    """Half of the strategic providers cheat, chosen at random (plan 6.5 step 1)."""
    z = np.zeros(world.n_providers)
    strat = np.flatnonzero(world.strategic)
    z[rng.choice(strat, size=len(strat) // 2, replace=False)] = 1.0
    return z


def _choose_policy(method, world, users, z, flags, boost, cfg, seed, t, warm_X, rng):
    algo, stability, mode, fixed_w3, selection, use_true = METHODS[method]
    if algo == "fixed":
        return W0.copy(), warm_X, {"feasible": True, "front": 1}

    ctx = RoundContext(world, users, z, flags, boost, cfg["stability"]["invasion_fraction"],
                       cfg["stability"]["detector_draws"], rng, use_true=use_true)

    if algo == "grid":
        grid = np.linspace(0, 1, 5)
        cands = np.array([[a, b, c] for a in grid for b in grid for c in grid])
        F = np.array([ctx.evaluate(w) for w in cands])
        lo, hi = F.min(0), F.max(0)
        norm = (F - lo) / np.maximum(hi - lo, 1e-12)
        score = norm[:, 0] + (1 - norm[:, 1]) + norm[:, 2]
        return cands[int(np.argmax(score))], warm_X, {"feasible": True, "front": len(cands)}

    opt = cfg["optimiser"]
    problem = RankingProblem(ctx, stability=stability, tau=cfg["stability"]["safety_margin"],
                             margin_mode=mode, fixed_w3=fixed_w3)
    n_gen = opt["gen_round0"] if t == 0 else opt["gen_later"]
    X, F, G, pop_X, feasible = run_moo(problem, algo, opt["pop_size"], n_gen, warm_X, seed * 1000 + t)
    F3 = np.column_stack([-F[:, 0], F[:, 1], -F[:, 2]])   # back to (F1, F2, F3)

    pick = None
    if selection == "nash":
        d = np.array(ctx.evaluate(W0))
        d = np.array([d[0], 1.0 - d[1], d[2]])
        pick = nash_select(F3, d)
    if pick is None:
        pick = knee_select(F3)
    return problem.full_w(X[pick]), pop_X, {"feasible": bool(feasible), "front": len(X)}


def run(method, seed, world, data_users, cfg):
    """Run T rounds; returns a per-round log DataFrame."""
    T = cfg["simulation"]["rounds"]
    pop_cfg = cfg["population"]
    z = initial_strategies(world, np.random.default_rng([seed, 1]))
    opt_users = np.sort(np.random.default_rng([seed, 2]).choice(
        data_users, size=min(cfg["optimiser"]["optimisation_users"], len(data_users)), replace=False))

    is_rerank = method in RERANK
    side = side_info.load(cfg) if is_rerank else None
    list_rows = []
    logs, E_prev, warm_X = [], None, None
    for t in range(T):
        t0 = time.time()
        # Common random numbers per (seed, round): flags and imitation use their own streams.
        flags = sim.draw_flags(world, z, np.random.default_rng([seed, 10, t]))
        boost = sim.boost_from(E_prev)
        boost_vec = boost if boost is not None else np.zeros(world.n_providers)

        s_norm = sim.minmax_rows(sim.observed_scores(world, z), world.cand)
        if is_rerank:
            # Re-rankers see the same normalised observed scores and build the lists themselves.
            name = METHODS[method][4]
            lists = rerankers.deploy(name, world, side, s_norm, cfg["rerankers"][name],
                                     np.random.default_rng([seed, 50, t]))
            w, info = np.full(3, np.nan), {"feasible": True, "front": 0}
        else:
            w, warm_X, info = _choose_policy(method, world, opt_users, z, flags, boost, cfg, seed, t,
                                             warm_X, np.random.default_rng([seed, 20, t]))
            # The oracle ranks on true quality; every other method ranks on observed scores.
            rank_norm = (sim.minmax_rows(sim.true_quality(world, z), world.cand)
                         if METHODS[method][5] else s_norm)
            lists = sim.top_k(sim.scores(world, w, rank_norm, boost_vec, flags), world.K)

        # Deploy on all users, observe exposures and payoffs, measure true quality.
        E = sim.exposure(world, lists)
        pi = sim.payoffs(world, E, z)
        r_true = sim.true_quality(world, z)
        if is_rerank:
            list_rows.append({"method": method, "seed": seed, "round": t,
                              **listmetrics.compute(world, lists, z, flags, r_true, E)})
        honest_share = float(1 - z[world.strategic].mean())
        logs.append({
            "method": method, "seed": seed, "round": t, "honest_share": honest_share,
            "true_ndcg": sim.true_ndcg(world, lists, r_true),
            "observed_utility": sim.observed_utility(world, lists, s_norm),
            "gini": sim.gini(E), "coverage": sim.coverage(E),
            "realised_margin": sim.margin(world, E, z),
            "w1": float(w[0]), "w2": float(w[1]), "w3": float(w[2]),
            "feasible": info["feasible"], "front_size": info["front"],
            "seconds": time.time() - t0,
        })
        z = sim.imitation_update(world, z, pi, pop_cfg["revision_rate"], pop_cfg["selection_intensity"],
                                 np.random.default_rng([seed, 30, t]))
        E_prev = E
    df = pd.DataFrame(logs)
    if is_rerank:   # re-rankers have no policy to replay, so their list metrics are kept here
        df.attrs["listmetrics"] = pd.DataFrame(list_rows)
    return df
