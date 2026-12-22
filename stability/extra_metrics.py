"""Extra evaluation metrics from the finished runs, without re-running any optimisation.

    python -m stability.extra_metrics [--workers 10]

Two sources:
1. The per-round logs (results/kuairec/stability/runs/*.csv).
2. A replay of each run's deployment step. The logs record the deployed policy w_t for every
   round; the strategies, detector flags and imitation updates are deterministic given the seed
   and those policies, so the recommendation lists can be rebuilt exactly. The replay checks
   itself: it must reproduce the logged honest share and true NDCG of every round.

Outputs (results/kuairec/stability/): extra_rounds.csv, extra_per_seed.csv, extra_summary.csv,
extra_significance.csv.
"""
import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

from . import listmetrics, loop, sim
from .experiment import OUT, load_prepared, significance, world_for_seed

LATE = 10            # "late phase" = the last 10 rounds


def replay(path, cfg, ndcg_tol=1e-6):
    """Rebuild the lists of one finished run from its logged policies; return per-round metrics.

    The honest share must match exactly. The true NDCG must match to `ndcg_tol`; with a looser
    tolerance (a re-trained predictor is not bit-identical, so two near-tied videos of one provider
    can swap) the per-round deviation is returned in the column `replay_ndcg_dev`."""
    log = pd.read_csv(path).sort_values("round").reset_index(drop=True)
    method, seed = log["method"].iloc[0], int(log["seed"].iloc[0])
    if method in loop.RERANK:       # no policy to replay: the run stored its list metrics
        return pd.read_csv(os.path.join(OUT, "runs_lists", f"{method}_seed{seed}.csv"))
    data = load_prepared()
    world = world_for_seed(data, cfg, seed)
    pop = cfg["population"]
    theta = world.theta
    is_oracle = loop.METHODS[method][5]

    z = loop.initial_strategies(world, np.random.default_rng([seed, 1]))
    E_prev, rows = None, []
    for t, rec in log.iterrows():
        flags = sim.draw_flags(world, z, np.random.default_rng([seed, 10, t]))
        boost = sim.boost_from(E_prev)
        boost_vec = boost if boost is not None else np.zeros(world.n_providers)
        w = np.array([rec.w1, rec.w2, rec.w3])
        s_norm = sim.minmax_rows(sim.observed_scores(world, z), world.cand)
        r_true = sim.true_quality(world, z)
        rank_norm = sim.minmax_rows(r_true, world.cand) if is_oracle else s_norm
        lists = sim.top_k(sim.scores(world, w, rank_norm, boost_vec, flags), world.K)
        E = sim.exposure(world, lists)
        pi = sim.payoffs(world, E, z)

        honest_share = float(1 - z[world.strategic].mean())
        ndcg = sim.true_ndcg(world, lists, r_true)
        if abs(honest_share - rec.honest_share) > 1e-9 or abs(ndcg - rec.true_ndcg) > ndcg_tol:
            raise RuntimeError(f"replay mismatch: {method} seed {seed} round {t}: "
                               f"x {honest_share} vs {rec.honest_share}, ndcg {ndcg} vs {rec.true_ndcg}")

        row = {"method": method, "seed": seed, "round": t,
               **listmetrics.compute(world, lists, z, flags, r_true, E)}
        if ndcg_tol > 1e-6:
            row["replay_ndcg_dev"] = abs(ndcg - rec.true_ndcg)
        rows.append(row)
        z = sim.imitation_update(world, z, pi, pop["revision_rate"], pop["selection_intensity"],
                                 np.random.default_rng([seed, 30, t]))
        E_prev = E
    return pd.DataFrame(rows)


def _replay_job(args):
    path, cfg, *tol = args
    return replay(path, cfg, *tol)


def from_logs(logs):
    """Per-(method, seed) metrics that need only the logged rounds."""
    rows = []
    for (method, seed), g in logs.groupby(["method", "seed"]):
        g = g.sort_values("round")
        T = len(g)
        below = g["round"][g["honest_share"] < 0.25]
        late = g.tail(LATE)
        rows.append({
            "method": method, "seed": seed,
            "honest_share_auc": g["honest_share"].mean(),
            "min_honest_share": g["honest_share"].min(),
            "collapsed_below_025": float(len(below) > 0),
            "collapse_round_025": float(below.iloc[0]) if len(below) else np.nan,
            "late_true_ndcg": late["true_ndcg"].mean(),
            "quality_retention": late["true_ndcg"].mean() / g["true_ndcg"].iloc[0],
            "true_ndcg_volatility": g["true_ndcg"].std(),
            "deception_gap_late": (late["observed_utility"] - late["true_ndcg"]).mean(),
            "positive_margin_rate": float((g["realised_margin"] > 0).mean()),
            "mean_realised_margin": g["realised_margin"].mean(),
            "mean_w1": g["w1"].mean(), "mean_w2": g["w2"].mean(), "mean_w3": g["w3"].mean(),
            "feasible_rate": float(g["feasible"].astype(bool).mean()),
            "total_minutes": g["seconds"].sum() / 60.0,
            "rounds": T,
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stability.yaml")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = sorted(glob.glob(os.path.join(OUT, "runs", "*.csv")))
    print(f"[extra] replaying {len(paths)} runs with {args.workers} workers")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rounds = pd.concat(list(ex.map(_replay_job, [(p, cfg) for p in paths])), ignore_index=True)
    rounds.to_csv(os.path.join(OUT, "extra_rounds.csv"), index=False)
    print("[extra] replay reproduced every logged round")

    logs = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    per_seed = from_logs(logs)
    list_cols = [c for c in rounds.columns if c not in ("method", "seed", "round")]
    per_seed = per_seed.merge(rounds.groupby(["method", "seed"])[list_cols].mean().reset_index(),
                              on=["method", "seed"])
    late = rounds[rounds["round"] >= rounds["round"].max() - LATE + 1]
    late = late.groupby(["method", "seed"])[["cheater_exposure_share", "satisfied_rate_at_k"]].mean()
    late.columns = [f"late_{c}" for c in late.columns]
    per_seed = per_seed.merge(late.reset_index(), on=["method", "seed"])
    per_seed.to_csv(os.path.join(OUT, "extra_per_seed.csv"), index=False)

    num = per_seed.drop(columns=["seed", "rounds"])
    summary = num.groupby("method").agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary["collapsed_below_025_seeds"] = per_seed.groupby("method")["collapsed_below_025"].sum().astype(int)
    summary.to_csv(os.path.join(OUT, "extra_summary.csv"))

    tests = ["honest_share_auc", "late_true_ndcg", "quality_retention", "cheater_exposure_share",
             "users_exposed_to_cheaters", "satisfied_rate_at_k", "p10_user_true_ndcg",
             "false_flag_exposure_ratio", "deception_gap_late"]
    sig = pd.concat([significance(per_seed, m) for m in tests], ignore_index=True)
    sig.to_csv(os.path.join(OUT, "extra_significance.csv"), index=False)

    show = ["honest_share_auc_mean", "late_true_ndcg_mean", "quality_retention_mean",
            "cheater_exposure_share_mean", "users_exposed_to_cheaters_mean", "satisfied_rate_at_k_mean",
            "p10_user_true_ndcg_mean", "false_flag_exposure_ratio_mean", "mean_w3_mean",
            "positive_margin_rate_mean", "collapsed_below_025_seeds"]
    print(summary[show].round(3).to_string())


if __name__ == "__main__":
    main()
