"""Comparison with the multi-stakeholder re-rankers (reviewer comment 8).

    python -m stability.compare_ms [--workers 10]

Reads the finished runs of SA-NSGA-II, two reference methods and the three re-rankers (CPFair,
P-MMF, PMOEA), computes list-level and multi-stakeholder metrics for all of them, and writes new
files only (results/kuairec/stability/ms_*.csv). The existing result files, and the Holm-corrected
p-values in them, are not touched: this comparison has its own family of baselines.

The runs of the existing methods are replayed from their logged policies (the replay checks
itself against the logged honest share and true NDCG); the re-rankers stored their metrics
while they ran.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

from .experiment import OUT, PROPOSED, significance, summarise
from .extra_metrics import _replay_job, from_logs

NDCG_TOL = 1e-3     # see extra_metrics.replay: the predictor was re-trained on another machine

MS_METHODS = ["nsga2_stability", "nsga2_plain", "relevance_only", "cpfair", "cpfair_strong", "pmmf", "pmoea_ms"]
TESTS = ["auc_true_ndcg", "final_honest_share", "cheater_exposure_share", "p10_user_true_ndcg",
         "provider_exposure_entropy", "top10pct_provider_share", "user_ndcg_gini", "quality_exposure_corr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stability.yaml")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    runs = os.path.join(OUT, "runs")
    paths = [os.path.join(runs, f"{m}_seed{s}.csv") for m in MS_METHODS for s in range(cfg["simulation"]["seeds"])]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"{len(missing)} runs missing, e.g. {missing[0]}")

    print(f"[ms] {len(paths)} runs, {args.workers} workers")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rounds = pd.concat(list(ex.map(_replay_job, [(p, cfg, NDCG_TOL) for p in paths])), ignore_index=True)
    rounds.to_csv(os.path.join(OUT, "ms_rounds.csv"), index=False)
    dev = rounds["replay_ndcg_dev"].dropna()
    print(f"[ms] replay vs logged true NDCG over {len(dev)} replayed rounds: max deviation {dev.max():.2e}, "
          f"rounds above 1e-6: {int((dev > 1e-6).sum())}; honest share matched exactly in every round")
    with open(os.path.join(OUT, "ms_replay_check.json"), "w", encoding="utf-8") as fh:
        json.dump({"replayed_rounds": int(len(dev)), "max_ndcg_deviation": float(dev.max()),
                   "rounds_above_1e-6": int((dev > 1e-6).sum()), "honest_share_exact": True}, fh, indent=2)
    rounds = rounds.drop(columns="replay_ndcg_dev")

    logs = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    per_seed = summarise(logs).merge(from_logs(logs), on=["method", "seed"])
    list_cols = [c for c in rounds.columns if c not in ("method", "seed", "round")]
    per_seed = per_seed.merge(rounds.groupby(["method", "seed"])[list_cols].mean().reset_index(),
                              on=["method", "seed"])
    per_seed = per_seed.replace([np.inf, -np.inf], np.nan)
    per_seed.to_csv(os.path.join(OUT, "ms_per_seed.csv"), index=False)

    num = per_seed.drop(columns=["seed", "rounds"])
    summary = num.groupby("method").agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.to_csv(os.path.join(OUT, "ms_summary.csv"))

    sig = pd.concat([significance(per_seed, m, PROPOSED) for m in TESTS], ignore_index=True)
    sig.to_csv(os.path.join(OUT, "ms_significance.csv"), index=False)

    show = ["auc_true_ndcg_mean", "final_honest_share_mean", "cheater_exposure_share_mean",
            "mean_coverage_mean", "provider_exposure_entropy_mean", "top10pct_provider_share_mean",
            "user_ndcg_gini_mean", "quality_exposure_corr_mean", "mean_seconds_per_round_mean"]
    print(summary.loc[MS_METHODS, show].round(3).to_string())


if __name__ == "__main__":
    main()
