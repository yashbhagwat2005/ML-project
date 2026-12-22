"""Full method comparison for one dataset: every method in the config, all metrics, significance.

    $env:STABILITY_DATASET = "kuairand"
    python -m stability.compare_all --config configs/stability_kuairand.yaml --workers 2

Reads results/<dataset>/stability/runs/ (and runs_lists/ for the re-rankers), replays the policy
methods to get the list-level and multi-stakeholder metrics, and writes new files only:

    all_methods_rounds.csv, all_methods_per_seed.csv, all_methods_summary.csv,
    all_methods_significance.csv, all_methods_replay_check.json

The replay must reproduce the logged honest share and true NDCG (it stops otherwise). Unlike
compare_ms (KuaiRec), the runs here were made in the same environment, so the tolerance is the
strict default of 1e-6.

Significance: SA-NSGA-II against every other method, paired Wilcoxon over seeds, Holm correction
across all of them (the oracle is reported but it is an upper bound, not a competitor).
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

TESTS = ["auc_true_ndcg", "late_true_ndcg", "final_honest_share", "honest_share_auc",
         "cheater_exposure_share", "p10_user_true_ndcg", "deception_gap_late",
         "provider_exposure_entropy", "top10pct_provider_share", "user_ndcg_gini", "quality_exposure_corr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stability.yaml")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--allow-partial", action="store_true", help="use the runs that exist (for testing)")
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    runs = os.path.join(OUT, "runs")
    wanted = [(m, s) for m in cfg["methods"] for s in range(cfg["simulation"]["seeds"])]
    paths = [os.path.join(runs, f"{m}_seed{s}.csv") for m, s in wanted]
    have = [p for p in paths if os.path.exists(p)]
    if len(have) < len(paths) and not args.allow_partial:
        raise SystemExit(f"{len(paths) - len(have)} of {len(paths)} runs missing (use --allow-partial to test)")
    print(f"[all] {len(have)} runs, {args.workers} workers")

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rounds = pd.concat(list(ex.map(_replay_job, [(p, cfg) for p in have])), ignore_index=True)
    rounds.to_csv(os.path.join(OUT, "all_methods_rounds.csv"), index=False)
    with open(os.path.join(OUT, "all_methods_replay_check.json"), "w", encoding="utf-8") as fh:
        json.dump({"runs": len(have), "replay_tolerance_ndcg": 1e-6, "honest_share_exact": True}, fh, indent=2)

    logs = pd.concat([pd.read_csv(p) for p in have], ignore_index=True)
    per_seed = summarise(logs).merge(from_logs(logs), on=["method", "seed"])
    list_cols = [c for c in rounds.columns if c not in ("method", "seed", "round")]
    per_seed = per_seed.merge(rounds.groupby(["method", "seed"])[list_cols].mean().reset_index(),
                              on=["method", "seed"]).replace([np.inf, -np.inf], np.nan)
    per_seed.to_csv(os.path.join(OUT, "all_methods_per_seed.csv"), index=False)

    num = per_seed.drop(columns=["seed", "rounds"])
    summary = num.groupby("method").agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.to_csv(os.path.join(OUT, "all_methods_summary.csv"))

    sig = pd.concat([significance(per_seed, m, PROPOSED) for m in TESTS], ignore_index=True)
    sig.to_csv(os.path.join(OUT, "all_methods_significance.csv"), index=False)

    show = ["auc_true_ndcg_mean", "final_honest_share_mean", "cheater_exposure_share_mean",
            "p10_user_true_ndcg_mean", "mean_coverage_mean", "provider_exposure_entropy_mean"]
    print(summary[show].round(3).to_string())


if __name__ == "__main__":
    main()
