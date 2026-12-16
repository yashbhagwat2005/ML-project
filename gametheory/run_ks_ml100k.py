"""Regenerate the OMNI-BAR Kalai-Smorodinsky (KS) picks on ml-100k, with the existing pipeline.

The saved results do not contain the KS lists, so the NSGA-II search and the KS selector
are rerun through main.run_msrs_pipeline. Outputs go to results/ml-100k/gametheory/ks so the
existing predictions are not overwritten.

    python -m gametheory.run_ks_ml100k --out results/ml-100k/gametheory/ks [--users 5]
"""
import argparse
import json
import os
import time

from gametheory.setup_ml100k import DATASET, df_to_id_space, load_state
from dataset_linker import DatasetLinker
from main import initialize_shared_models, run_msrs_pipeline
from ncf_inference import get_pure_signal  # noqa: F401  (used indirectly by the pipeline)


def saved_eval_users(data, eval_users):
    """The 500 users OMNI-BAR was run on, restricted to the split's evaluation users."""
    path = os.path.join("results", DATASET, "predictions", "omnibar_recommendations.json")
    with open(path, "r", encoding="utf-8") as f:
        saved = {int(k) for k in json.load(f)}
    return sorted(u for u in eval_users if u in saved)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("results", DATASET, "gametheory", "ks"))
    ap.add_argument("--users", type=int, default=None, help="limit to the first N users (timing)")
    args = ap.parse_args()

    t0 = time.time()
    data, split, R_hat = load_state()
    eval_users = saved_eval_users(data, split["eval_users_idx"])
    if args.users:
        eval_users = eval_users[: args.users]
    print(f"[KS] evaluation users: {len(eval_users)}  (setup {time.time() - t0:.0f}s)")

    linker = DatasetLinker()
    dopm, serendipity, fairness = initialize_shared_models(data, linker)

    t1 = time.time()
    omnibar_idx, ks_idx, pareto_fronts, psnr_stats, ks_stats = run_msrs_pipeline(
        data, R_hat, eval_users, dopm, serendipity, fairness)
    print(f"[KS] pipeline finished in {time.time() - t1:.0f}s")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "ks_recommendations_idx.json"), "w", encoding="utf-8") as f:
        json.dump({str(k): [int(i) for i in v] for k, v in ks_idx.items()}, f)
    with open(os.path.join(args.out, "ks_recommendations.json"), "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in df_to_id_space(data, ks_idx).items()}, f)
    with open(os.path.join(args.out, "omnibar_recommendations_regen.json"), "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in df_to_id_space(data, omnibar_idx).items()}, f)
    with open(os.path.join(args.out, "ks_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"ks": ks_stats, "psnr": psnr_stats}, f, indent=2, default=str)
    print(f"[KS] wrote {args.out}  (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
