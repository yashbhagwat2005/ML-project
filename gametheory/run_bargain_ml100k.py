"""BARGAIN-Rec on ml-100k: game-theoretic list bargaining over DOPM, serendipity and accuracy.

Runs Nash and Kalai-Smorodinsky bargaining per user, in parallel, and evaluates the lists
with the same evaluator as every other method at every cutoff (5..30). The KS selector,
the OMNI-BAR heuristic, Pure NCF and the saved baselines are read from disk.

    python -m gametheory.run_bargain_ml100k --config configs/gametheory.yaml --users 40
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

from gametheory.problem import ListProblem
from gametheory.setup_ml100k import DATASET, candidate_pool, load_state
from gametheory.solvers import SolverConfig, solve_bargaining
from gametheory.run_ks_ml100k import saved_eval_users

PRED_DIR = os.path.join("results", DATASET, "predictions")
PREV_DIR = os.path.join("results", "ml-100k_ks50u", "predictions")
BASELINE_FILES = {
    "BPR": "bpr_recommendations.json",
    "LightGCN": "lightgcn_recommendations.json",
    "LightGCL": "lightgcl_recommendations.json",
    "NeuMF": "neumf_recommendations.json",
    "CPFair": "cpfair_recommendations.json",
    "FairRec": "fairrec_recommendations.json",
    "FairRec+": "fairrec+_recommendations.json",
    "FairSort": "fairsort_recommendations.json",
}


def solve_task(task):
    """Worker: both bargaining solutions for one user. Plain numpy in and out."""
    u, values, order_score, K, solver_cfg, weights = task
    cfg = SolverConfig(**solver_cfg)
    problem = ListProblem(values=values[None], K=K, order_score=order_score[None])
    out = {"user": u, "lists": {}, "rows": []}
    for name, mode in (("BARGAIN-Rec (Nash)", "nash"), ("BARGAIN-Rec (KS)", "ks")):
        res = solve_bargaining(problem, mode, weights=weights, disagreement="adversarial", cfg=cfg)
        out["lists"][name] = [int(r) for r in res["rows"]]
        out["rows"].append({"user": u, "method": name,
                            "consumer_dopm": float(res["utilities"][0]),
                            "producer_serendipity": float(res["utilities"][1]),
                            "system_accuracy": float(res["utilities"][2]),
                            "min_gain": float(res["gains"].min()),
                            "spread": float(res["gains"].max() - res["gains"].min()),
                            "iterations": res["solver"]["iterations"],
                            "converged": bool(res["solver"].get("converged", False))})
    return out


def load_idx_lists(path, users, data, K):
    """Index-space JSON (user idx -> item idx) converted to {user id: [item id]}."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {data.idx2user[int(u)]: [int(data.idx2item[int(i)]) for i in raw[str(u)][:K]]
            for u in users if str(u) in raw}


def load_id_lists(path, user_ids, K):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(u): [int(i) for i in raw[str(u)][:K]] for u in user_ids if str(u) in raw}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gametheory.yaml")
    ap.add_argument("--users", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=os.path.join("results", DATASET, "gametheory", "bargain_k30"))
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    K, N = cfg["list_size"], cfg["candidate_pool"]
    solver_cfg, weights = cfg["solver"], cfg["weights"]["equal"]

    t0 = time.time()
    data, split, R_hat = load_state()
    users = saved_eval_users(data, split["eval_users_idx"])[: args.users]
    print(f"[BARGAIN] users: {len(users)}, K={K}, pool={N}  (setup {time.time() - t0:.0f}s)", flush=True)

    # Per-item player values need the fitted DOPM and serendipity models.
    from dataset_linker import DatasetLinker
    from main import initialize_shared_models
    dopm, serendipity, _ = initialize_shared_models(data, DatasetLinker())

    tasks, pools = [], {}
    for u in users:
        pool, _ = candidate_pool(data, R_hat, u, N)
        hist = list(data.user_history.get(u, set()))
        pref = serendipity.compute_user_preference_vector(hist)
        values = np.array([[dopm.calculate_dopm(u, int(i), float(R_hat[u, i])),
                            serendipity.calculate_serendipity(hist, pref, int(i)),
                            float(R_hat[u, i])] for i in pool])
        pools[u] = pool
        tasks.append((u, values, R_hat[u, pool].astype(np.float64), K, solver_cfg, weights))
    print(f"[BARGAIN] values built ({time.time() - t0:.0f}s); solving with {args.workers} workers", flush=True)

    lists = {"BARGAIN-Rec (Nash)": {}, "BARGAIN-Rec (KS)": {}}
    game_rows = []
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for n, out in enumerate(ex.map(solve_task, tasks), 1):
            u = out["user"]
            for name, rows in out["lists"].items():
                lists[name][data.idx2user[u]] = [int(data.idx2item[int(pools[u][r])]) for r in rows]
            game_rows.extend(out["rows"])
            print(f"  [{n}/{len(tasks)}] user {u} done ({time.time() - t1:.0f}s)", flush=True)

    user_ids = [data.idx2user[u] for u in users]
    all_lists = {"BARGAIN-Rec (Nash)": lists["BARGAIN-Rec (Nash)"],
                 "BARGAIN-Rec (KS)": lists["BARGAIN-Rec (KS)"],
                 "KS selector (OMNI-BAR)": load_idx_lists(os.path.join(PREV_DIR, "omnibar_ks_recommendations.json"), users, data, K),
                 "OMNI-BAR (heuristic)": load_idx_lists(os.path.join(PREV_DIR, "omnibar_recommendations.json"), users, data, K),
                 "Pure NCF": load_idx_lists(os.path.join(PREV_DIR, "pure ncf_recommendations.json"), users, data, K)}
    for name, fname in BASELINE_FILES.items():
        all_lists[name] = load_id_lists(os.path.join(PRED_DIR, fname), user_ids, K)

    from compare_models import build_evaluator
    _, topn = build_evaluator(split["train_df_id"],
                              data.items_df.reset_index()[["item_id", "genres"]],
                              split["ground_truth_id"], split["train_history_id"])
    rows = []
    keep = set(user_ids)
    for name, recs in all_lists.items():
        recs = {u: r for u, r in recs.items() if u in keep}
        per_k = topn.evaluate_all(recs)
        for k, metrics in per_k.items():
            for key, value in metrics.items():
                rows.append({"method": name, "k": int(k), "metric": key.split("@")[0],
                             "key": key, "value": value})
        print(f"  evaluated {name}: users={len(recs)}  NDCG@{K}={per_k[K].get(f'NDCG@{K}', float('nan')):.4f}",
              flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "lists.json"), "w", encoding="utf-8") as f:
        json.dump({name: {str(u): r for u, r in recs.items()} for name, recs in all_lists.items()}, f)
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "metrics_all_k.csv"), index=False)
    pd.DataFrame(game_rows).to_csv(os.path.join(args.out, "game_per_user.csv"), index=False)
    print(f"[BARGAIN] wrote {args.out} (total {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
