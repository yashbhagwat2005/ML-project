"""Experiments for the stability-aware recommender (plan Section 9).

    python -m stability.experiment prepare                      # KuaiRec + MF, cached
    python -m stability.experiment dynamic  [--seeds 10 --rounds 50 --methods ...]
    python -m stability.experiment static   [--seeds 10]        # round-0 hypervolume (H3)
    python -m stability.experiment heatmap                      # theory vs simulation (H4, H5)
    python -m stability.experiment report                       # tables, tests, plots

Outputs go to results/kuairec/stability/.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

from . import loop, sim, theory

from .paths import CACHE, OUT, DATASET   # KuaiRec by default; see paths.py
PROPOSED = "nsga2_stability"


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class Prepared:
    def __init__(self, d):
        self.s_hat, self.r, self.owner = d["s_hat"], d["r"], d["owner"]
        self.provider_ids, self.eligible = d["provider_ids"], d["eligible"]
        self.proxy_clickbait = d["proxy_clickbait"]
        # (m, n) bool: the videos each user may be shown. None = every video (KuaiRec).
        self.cand = d["cand"] if "cand" in d else None


def prepare(cfg):
    t0 = time.time()
    if DATASET == "kuairand":
        from .data_kuairand import load_kuairand
        data = load_kuairand(cfg["data"], seed=cfg["data"]["seed"])
    else:
        from .data import load_kuairec
        data = load_kuairec(cfg["data"], seed=cfg["data"]["seed"])
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    extra = {"cand": data.cand} if getattr(data, "cand", None) is not None else {}
    np.savez_compressed(CACHE, s_hat=data.s_hat.astype(np.float32), r=data.r.astype(np.float32),
                        owner=data.owner, provider_ids=data.provider_ids, eligible=data.eligible,
                        proxy_clickbait=data.proxy_clickbait, user_ids=data.user_ids,
                        video_ids=data.video_ids, **extra)
    if getattr(data, "cand", None) is not None:      # slate data: only candidate pairs have a true quality
        corr = np.corrcoef(data.s_hat[data.cand], data.r[data.cand])[0, 1]
    else:
        corr = np.corrcoef(data.s_hat.ravel(), data.r.ravel())[0, 1]
    print(f"[prepare] users={data.r.shape[0]} videos={data.r.shape[1]} providers={len(data.provider_ids)} "
          f"eligible={int(data.eligible.sum())}  corr(s_hat, r)={corr:.3f}  ({time.time() - t0:.0f}s)")
    return data


def load_prepared():
    d = np.load(CACHE, allow_pickle=True)
    return Prepared({k: d[k] for k in d.files})


def world_for_seed(data, cfg, seed):
    return loop.build_world(data, cfg["population"], cfg["data"]["list_length"],
                            np.random.default_rng([seed, 0]))


# ---------------------------------------------------------------------------
# Dynamic runs
# ---------------------------------------------------------------------------

def _job(args):
    method, seed, cfg, out = args
    data = load_prepared()
    world = world_for_seed(data, cfg, seed)
    users = np.arange(data.r.shape[0])
    t0 = time.time()
    try:
        df = loop.run(method, seed, world, users, cfg)
    except Exception as exc:          # log and keep the other runs going
        import traceback
        with open(os.path.join(out, "errors.log"), "a", encoding="utf-8") as f:
            f.write("=== " + f"{method} seed {seed}" + chr(10) + traceback.format_exc() + chr(10))
        return method, seed, -1.0
    if "listmetrics" in df.attrs:      # re-rankers: their list metrics cannot be replayed from a policy
        os.makedirs(os.path.join(out, "runs_lists"), exist_ok=True)
        df.attrs["listmetrics"].to_csv(os.path.join(out, "runs_lists", f"{method}_seed{seed}.csv"), index=False)
    df.to_csv(os.path.join(out, "runs", f"{method}_seed{seed}.csv"), index=False)
    return method, seed, time.time() - t0


def dynamic(cfg, methods, seeds, workers):
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    jobs = [(m, s, cfg, OUT) for s in range(seeds) for m in methods
            if not os.path.exists(os.path.join(OUT, "runs", f"{m}_seed{s}.csv"))]
    print(f"[dynamic] {len(jobs)} runs to do ({len(methods)} methods x {seeds} seeds), {workers} workers")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for method, seed, secs in ex.map(_job, jobs):
            status = "FAILED (see errors.log)" if secs < 0 else f"done in {secs:.0f}s"
            print(f"  {method} seed {seed}: {status}", flush=True)


# ---------------------------------------------------------------------------
# Static (round 0) hypervolume, H3
# ---------------------------------------------------------------------------

def static(cfg, seeds):
    from pymoo.indicators.hv import HV
    from .optim import RankingProblem, RoundContext, run_moo
    data = load_prepared()
    rows = []
    for seed in range(seeds):
        world = world_for_seed(data, cfg, seed)
        z = loop.initial_strategies(world, np.random.default_rng([seed, 1]))
        users = np.sort(np.random.default_rng([seed, 2]).choice(
            data.r.shape[0], size=cfg["optimiser"]["optimisation_users"], replace=False))
        flags = sim.draw_flags(world, z, np.random.default_rng([seed, 10, 0]))
        for name, stab in (("nsga2_plain", None), ("nsga2_stability", "constraint")):
            ctx = RoundContext(world, users, z, flags, None, cfg["stability"]["invasion_fraction"],
                               cfg["stability"]["detector_draws"], np.random.default_rng([seed, 20, 0]))
            prob = RankingProblem(ctx, stability=stab, tau=cfg["stability"]["safety_margin"])
            t0 = time.time()
            X, F, G, _, feasible = run_moo(prob, "nsga2", cfg["optimiser"]["pop_size"],
                                           cfg["optimiser"]["gen_round0"], None, seed)
            hv = HV(ref_point=np.array([0.0, 1.0, 0.0]))(F[:, :3]) if feasible else 0.0
            rows.append({"seed": seed, "method": name, "hypervolume": hv, "front_size": len(X),
                         "feasible": feasible, "seconds": time.time() - t0})
            print(f"  static seed {seed} {name}: HV={hv:.4f} front={len(X)}", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "static_hypervolume.csv"), index=False)
    return df


# ---------------------------------------------------------------------------
# Theory vs simulation heatmap (plan 9.4), optimiser off, fixed penalty policy
# ---------------------------------------------------------------------------

def heatmap(cfg, rounds=30, seed=0, penalty_weight=1.0):
    data = load_prepared()
    gaps = np.linspace(0.0, 0.8, 9)          # detector quality a - f
    costs = np.linspace(0.05, 0.5, 10)       # relative effort cost c_hat
    f = 0.1
    rows = []
    for gap in gaps:
        for c in costs:
            pop = dict(cfg["population"], catch_rate=min(1.0, f + gap), false_flag=f, effort_cost=c)
            world = loop.build_world(data, pop, cfg["data"]["list_length"], np.random.default_rng([seed, 0]))
            z = loop.initial_strategies(world, np.random.default_rng([seed, 1]))
            w = np.array([1.0, 0.0, penalty_weight])
            E_prev, measured = None, None
            for t in range(rounds):
                flags = sim.draw_flags(world, z, np.random.default_rng([seed, 10, t]))
                boost = sim.boost_from(E_prev)
                s_norm = sim.minmax_rows(sim.observed_scores(world, z))
                lists = sim.top_k(sim.scores(world, w, s_norm, boost if boost is not None else
                                             np.zeros(world.n_providers), flags), world.K)
                E = sim.exposure(world, lists)
                if t == 0:
                    measured = _measure_kappa_p(world, E, z, flags)
                pi = sim.payoffs(world, E, z)
                z = sim.imitation_update(world, z, pi, cfg["population"]["revision_rate"],
                                         cfg["population"]["selection_intensity"],
                                         np.random.default_rng([seed, 30, t]))
                E_prev = E
            kappa, P, E0 = measured
            c_hat = c / max(E0, 1e-9)
            rows.append({"a_minus_f": gap, "c": c, "c_hat": c_hat, "final_honest_share":
                         float(1 - z[world.strategic].mean()), "kappa": kappa, "P": P, "E0": E0,
                         "predicted_margin": theory.scaled_margin(P, f + gap, f, kappa, c_hat)})
        print(f"  heatmap a-f={gap:.2f} done", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "heatmap.csv"), index=False)
    return df


def _measure_kappa_p(world, E, z, flags):
    """kappa, P and E0 of the closed form, measured from one round of real exposures."""
    s = world.strategic
    hu = s & (z == 0) & (flags == 0)
    cu = s & (z == 1) & (flags == 0)
    hf = s & (z == 0) & (flags == 1)
    cf = s & (z == 1) & (flags == 1)
    E0 = E[hu].mean() if hu.any() else np.nan
    kappa = E[cu].mean() / E0 - 1 if cu.any() and E0 > 0 else 0.0
    unflagged = E[hu | cu].mean() if (hu | cu).any() else np.nan
    flagged = E[hf | cf].mean() if (hf | cf).any() else np.nan
    P = 1 - flagged / unflagged if unflagged and unflagged > 0 and np.isfinite(flagged) else 0.0
    return float(kappa), float(np.clip(P, 0, 1)), float(E0)


# ---------------------------------------------------------------------------
# Report: summaries, significance, plots
# ---------------------------------------------------------------------------

def summarise(logs):
    rows = []
    for (method, seed), g in logs.groupby(["method", "seed"]):
        g = g.sort_values("round")
        below = g.index[g["honest_share"] < 0.5]
        rows.append({"method": method, "seed": seed,
                     "auc_true_ndcg": g["true_ndcg"].mean(),
                     "collapse_round": float(g.loc[below[0], "round"]) if len(below) else np.inf,
                     "final_honest_share": g["honest_share"].iloc[-1],
                     "final_true_ndcg": g["true_ndcg"].iloc[-1],
                     "mean_gini": g["gini"].mean(), "mean_coverage": g["coverage"].mean(),
                     "observed_minus_true": (g["observed_utility"] - g["true_ndcg"]).mean(),
                     "round0_true_ndcg": g["true_ndcg"].iloc[0],
                     "mean_seconds_per_round": g["seconds"].mean()})
    return pd.DataFrame(rows)


def significance(per_seed, metric, proposed=PROPOSED):
    from scipy.stats import wilcoxon
    base = per_seed[per_seed.method == proposed].set_index("seed")[metric]
    rows = []
    for method in sorted(set(per_seed.method) - {proposed}):
        other = per_seed[per_seed.method == method].set_index("seed")[metric]
        seeds = base.index.intersection(other.index)
        diff = base.loc[seeds] - other.loc[seeds]
        if len(seeds) < 2 or np.allclose(diff, 0) or not np.isfinite(diff).all():
            p = np.nan
        else:
            p = float(wilcoxon(base.loc[seeds], other.loc[seeds]).pvalue)
        rows.append({"baseline": method, "metric": metric, "n_seeds": len(seeds),
                     "mean_diff": float(diff.mean()) if len(seeds) else np.nan, "p": p})
    df = pd.DataFrame(rows)
    # Holm correction across baselines
    order = df["p"].fillna(1.0).argsort().to_numpy()
    m = len(df)
    adj = np.full(m, np.nan)
    running = 0.0
    for rank, idx in enumerate(order):
        p = df["p"].iloc[idx]
        if np.isnan(p):
            continue
        running = max(running, min(1.0, (m - rank) * p))
        adj[idx] = running
    df["p_holm"] = adj
    return df


def report(cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = os.path.join(OUT, "runs")
    logs = pd.concat([pd.read_csv(os.path.join(runs, f)) for f in sorted(os.listdir(runs))], ignore_index=True)
    logs.to_csv(os.path.join(OUT, "all_rounds.csv"), index=False)
    per_seed = summarise(logs)
    per_seed.to_csv(os.path.join(OUT, "per_seed_summary.csv"), index=False)
    table = per_seed.groupby("method").agg(["mean", "std"])
    table.columns = [f"{a}_{b}" for a, b in table.columns]
    table.drop(columns=[c for c in table.columns if c.startswith("seed") or c.startswith("collapse_round")],
               inplace=True)
    # Collapse round can be inf (never collapsed), so a mean is misleading: report how many seeds
    # collapsed and the median collapse round instead.
    collapse = per_seed.groupby("method")["collapse_round"].agg(
        collapsed_seeds=lambda v: int(np.isfinite(v).sum()), median_collapse_round="median")
    table = table.join(collapse)
    table.to_csv(os.path.join(OUT, "summary_table.csv"))
    sig = pd.concat([significance(per_seed, m) for m in
                     ("auc_true_ndcg", "final_honest_share", "final_true_ndcg")], ignore_index=True)
    sig.to_csv(os.path.join(OUT, "significance.csv"), index=False)

    figs = os.path.join(OUT, "figures")
    os.makedirs(figs, exist_ok=True)
    for col, label, name in (("true_ndcg", "True NDCG@10", "true_ndcg_over_rounds.png"),
                             ("honest_share", "Honest share x(t)", "honest_share_over_rounds.png"),
                             ("gini", "Exposure Gini", "gini_over_rounds.png"),
                             ("observed_utility", "Observed utility F1", "observed_utility_over_rounds.png")):
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for method, g in logs.groupby("method"):
            stats = g.groupby("round")[col].agg(["mean", "std"])
            lw = 2.8 if method == PROPOSED else 1.4
            ax.plot(stats.index, stats["mean"], label=method, linewidth=lw)
            ax.fill_between(stats.index, stats["mean"] - stats["std"], stats["mean"] + stats["std"], alpha=0.12)
        ax.set_xlabel("Round t")
        ax.set_ylabel(label)
        ax.set_title(f"{label} over rounds (KuaiRec, mean +/- sd over seeds)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(figs, name), dpi=150)
        plt.close(fig)

    hm_path = os.path.join(OUT, "heatmap.csv")
    if os.path.exists(hm_path):
        hm = pd.read_csv(hm_path)
        grid = hm.pivot(index="a_minus_f", columns="c", values="final_honest_share")
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(grid.values, origin="lower", aspect="auto", cmap="RdYlGn", vmin=0, vmax=1,
                       extent=[grid.columns.min(), grid.columns.max(), grid.index.min(), grid.index.max()])
        pred = hm.pivot(index="a_minus_f", columns="c", values="predicted_margin")
        ax.contour(pred.columns, pred.index, pred.values, levels=[0], colors="black", linewidths=2)
        ax.set_xlabel("Honest effort cost c")
        ax.set_ylabel("Detector quality a - f")
        ax.set_title("Final honest share (colour) vs predicted boundary Delta = 0 (black)")
        fig.colorbar(im, label="final honest share")
        fig.tight_layout()
        fig.savefig(os.path.join(figs, "theory_vs_simulation_heatmap.png"), dpi=150)
        plt.close(fig)
    print(table.round(4).to_string())
    print(sig.round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "dynamic", "static", "heatmap", "report"])
    ap.add_argument("--config", default="configs/stability.yaml")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=None, help="output folder (default results/kuairec/stability)")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = args.out
    cfg = load_cfg(args.config)
    if args.rounds:
        cfg["simulation"]["rounds"] = args.rounds
    seeds = args.seeds or cfg["simulation"]["seeds"]
    if args.command == "prepare":
        prepare(cfg)
    elif args.command == "dynamic":
        dynamic(cfg, args.methods or cfg["methods"], seeds, args.workers or cfg["simulation"]["workers"])
    elif args.command == "static":
        static(cfg, seeds)
    elif args.command == "heatmap":
        heatmap(cfg)
    elif args.command == "report":
        report(cfg)


if __name__ == "__main__":
    main()
