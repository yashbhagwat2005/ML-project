"""Theory against simulation, repeated with more seeds and rounds (plan Section 9.4).

    python -m stability.theory_check run    [--seeds 5 --rounds 100 --workers 10]
    python -m stability.theory_check report

The optimiser is switched off and the fixed penalty policy w = (1, 0, 1) is deployed. Detector
quality a - f and effort cost c are varied on a 9 x 10 grid, for two parameter settings:
  default     configs/stability.yaml            (delta = 0.5 sd(s_hat), a = 0.8, f = 0.1)
  calibrated  configs/stability_calibrated.yaml (delta, q, a, f estimated from KuaiRec)
In each setting f is held at its own value and a = f + (a - f).

Three tests of the closed form (Proposition 2, with kappa, P and E0 measured in round 0):
  sign test       predicted margin > 0  vs  realised payoff gap Delta > 0 in round 0
  direction test  predicted margin > 0  vs  honest share rising over the first 10 rounds
  outcome test    predicted margin > 0  vs  final honest share above 0.5

Outputs: results/kuairec/stability/theory_check.csv (one row per cell and seed),
theory_check_summary.json and figures/theory_check.png. The original heatmap.csv is untouched.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

from . import loop, sim, theory

RES = os.path.join("results", "kuairec", "stability")
SETTINGS = {"default": os.path.join("configs", "stability.yaml"),
            "calibrated": os.path.join("configs", "stability_calibrated.yaml")}
GAPS = np.round(np.linspace(0.0, 0.8, 9), 3)
COSTS = np.round(np.linspace(0.05, 0.5, 10), 3)
POLICY = np.array([1.0, 0.0, 1.0])

_DATA = None


def _data():
    global _DATA
    if _DATA is None:
        from .experiment import load_prepared
        _DATA = load_prepared()
    return _DATA


def _measure(world, E, z, flags):
    """kappa, P and E0 of the closed form from one round of real exposures (strategic providers)."""
    s = world.strategic
    hu, cu = s & (z == 0) & (flags == 0), s & (z == 1) & (flags == 0)
    hf, cf = s & (z == 0) & (flags == 1), s & (z == 1) & (flags == 1)
    E0 = float(E[hu].mean()) if hu.any() else np.nan
    kappa = float(E[cu].mean() / E0 - 1) if cu.any() and E0 > 0 else np.nan
    unflagged = E[hu | cu].mean() if (hu | cu).any() else np.nan
    flagged = E[hf | cf].mean() if (hf | cf).any() else np.nan
    P = float(np.clip(1 - flagged / unflagged, 0, 1)) if unflagged > 0 and np.isfinite(flagged) else np.nan
    return kappa, P, E0


def imitation_drift(world, pi, z, beta):
    """Expected change direction of the honest share under the Fermi imitation rule.

    An honest j meeting a cheater k switches with probability F(pi_k - pi_j) and k switches the
    other way with F(pi_j - pi_k), F(u) = 1 / (1 + exp(-beta u)). Averaged over all honest-cheater
    pairs of strategic providers, the net flow towards honesty is proportional to
    mean tanh(beta (pi_H - pi_C) / 2). This equals the replicator's Delta only for small payoff
    differences; with skewed exposure the two can have opposite signs.
    """
    h = pi[world.strategic & (z == 0)]
    c = pi[world.strategic & (z == 1)]
    if len(h) == 0 or len(c) == 0:
        return np.nan
    return float(np.tanh(beta * (h[:, None] - c[None, :]) / 2).mean())


def run_cell(args):
    setting, cfg, gap, c, seed, rounds = args
    data = _data()
    f = cfg["population"]["false_flag_rate"]
    pop = dict(cfg["population"], catch_rate=min(1.0, f + gap), false_flag_rate=f, effort_cost=c)
    world = loop.build_world(data, pop, cfg["data"]["list_length"], np.random.default_rng([seed, 0]))
    z = loop.initial_strategies(world, np.random.default_rng([seed, 1]))
    shares, margins, drifts, E_prev, measured = [], [], [], None, None
    for t in range(rounds):
        flags = sim.draw_flags(world, z, np.random.default_rng([seed, 10, t]))
        boost = sim.boost_from(E_prev)
        s_norm = sim.minmax_rows(sim.observed_scores(world, z))
        lists = sim.top_k(sim.scores(world, POLICY, s_norm, boost if boost is not None
                                     else np.zeros(world.n_providers), flags), world.K)
        E = sim.exposure(world, lists)
        if t == 0:
            measured = _measure(world, E, z, flags)
            zero_share = float((E[world.strategic] == 0).mean())
        pi = sim.payoffs(world, E, z)
        shares.append(float(1 - z[world.strategic].mean()))
        margins.append(sim.margin(world, E, z))
        drifts.append(imitation_drift(world, pi, z, pop["selection_intensity"]))
        z = sim.imitation_update(world, z, pi, pop["revision_rate"],
                                 pop["selection_intensity"], np.random.default_rng([seed, 30, t]))
        E_prev = E
    shares.append(float(1 - z[world.strategic].mean()))       # share after the last update
    kappa, P, E0 = measured
    c_hat = c / E0 if E0 and E0 > 0 else np.nan
    a = pop["catch_rate"]
    pred = theory.scaled_margin(P, a, f, kappa, c_hat) if np.isfinite([kappa, P, c_hat]).all() else np.nan
    m0 = margins[0]
    return {
        "setting": setting, "a_minus_f": gap, "a": a, "f": f, "c": c, "seed": seed,
        "kappa": kappa, "P": P, "E0": E0, "c_hat": c_hat,
        "predicted_margin": pred,                                   # scaled by v E0
        "realised_margin_r0": m0 / E0 if E0 and np.isfinite(m0) else np.nan,
        "mean_realised_margin_first10": float(np.nanmean(margins[:10])),
        "imitation_drift_r0": drifts[0],
        "mean_imitation_drift_first10": float(np.nanmean(drifts[:10])),
        "zero_exposure_strategic_share_r0": zero_share,
        "x0": shares[0], "x10": shares[min(10, rounds)], "x30": shares[min(30, rounds)],
        "x_final": shares[-1], "x_min": min(shares), "x_max": max(shares),
    }


def run(seeds, rounds, workers):
    jobs = []
    for setting, path in SETTINGS.items():
        with open(path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        jobs += [(setting, cfg, float(g), float(c), s, rounds) for g in GAPS for c in COSTS for s in range(seeds)]
    print(f"[theory_check] {len(jobs)} cell-runs ({len(SETTINGS)} settings x {len(GAPS) * len(COSTS)} cells "
          f"x {seeds} seeds, {rounds} rounds each) on {workers} workers", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, row in enumerate(ex.map(run_cell, jobs, chunksize=4), 1):
            rows.append(row)
            if i % 90 == 0:
                print(f"  {i}/{len(jobs)} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "theory_check.csv"), index=False)
    return df


def _agreement(pred, obs):
    ok = np.isfinite(pred) & np.isfinite(obs)
    p, o = pred[ok] > 0, obs[ok]
    tp = int((p & o).sum()); tn = int((~p & ~o).sum()); fp = int((p & ~o).sum()); fn = int((~p & o).sum())
    return {"n": int(ok.sum()), "agreement": (tp + tn) / max(ok.sum(), 1),
            "predicted_stable": int(p.sum()), "predicted_stable_and_true": tp,
            "predicted_unstable_and_true": tn, "false_stable": fp, "missed_stable": fn,
            "precision_of_stable": tp / max(tp + fp, 1), "balanced_accuracy":
            0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))}


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(os.path.join(RES, "theory_check.csv"))
    summary = {}
    for setting, g in df.groupby("setting"):
        pred = g["predicted_margin"].to_numpy()
        tests = {
            "sign_test_round0": _agreement(pred, g["realised_margin_r0"].to_numpy() > 0),
            "direction_test_first10": _agreement(pred, (g["x10"] - g["x0"]).to_numpy() > 0),
            "direction_test_first10_by_imitation_drift": _agreement(
                g["mean_imitation_drift_first10"].to_numpy(), (g["x10"] - g["x0"]).to_numpy() > 0),
            "outcome_test_final_by_imitation_drift": _agreement(
                g["imitation_drift_r0"].to_numpy(), g["x_final"].to_numpy() > 0.5),
            "outcome_test_x30_above_half": _agreement(pred, g["x30"].to_numpy() > 0.5),
            "outcome_test_final_above_half": _agreement(pred, g["x_final"].to_numpy() > 0.5),
        }
        ok = np.isfinite(pred) & np.isfinite(g["realised_margin_r0"])
        summary[setting] = {
            "tests": tests,
            "corr_predicted_vs_realised_margin": float(np.corrcoef(pred[ok], g["realised_margin_r0"][ok])[0, 1]),
            "kappa_mean": float(g["kappa"].mean()), "kappa_range": [float(g["kappa"].min()), float(g["kappa"].max())],
            "P_mean": float(g["P"].mean()), "E0_mean": float(g["E0"].mean()),
            "max_final_honest_share": float(g["x_final"].max()),
            "weak_detector_max_final_share": float(g[g.a_minus_f <= 0.2]["x_final"].max()),
            "mean_final_share": float(g["x_final"].mean()),
            "zero_exposure_strategic_share_r0": float(g["zero_exposure_strategic_share_r0"].mean()),
        }
    with open(os.path.join(RES, "theory_check_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    settings = list(SETTINGS)
    fig, axes = plt.subplots(2, len(settings), figsize=(6.2 * len(settings), 9.4))
    for j, setting in enumerate(settings):
        g = df[df.setting == setting]
        cell = g.groupby(["a_minus_f", "c"]).agg(x=("x_final", "mean"), pred=("predicted_margin", "mean")).reset_index()
        grid = cell.pivot(index="a_minus_f", columns="c", values="x")
        pred = cell.pivot(index="a_minus_f", columns="c", values="pred")
        ax = axes[0, j]
        im = ax.pcolormesh(grid.columns, grid.index, grid.values, cmap="RdYlGn", vmin=0, vmax=1, shading="nearest")
        if (pred.values > 0).any() and (pred.values < 0).any():
            ax.contour(pred.columns, pred.index, pred.values, levels=[0], colors="black", linewidths=2)
        ax.set_title(f"{setting}: final honest share (mean of seeds) and $\\Delta=0$")
        ax.set_xlabel("Honest effort cost $c$")
        ax.set_ylabel("Detector quality $a - f$")
        fig.colorbar(im, ax=ax, label="final honest share")
        ax = axes[1, j]
        ax.scatter(g["predicted_margin"], g["realised_margin_r0"], s=8, alpha=0.5,
                   c=np.where(g["x_final"] > 0.5, "#1e8449", "#c0392b"))
        lim = np.nanpercentile(np.abs(np.r_[g["predicted_margin"], g["realised_margin_r0"]]), 99)
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
        ax.axhline(0, color="grey", lw=0.6)
        ax.axvline(0, color="grey", lw=0.6)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("Predicted margin (closed form, round 0)")
        ax.set_ylabel("Realised margin $\\Delta/(vE_0)$ in round 0")
        ax.set_title(f"{setting}: green = final honest share > 0.5")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.join(RES, "figures"), exist_ok=True)
    fig.savefig(os.path.join(RES, "figures", "theory_check.png"), dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "report"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    if args.command == "run":
        run(args.seeds, args.rounds, args.workers)
    report()


if __name__ == "__main__":
    main()
