"""Figures and LaTeX tables for the paper draft, generated from the result CSVs.

    python -m stability.make_paper_assets

Reads results/kuairec/stability/{all_rounds,extra_rounds,extra_per_seed,per_seed_summary,
significance,extra_significance,static_hypervolume,heatmap}.csv and writes paper/figures/*.pdf
(+ .png) and paper/tables/*.tex. Nothing here is typed by hand.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import theory  # noqa: E402

RES = os.path.join("results", "kuairec", "stability")
FIG = os.path.join("paper", "figures")
TAB = os.path.join("paper", "tables")

NAME = {
    "nsga2_stability": "SA-NSGA-II (ours)",
    "nsga2_fixed_penalty": "NSGA-II + fixed penalty",
    "weighted_sum": "Weighted sum",
    "moead_plain": "MOEA/D",
    "nsga3_plain": "NSGA-III",
    "nsga2_plain": "NSGA-II",
    "relevance_only": "Relevance only",
    "nsga2_stability_objective": "SA-NSGA-II (4th obj.)",
    "oracle": "Oracle",
    "cpfair": "CPFair",
    "cpfair_strong": "CPFair ($10^5\\times$ weights)",
    "pmmf": "P-MMF",
    "pmoea_ms": "PMOEA",
}
MS_ORDER = ["nsga2_stability", "nsga2_plain", "relevance_only", "cpfair", "cpfair_strong", "pmmf", "pmoea_ms"]
ORDER =["nsga2_stability", "nsga2_stability_objective", "nsga2_fixed_penalty", "nsga2_plain",
         "nsga3_plain", "moead_plain", "weighted_sum", "relevance_only", "oracle"]
STYLE = {
    "nsga2_stability": dict(color="#c0392b", lw=2.6, ls="-"),
    "nsga2_fixed_penalty": dict(color="#e67e22", lw=1.8, ls="-"),
    "weighted_sum": dict(color="#b7950b", lw=1.5, ls="-."),
    "moead_plain": dict(color="#2471a3", lw=1.3, ls="--"),
    "nsga3_plain": dict(color="#6c3483", lw=1.3, ls="--"),
    "nsga2_plain": dict(color="#1e8449", lw=1.6, ls="--"),
    "relevance_only": dict(color="#7f8c8d", lw=1.3, ls=":"),
    "nsga2_stability_objective": dict(color="#d98880", lw=1.3, ls=":"),
    "oracle": dict(color="#111111", lw=1.2, ls=(0, (1, 1))),
}
PROPOSED = "nsga2_stability"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def curves(ax, df, col, methods, band=(PROPOSED, "nsga2_fixed_penalty", "nsga2_plain")):
    for m in methods:
        g = df[df.method == m].groupby("round")[col].agg(["mean", "std"])
        ax.plot(g.index, g["mean"], label=NAME[m], **STYLE[m])
        if m in band:
            ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"],
                            color=STYLE[m]["color"], alpha=0.12, lw=0)
    ax.set_xlabel("Round $t$")
    ax.grid(alpha=0.3)


def fig_dynamics(rounds):
    methods = [m for m in ORDER if m in set(rounds.method)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
    curves(axes[0], rounds, "honest_share", methods)
    axes[0].set_ylabel("Honest share $x(t)$")
    axes[0].set_title("(a) Provider population")
    no_oracle = [m for m in methods if m != "oracle"]
    curves(axes[1], rounds, "true_ndcg", no_oracle)
    axes[1].set_ylabel("True NDCG@10")
    axes[1].set_title("(b) True user quality (oracle = 1.0, not shown)")
    axes[0].legend(fontsize=7.5, ncol=2, loc="center left", bbox_to_anchor=(0.02, 0.62))
    save(fig, "fig_dynamics")


def fig_cheaters(rounds, extra):
    methods = [m for m in ORDER if m in set(extra.method) and m != "oracle"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    curves(axes[0], extra, "cheater_exposure_share", methods)
    axes[0].set_ylabel("Cheater exposure share")
    axes[0].set_title("(a) Exposure captured by cheaters")
    curves(axes[1], extra, "satisfied_rate_at_k", methods)
    axes[1].set_ylabel("Satisfied-view rate@10")
    axes[1].set_title("(b) Recommended items watched in full")
    gap = rounds.assign(gap=rounds.observed_utility - rounds.true_ndcg)
    curves(axes[2], gap, "gap", methods)
    axes[2].set_ylabel("Observed utility $-$ true NDCG")
    axes[2].set_title("(c) Deception gap")
    axes[0].legend(fontsize=7.5, loc="upper left")
    save(fig, "fig_cheaters")


def fig_tradeoff(per_seed, extra_seed):
    d = per_seed.merge(extra_seed, on=["method", "seed"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
    for m in ORDER:
        g = d[d.method == m]
        if g.empty or m == "oracle":
            continue
        c = STYLE[m]["color"]
        big = m == PROPOSED
        for ax, xcol, ycol in ((axes[0], "final_honest_share", "auc_true_ndcg"),
                               (axes[1], "cheater_exposure_share", "p10_user_true_ndcg")):
            ax.errorbar(g[xcol].mean(), g[ycol].mean(), xerr=g[xcol].std(), yerr=g[ycol].std(),
                        fmt="o", color=c, ms=10 if big else 6, capsize=3, lw=1,
                        mec="black" if big else c, label=NAME[m])
    axes[0].set_xlabel("Final honest share $x(T)$")
    axes[0].set_ylabel("Long-run true NDCG@10 (AUC)")
    axes[0].set_title("(a) Ecosystem health vs user quality")
    axes[1].set_xlabel("Cheater exposure share (mean over rounds)")
    axes[1].set_ylabel("True NDCG@10 of the worst-served 10% of users")
    axes[1].set_title("(b) Cheater exposure vs worst-served users")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7.5, loc="lower right")
    save(fig, "fig_tradeoff")


def fig_theory():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    for label, pi_c, color in (("No penalty ($\\bar\\Pi_C = 1.0$)", 1.0, "#c0392b"),
                               ("Penalty ($\\bar\\Pi_C = 0.7$)", 0.7, "#1e8449")):
        x = [0.5]
        for _ in range(20):
            x.append(x[-1] * 0.8 / (x[-1] * 0.8 + (1 - x[-1]) * pi_c))
        ax.plot(range(21), x, marker="o", ms=3, lw=2, color=color, label=label)
    ax.axhline(0.5, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("Round")
    ax.set_ylabel("Honest share $x$")
    ax.set_title("(a) Discrete replicator update, $\\bar\\Pi_H = 0.8$")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax = axes[1]
    gaps = np.linspace(0.02, 0.9, 200)
    for kappa, color in ((0.0, "#1f4e9c"), (0.2, "#2e86c1"), (0.5, "#85c1e9")):
        ax.plot(gaps, np.clip([theory.min_penalty(0.1 + g, 0.1, kappa, 0.2) for g in gaps], 0, 2),
                lw=2, color=color, label=f"$\\kappa = {kappa}$")
    ax.axhline(1.0, color="black", lw=1, ls="--")
    ax.set_xlabel("Detector quality $a - f$")
    ax.set_ylabel("Minimum penalty $P^*$")
    ax.set_title("(b) Proposition 2 ($\\hat c = 0.2$, $f = 0.1$)")
    ax.set_ylim(0, 2)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, "fig_theory")


def fig_heatmap(heat):
    grid = heat.pivot(index="a_minus_f", columns="c", values="final_honest_share")
    pred = heat.pivot(index="a_minus_f", columns="c", values="predicted_margin")
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    im = ax.pcolormesh(grid.columns, grid.index, grid.values, cmap="RdYlGn", vmin=0, vmax=1, shading="nearest")
    if (pred.values > 0).any() and (pred.values < 0).any():
        ax.contour(pred.columns, pred.index, pred.values, levels=[0], colors="black", linewidths=2)
    ax.set_xlabel("Honest effort cost $c$")
    ax.set_ylabel("Detector quality $a - f$")
    fig.colorbar(im, label="Final honest share $x(30)$")
    save(fig, "fig_heatmap")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def cell(mean, sd=None, d=3, bold=False):
    if mean is None or not np.isfinite(mean):
        return "--"
    s = f"{mean:.{d}f}"
    if bold:
        s = f"\\textbf{{{s}}}"
    if sd is not None and np.isfinite(sd):
        s += f" {{\\scriptsize$\\pm${sd:.{d}f}}}"
    return s


def table(per, columns, path, methods=ORDER):
    """columns: list of (column, header, direction, decimals, show_sd); direction 'max'/'min'/None."""
    stats = per.groupby("method").agg(["mean", "std"])
    methods = [m for m in methods if m in stats.index]
    best = {}
    for col, _, direction, _, _ in columns:
        vals = stats.loc[[m for m in methods if m != "oracle"], (col, "mean")]
        best[col] = (vals.idxmax() if direction == "max" else vals.idxmin()) if direction else None
    lines = ["\\begin{tabular}{l" + "c" * len(columns) + "}", "\\toprule",
             "Method & " + " & ".join(h for _, h, _, _, _ in columns) + " \\\\", "\\midrule"]
    for m in methods:
        if m == "oracle":
            lines.append("\\midrule")
        row = [NAME[m]]
        for col, _, _, d, show_sd in columns:
            row.append(cell(stats.loc[m, (col, "mean")], stats.loc[m, (col, "std")] if show_sd else None,
                            d, bold=best[col] == m))
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def sig_table(sig, metrics, path, base=None):
    """Rows: baselines; per metric: mean difference (ours - baseline) and Holm p."""
    base = base or [m for m in ORDER if m not in (PROPOSED, "oracle")]
    lines = ["\\begin{tabular}{l" + "rr" * len(metrics) + "}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{h}}}" for _, h in metrics) + " \\\\",
             "Baseline & " + " & ".join("$\\Delta$ & $p_{\\text{Holm}}$" for _ in metrics) + " \\\\", "\\midrule"]
    for b in base:
        row = [NAME[b]]
        for col, _ in metrics:
            r = sig[(sig.baseline == b) & (sig.metric == col)]
            if r.empty or not np.isfinite(r.p_holm.iloc[0]):
                row += ["--", "--"]
                continue
            p = r.p_holm.iloc[0]
            ptxt = f"{p:.3f}"
            row += [f"{r.mean_diff.iloc[0]:+.3f}", f"\\textbf{{{ptxt}}}" if p < 0.05 else ptxt]
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def fig_theory_check(tc):
    """Theory check (5 seeds x 100 rounds): final honest share per cell for both parameter
    settings, and the closed-form margin against the pairwise imitation drift."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, setting, title in ((axes[0], "default", "(a) Default parameters"),
                               (axes[1], "calibrated", "(b) Calibrated parameters")):
        g = tc[tc.setting == setting]
        cell = g.groupby(["a_minus_f", "c"]).agg(x=("x_final", "mean"), pred=("predicted_margin", "mean")).reset_index()
        grid = cell.pivot(index="a_minus_f", columns="c", values="x")
        pred = cell.pivot(index="a_minus_f", columns="c", values="pred")
        im = ax.pcolormesh(grid.columns, grid.index, grid.values, cmap="RdYlGn", vmin=0, vmax=1, shading="nearest")
        if (pred.values > 0).any() and (pred.values < 0).any():
            ax.contour(pred.columns, pred.index, pred.values, levels=[0], colors="black", linewidths=2)
        ax.set_xlabel("Honest effort cost $c$")
        ax.set_ylabel("Detector quality $a - f$")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label="Final honest share $x(100)$")
    ax = axes[2]
    g = tc[tc.setting == "calibrated"]
    green = g["x_final"] > 0.5
    ax.scatter(g["predicted_margin"][~green], g["imitation_drift_r0"][~green], s=9, alpha=0.5,
               color="#c0392b", label="$x(100) \\leq 0.5$")
    ax.scatter(g["predicted_margin"][green], g["imitation_drift_r0"][green], s=12, alpha=0.8,
               color="#1e8449", label="$x(100) > 0.5$")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(-2, 1)
    ax.set_xlabel("Closed-form margin $\\Delta/(vE_0)$, round 0")
    ax.set_ylabel("Pairwise imitation drift $D$, round 0")
    ax.set_title("(c) Calibrated: closed form vs. imitation drift")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig_theory_check")


def _tests(pred, obs):
    ok = np.isfinite(pred) & np.isfinite(obs.astype(float))
    p, o = pred[ok] > 0, obs[ok].astype(bool)
    tp, tn = int((p & o).sum()), int((~p & ~o).sum())
    fp, fn = int((p & ~o).sum()), int((~p & o).sum())
    return {"n": int(ok.sum()), "bal": 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)),
            "agree": (tp + tn) / max(int(ok.sum()), 1), "pos": tp + fp, "tp": tp}


def tab_theory(tc, path):
    """One row per (setting, predictor): how well it predicts the realised sign of Delta in round 0,
    the direction of the honest share over the first 10 rounds, and x(100) > 0.5."""
    lines = ["\\begin{tabular}{llccccc}", "\\toprule",
             "Setting & Predictor & Sign of $\\Delta$ & Direction & Outcome & Predicted & of which \\\\",
             " & & (agreement) & (bal.\\ acc.) & (bal.\\ acc.) & stable & $x(100) > 0.5$ \\\\", "\\midrule"]
    for setting in ("default", "calibrated"):
        g = tc[tc.setting == setting]
        rise = ((g["x10"] - g["x0"]) > 0).to_numpy()
        final = (g["x_final"] > 0.5).to_numpy()
        cf = g["predicted_margin"].to_numpy()
        sign = _tests(cf, (g["realised_margin_r0"] > 0).to_numpy())
        rows = [("Closed form", f"{sign['agree']:.3f}", _tests(cf, rise), _tests(cf, final)),
                ("Imitation drift", "--", _tests(g["mean_imitation_drift_first10"].to_numpy(), rise),
                 _tests(g["imitation_drift_r0"].to_numpy(), final))]
        for i, (name, s, d, o) in enumerate(rows):
            label = setting.capitalize() if i == 0 else ""
            lines.append(f"{label} & {name} & {s} & {d['bal']:.3f} & {o['bal']:.3f} & {o['pos']} & {o['tp']} \\\\")
        if setting == "default":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def tab_calibration(cal, path):
    d = cal["default"]
    ev = cal["evidence"]
    rows = [
        ("Score boost $\\delta$", f"{d['delta']:.3f}", f"{cal['delta']:.3f}",
         "95th percentile over eligible providers of the mean over-prediction $\\hat{s} - r$"),
        ("Quality drop $q$", f"{d['q']:.3f}", f"{cal['q']:.3f}",
         "True-quality gap of the 10\\% of videos with the highest short-play share"),
        ("Catch rate $a$", f"{d['a']:.3f}", f"{cal['catch_rate_a']:.3f}",
         f"Behavioural-signal detector, provider AUC {ev['detector_provider_auc']:.2f}"),
        ("False-flag rate $f$", f"{d['f']:.3f}", f"{cal['false_flag_rate_f']:.3f}",
         "Operating point: largest $a - f$ with $f \\leq 0.2$"),
    ]
    lines = ["\\begin{tabular}{lccp{7.2cm}}", "\\toprule", "Parameter & Default & Calibrated & Estimated from \\\\",
             "\\midrule"] + [" & ".join(r) + " \\\\" for r in rows] + ["\\bottomrule", "\\end{tabular}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def theory_assets():
    """Only the theory-check and calibration figure and tables."""
    import json
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    tc = pd.read_csv(os.path.join(RES, "theory_check.csv"))
    with open(os.path.join(RES, "calibration.json"), "r", encoding="utf-8") as fh:
        cal = json.load(fh)
    fig_theory_check(tc)
    tab_theory(tc, os.path.join(TAB, "tab_theory.tex"))
    tab_calibration(cal, os.path.join(TAB, "tab_calibration.tex"))


def provider_assets():
    """Provider statistics table; needs the prepared KuaiRec cache (skipped if absent)."""
    from . import provider_stats
    if not os.path.exists(provider_stats.CACHE):
        print("[assets] prepared.npz not found: skipping the provider statistics table")
        return
    d = np.load(provider_stats.CACHE, allow_pickle=True)
    provider_stats.write_table(provider_stats.compute({k: d[k] for k in d.files}))


def ms_assets():
    """Tables of the comparison with the multi-stakeholder re-rankers (needs stability.compare_ms)."""
    path = os.path.join(RES, "ms_per_seed.csv")
    if not os.path.exists(path):
        print("[assets] ms_per_seed.csv not found: skipping the multi-stakeholder tables")
        return
    per = pd.read_csv(path).drop(columns=["seed"])
    sig = pd.read_csv(os.path.join(RES, "ms_significance.csv"))
    table(per, [
        ("auc_true_ndcg", "AUC$_{\\text{TU}}\\uparrow$", "max", 3, True),
        ("final_honest_share", "$x(T)\\uparrow$", "max", 3, True),
        ("cheater_exposure_share", "Cheater exp.\\ share$\\downarrow$", "min", 3, True),
        ("p10_user_true_ndcg", "P10 user NDCG$\\uparrow$", "max", 3, True),
        ("mean_seconds_per_round", "s/round", None, 1, False),
    ], os.path.join(TAB, "tab_ms_outcomes.tex"), methods=MS_ORDER)
    table(per, [
        ("mean_gini", "Exposure Gini$\\downarrow$", "min", 3, False),
        ("mean_coverage", "Coverage$\\uparrow$", "max", 3, False),
        ("provider_exposure_entropy", "Exposure entropy$\\uparrow$", "max", 3, False),
        ("top10pct_provider_share", "Top-10\\% share$\\downarrow$", "min", 3, False),
        ("user_ndcg_gini", "User NDCG Gini$\\downarrow$", "min", 3, False),
        ("quality_exposure_corr", "Quality--exposure corr.$\\uparrow$", "max", 3, False),
    ], os.path.join(TAB, "tab_ms_stakeholders.tex"), methods=MS_ORDER)
    sig_table(sig, [("auc_true_ndcg", "AUC$_{\\text{TU}}$"), ("final_honest_share", "$x(T)$"),
                    ("cheater_exposure_share", "Cheater exp.\\ share"),
                    ("provider_exposure_entropy", "Exposure entropy"),
                    ("user_ndcg_gini", "User NDCG Gini")],
              os.path.join(TAB, "tab_ms_significance.tex"),
              base=[m for m in MS_ORDER if m != PROPOSED])


def main():
    theory_assets()
    provider_assets()
    ms_assets()
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    rounds = pd.read_csv(os.path.join(RES, "all_rounds.csv"))
    extra = pd.read_csv(os.path.join(RES, "extra_rounds.csv"))
    per_seed = pd.read_csv(os.path.join(RES, "per_seed_summary.csv"))
    extra_seed = pd.read_csv(os.path.join(RES, "extra_per_seed.csv"))
    heat = pd.read_csv(os.path.join(RES, "heatmap.csv"))
    sig = pd.concat([pd.read_csv(os.path.join(RES, "significance.csv")),
                     pd.read_csv(os.path.join(RES, "extra_significance.csv"))], ignore_index=True)

    fig_dynamics(rounds)
    fig_cheaters(rounds, extra)
    fig_tradeoff(per_seed, extra_seed)
    fig_theory()
    fig_heatmap(heat)

    per = per_seed.merge(extra_seed, on=["method", "seed"]).drop(columns=["seed"])
    per = per.replace([np.inf, -np.inf], np.nan)
    per["exposure_ratio_c_over_h"] = per["cheater_mean_exposure"] / per["honest_strategic_mean_exposure"]
    table(per, [
        ("auc_true_ndcg", "AUC$_{\\text{TU}}\\uparrow$", "max", 3, True),
        ("late_true_ndcg", "Late NDCG$\\uparrow$", "max", 3, True),
        ("round0_true_ndcg", "Round-0 NDCG$\\uparrow$", "max", 3, True),
        ("final_honest_share", "$x(T)\\uparrow$", "max", 3, True),
        ("honest_share_auc", "$\\bar x\\uparrow$", "max", 3, True),
        ("observed_minus_true", "Decep.\\ gap$\\downarrow$", "min", 3, True),
    ], os.path.join(TAB, "tab_main.tex"))
    table(per, [
        ("cheater_exposure_share", "Cheater exp.\\ share$\\downarrow$", "min", 3, True),
        ("users_exposed_to_cheaters", "Users exposed$\\downarrow$", "min", 3, True),
        ("satisfied_rate_at_k", "Satisfied@10$\\uparrow$", "max", 3, True),
        ("true_quality_at_k", "Quality@10$\\uparrow$", "max", 3, True),
        ("p10_user_true_ndcg", "P10 user NDCG$\\uparrow$", "max", 3, True),
        ("quality_retention", "Retention$\\uparrow$", "max", 3, True),
    ], os.path.join(TAB, "tab_lists.tex"))
    table(per, [
        ("mean_gini", "Gini$\\downarrow$", "min", 3, True),
        ("mean_coverage", "Coverage$\\uparrow$", "max", 3, True),
        ("exposure_ratio_c_over_h", "$\\bar E_C/\\bar E_H\\downarrow$", "min", 2, True),
        ("false_flag_exposure_ratio", "False-flag ratio$\\uparrow$", "max", 3, False),
        ("collapsed_below_025", "Collapse rate$\\downarrow$", "min", 1, False),
        ("positive_margin_rate", "$\\Pr[\\Delta{>}0]\\uparrow$", "max", 3, False),
        ("mean_w3", "$\\bar w_3$", None, 3, False),
        ("mean_seconds_per_round", "s/round$\\downarrow$", "min", 1, False),
    ], os.path.join(TAB, "tab_providers.tex"))
    sig_table(sig, [("auc_true_ndcg", "AUC$_{\\text{TU}}$"), ("final_honest_share", "$x(T)$"),
                    ("cheater_exposure_share", "Cheater exp.\\ share"),
                    ("p10_user_true_ndcg", "P10 user NDCG"),
                    ("deception_gap_late", "Late decep.\\ gap")],
              os.path.join(TAB, "tab_significance.tex"))
    print("wrote", sorted(os.listdir(FIG)), sorted(os.listdir(TAB)))


if __name__ == "__main__":
    main()
