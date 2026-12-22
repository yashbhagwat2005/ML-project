"""Check that numbers cited in paper/main.tex match the result files.

    python paper/fact_check.py        (run from the repository root)

Each check recomputes a value from results/kuairec/stability/*.csv|json and confirms that the
formatted value appears in main.tex next to the given anchor text. It also fails if main.tex
mentions OMNI-BAR or any of its components (see FORBIDDEN). Prints one line per check and
exits with status 1 if any check fails.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

RES = os.path.join("results", "kuairec", "stability")
TEX = open(os.path.join("paper", "main.tex"), encoding="utf-8").read()
TEXT = re.sub(r"\s+", " ", TEX)
FAIL = []


# The paper must never mention OMNI-BAR or anything that belongs to it (project rule, see
# AGENTS.md section 6). Matched case-insensitively against the whole of main.tex.
FORBIDDEN = [
    (r"omni[\s_-]*bar", "OMNI-BAR"),
    (r"\bmsrs\b", "MSRS (OMNI-BAR's former name)"),
    (r"\bcape\b", "CAPE (OMNI-BAR's fairness objective)"),
    (r"capacity[\s-]*aware progressive exposure", "CAPE (OMNI-BAR's fairness objective)"),
    (r"\bdopm\b", "DOPM (OMNI-BAR objective)"),
    (r"\bpsnr\b", "PSNR filter (OMNI-BAR operator)"),
    (r"weighted roulette", "weighted roulette seeding (OMNI-BAR operator)"),
    (r"bargain[\s-]*rec", "BARGAIN-Rec (built on OMNI-BAR)"),
    (r"ks[\s-]*selector", "KS selector (selects from OMNI-BAR fronts)"),
]


def check_forbidden():
    for pattern, label in FORBIDDEN:
        hits = [i + 1 for i, line in enumerate(TEX.splitlines()) if re.search(pattern, line, re.I)]
        ok = not hits
        print(f"[{'ok' if ok else 'FAIL'}] no mention of {label}" + ("" if ok else f": lines {hits}"))
        if not ok:
            FAIL.append(f"forbidden: {label}")


def check(name, value, text):
    ok = text in TEXT
    print(f"[{'ok' if ok else 'FAIL'}] {name}: {value!r} -> '{text}'")
    if not ok:
        FAIL.append(name)


def main():
    t = pd.read_csv(os.path.join(RES, "summary_table.csv"), index_col=0)
    sig = pd.concat([pd.read_csv(os.path.join(RES, "significance.csv")),
                     pd.read_csv(os.path.join(RES, "extra_significance.csv"))])
    ex = pd.read_csv(os.path.join(RES, "extra_summary.csv"), index_col=0)
    cal = json.load(open(os.path.join(RES, "calibration.json"), encoding="utf-8"))
    tc = pd.read_csv(os.path.join(RES, "theory_check.csv"))

    p = lambda b, m: float(sig[(sig.baseline == b) & (sig.metric == m)].p_holm.iloc[0])

    # --- main comparison (RQ1-RQ4) --------------------------------------------------------------
    check("AUC ours", t.loc["nsga2_stability", "auc_true_ndcg_mean"], f"{t.loc['nsga2_stability', 'auc_true_ndcg_mean']:.3f} against {t.loc['nsga2_plain', 'auc_true_ndcg_mean']:.3f} for NSGA-II")
    check("x(T) ours", t.loc["nsga2_stability", "final_honest_share_mean"], f"{t.loc['nsga2_stability', 'final_honest_share_mean']:.3f} \\pm {t.loc['nsga2_stability', 'final_honest_share_std']:.3f}")
    check("x(T) fixed", t.loc["nsga2_fixed_penalty", "final_honest_share_mean"], f"{t.loc['nsga2_fixed_penalty', 'final_honest_share_mean']:.3f} \\pm {t.loc['nsga2_fixed_penalty', 'final_honest_share_std']:.3f}")
    check("p AUC vs NSGA-II", p("nsga2_plain", "auc_true_ndcg"), f"p = {p('nsga2_plain', 'auc_true_ndcg'):.3f}")
    check("p x(T) vs fixed", p("nsga2_fixed_penalty", "final_honest_share"), f"p = {p('nsga2_fixed_penalty', 'final_honest_share'):.3f}")
    check("p AUC vs fixed", p("nsga2_fixed_penalty", "auc_true_ndcg"), f"p = {p('nsga2_fixed_penalty', 'auc_true_ndcg'):.3f}")
    check("cheater exposure ours", ex.loc["nsga2_stability", "cheater_exposure_share_mean"], f"{100 * ex.loc['nsga2_stability', 'cheater_exposure_share_mean']:.1f}\\% of exposure")
    check("cheater exposure NSGA-II", ex.loc["nsga2_plain", "cheater_exposure_share_mean"], f"against {100 * ex.loc['nsga2_plain', 'cheater_exposure_share_mean']:.1f}\\% under NSGA-II")
    check("P10 NDCG", ex.loc["nsga2_stability", "p10_user_true_ndcg_mean"], f"from {ex.loc['nsga2_plain', 'p10_user_true_ndcg_mean']:.3f} to {ex.loc['nsga2_stability', 'p10_user_true_ndcg_mean']:.3f}")
    check("feasible rate", ex.loc["nsga2_stability", "feasible_rate_mean"], f"in only {100 * ex.loc['nsga2_stability', 'feasible_rate_mean']:.0f}\\% of the rounds")
    check("positive margin rate", ex.loc["nsga2_stability", "positive_margin_rate_mean"], f"positive in only {100 * ex.loc['nsga2_stability', 'positive_margin_rate_mean']:.0f}\\% of rounds")
    check("seconds per round", t.loc["nsga2_stability", "mean_seconds_per_round_mean"], f"{t.loc['nsga2_stability', 'mean_seconds_per_round_mean']:.1f} seconds per round against {t.loc['nsga2_plain', 'mean_seconds_per_round_mean']:.1f}")

    # --- calibration --------------------------------------------------------------------------
    ev = cal["evidence"]
    check("delta", cal["delta"], f"$\\delta = {cal['delta']:.3f}$")
    check("q", cal["q"], f"$q = {cal['q']:.3f}$")
    check("a", cal["catch_rate_a"], f"$a = {cal['catch_rate_a']:.3f}$")
    check("f", cal["false_flag_rate_f"], f"$f = {cal['false_flag_rate_f']:.3f}$")
    check("plan recipe delta", ev["plan_recipe_delta"], f"negative boost (${ev['plan_recipe_delta']:.3f}$)")
    check("short-share corr", ev["corr_with_gap"]["short_share"], f"correlates ${ev['corr_with_gap']['short_share']:.2f}$")
    check("clickbait quality", ev["clickbait_videos_true_quality"], f"short-play share ({ev['clickbait_videos_true_quality']:.3f}) and the other videos ({ev['other_videos_true_quality']:.3f})")
    check("provider AUC", ev["detector_provider_auc"], f"AUC of {ev['detector_provider_auc']:.2f} at the provider level")
    check("positives", ev["detector_positive_providers"], f"({ev['detector_positive_providers']} of the {ev['detector_eligible_providers']} eligible providers)")
    check("uncapped f", ev["detector_unconstrained_youden_point"]["f"], f"flags {100 * ev['detector_unconstrained_youden_point']['f']:.0f}\\% of honest providers")
    check("a-f calibrated", cal["a_minus_f"], f"$a - f = {cal['a_minus_f']:.2f}$ against {cal['default']['a'] - cal['default']['f']:.2f}")
    check("boost ratio > 5", cal["default"]["delta"] / cal["delta"], "more than five times")
    assert cal["default"]["delta"] / cal["delta"] > 5

    # --- theory check -------------------------------------------------------------------------
    for s, g in tc.groupby("setting"):
        rise = (g.x10 - g.x0) > 0
        fin = g.x_final > 0.5
        pm = g.predicted_margin
        ok = pm.notna()
        corr = np.corrcoef(pm[ok], g.realised_margin_r0[ok])[0, 1]
        check(f"{s} corr", corr, f"{corr:.3f}")
        nonpos = g.mean_imitation_drift_first10 <= 0
        check(f"{s} never rose when drift<=0", int(rise[nonpos].sum()), f"0 of {int(nonpos.sum())} {s} runs")
        pos0 = g.imitation_drift_r0 > 0
        check(f"{s} drift>0 -> honest", int(fin[pos0].sum()), f"{int(fin[pos0].sum())}" + (f" of {int(pos0.sum())} calibrated" if s == "calibrated" else f" default runs"))
        check(f"{s} runs honest majority", int(fin.sum()), f"{int(fin.sum())}")
        cell = g.groupby(["a_minus_f", "c"]).x_final.mean()
        check(f"{s} cells honest majority", int((cell > 0.5).sum()), f"{int((cell > 0.5).sum())}")
        check(f"{s} mean final", g.x_final.mean(), f"{g.x_final.mean():.3f}")
        check(f"{s} kappa mean", g.kappa.mean(), f"{g.kappa.mean():.2f}" if s == "calibrated" else f"{g.kappa.mean():.1f}")
    cal_g = tc[tc.setting == "calibrated"]
    q = (cal_g.predicted_margin > 0) & (cal_g.mean_imitation_drift_first10 < 0)
    check("calibrated CF>0 drift<0 runs", int(q.sum()), f"In the {int(q.sum())} calibrated runs")
    check("... of which fell", int(((cal_g.x10 - cal_g.x0) < 0)[q].sum()), f"fell in {int(((cal_g.x10 - cal_g.x0) < 0)[q].sum())}")
    pos = cal_g.predicted_margin > 0
    check("calibrated CF predicted positive", int(pos.sum()), f"positive margin in {int(pos.sum())} runs")
    check("... rose in first 10", int(((cal_g.x10 - cal_g.x0) > 0)[pos].sum()), f"in only {int(((cal_g.x10 - cal_g.x0) > 0)[pos].sum())} of them")
    with open(os.path.join(RES, "provider_stats.json"), "r", encoding="utf-8") as fh:
        ps = json.load(fh)
    single = ps["single_video_providers"]
    check("single-video providers", single, f"{single:,} of {ps['n_providers']:,}".replace(",", "{,}"))
    check("single-video share", single / ps["n_providers"], f"{round(100 * single / ps['n_providers'])}\\%")
    check("eligible providers", ps["n_eligible"], f"the {ps['n_eligible']} eligible")
    check("video share of eligible", ps["video_share_of_eligible"], f"{round(100 * ps['video_share_of_eligible'])}\\% of the videos")
    check("a=f calibrated max",cal_g[cal_g.a_minus_f == 0].x_final.max(), "above 0.17")
    assert cal_g[cal_g.a_minus_f == 0].x_final.max() <= 0.17
    zero = tc.groupby("setting").zero_exposure_strategic_share_r0.mean()
    check("zero-exposure share", zero.to_dict(), f"about {100 * zero.min():.0f}--{100 * zero.max():.0f}\\%")

    check_forbidden()

    print(f"\n{len(FAIL)} failed" if FAIL else "\nall checks passed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
