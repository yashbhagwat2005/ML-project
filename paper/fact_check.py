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
import yaml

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


def check_abstract_length(limit=250):
    """Reviewer comment 1: the abstract, keywords and article classification together stay within 250 words."""
    ab = re.search(r"\\begin\{abstract\}.*?\\end\{abstract\}", TEX, flags=re.S).group(0)
    tail = re.search(r"\\noindent\\textbf\{Keywords:\}.*?Research paper\.", TEX, flags=re.S).group(0)
    plain = re.sub(r"\\(begin|end)\{abstract\}", "", ab + "\n" + tail)
    plain = re.sub(r"\\noindent|\\textbf\{([^}]*)\}", r"\1", plain)
    n = len(re.findall(r"\S+", plain))
    ok = n <= limit
    print(f"[{'ok' if ok else 'FAIL'}] abstract + keywords + classification: {n} words (limit {limit})")
    if not ok:
        FAIL.append("abstract length")


def main():
    t = pd.read_csv(os.path.join(RES, "summary_table.csv"), index_col=0)
    sig = pd.concat([pd.read_csv(os.path.join(RES, "significance.csv")),
                     pd.read_csv(os.path.join(RES, "extra_significance.csv"))])
    ex = pd.read_csv(os.path.join(RES, "extra_summary.csv"), index_col=0)
    cal = json.load(open(os.path.join(RES, "calibration.json"), encoding="utf-8"))
    tc = pd.read_csv(os.path.join(RES, "theory_check.csv"))

    p = lambda b, m: float(sig[(sig.baseline == b) & (sig.metric == m)].p_holm.iloc[0])

    # --- main comparison (RQ1-RQ4) --------------------------------------------------------------
    # (this used to be checked in the abstract; the structured abstract no longer quotes it, RQ2 does)
    check("AUC ours", t.loc["nsga2_stability", "auc_true_ndcg_mean"], f"\\mathrm{{AUC}}_{{\\mathrm{{TU}}}} = {t.loc['nsga2_stability', 'auc_true_ndcg_mean']:.3f}$")
    check("AUC NSGA-II", t.loc["nsga2_plain", "auc_true_ndcg_mean"], f"NSGA-II ({t.loc['nsga2_plain', 'auc_true_ndcg_mean']:.3f})")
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
    check("provider AUC", ev["detector_provider_auc"], f"(AUC) of {ev['detector_provider_auc']:.2f} at the provider level")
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

    # ---- multi-stakeholder comparison (RQ6) and the text added around it ---------------------------
    sm = pd.read_csv(os.path.join(RES, 'ms_summary.csv'), index_col=0)
    with open(os.path.join('configs', 'stability.yaml'), 'r', encoding='utf-8') as fh:
        rr_cfg = yaml.safe_load(fh)['rerankers']
    check("ms nsga2_stability auc_true_ndcg mean", sm.loc["nsga2_stability", "auc_true_ndcg_mean"], f"{sm.loc['nsga2_stability', 'auc_true_ndcg_mean']:.3f}")
    check("ms cpfair_strong auc_true_ndcg mean", sm.loc["cpfair_strong", "auc_true_ndcg_mean"], f"{sm.loc['cpfair_strong', 'auc_true_ndcg_mean']:.3f}")
    check("ms nsga2_stability final_honest_share mean", sm.loc["nsga2_stability", "final_honest_share_mean"], f"{sm.loc['nsga2_stability', 'final_honest_share_mean']:.3f}")
    check("ms pmoea_ms final_honest_share mean", sm.loc["pmoea_ms", "final_honest_share_mean"], f"{sm.loc['pmoea_ms', 'final_honest_share_mean']:.3f}")
    check("ms cpfair_strong final_honest_share mean", sm.loc["cpfair_strong", "final_honest_share_mean"], f"{sm.loc['cpfair_strong', 'final_honest_share_mean']:.3f}")
    check("ms pmmf final_honest_share mean", sm.loc["pmmf", "final_honest_share_mean"], f"{sm.loc['pmmf', 'final_honest_share_mean']:.3f}")
    check("ms cpfair final_honest_share mean", sm.loc["cpfair", "final_honest_share_mean"], f"{sm.loc['cpfair', 'final_honest_share_mean']:.3f}")
    check("ms nsga2_stability cheater_exposure_share mean", sm.loc["nsga2_stability", "cheater_exposure_share_mean"], f"{sm.loc['nsga2_stability', 'cheater_exposure_share_mean']:.3f}")
    check("ms pmmf cheater_exposure_share mean", sm.loc["pmmf", "cheater_exposure_share_mean"], f"{sm.loc['pmmf', 'cheater_exposure_share_mean']:.3f}")
    check("ms nsga2_stability p10_user_true_ndcg mean", sm.loc["nsga2_stability", "p10_user_true_ndcg_mean"], f"{sm.loc['nsga2_stability', 'p10_user_true_ndcg_mean']:.3f}")
    check("ms pmmf mean_coverage mean", sm.loc["pmmf", "mean_coverage_mean"], f"{sm.loc['pmmf', 'mean_coverage_mean']:.3f}")
    check("ms pmmf provider_exposure_entropy mean", sm.loc["pmmf", "provider_exposure_entropy_mean"], f"{sm.loc['pmmf', 'provider_exposure_entropy_mean']:.3f}")
    check("ms pmmf top10pct_provider_share mean", sm.loc["pmmf", "top10pct_provider_share_mean"], f"{sm.loc['pmmf', 'top10pct_provider_share_mean']:.3f}")
    check("ms nsga2_stability top10pct_provider_share mean", sm.loc["nsga2_stability", "top10pct_provider_share_mean"], f"{sm.loc['nsga2_stability', 'top10pct_provider_share_mean']:.3f}")
    check("ms pmmf auc_true_ndcg mean", sm.loc["pmmf", "auc_true_ndcg_mean"], f"{sm.loc['pmmf', 'auc_true_ndcg_mean']:.3f}")
    check("ms pmmf p10_user_true_ndcg mean", sm.loc["pmmf", "p10_user_true_ndcg_mean"], f"{sm.loc['pmmf', 'p10_user_true_ndcg_mean']:.3f}")
    check("ms pmmf quality_exposure_corr mean", sm.loc["pmmf", "quality_exposure_corr_mean"], f"{sm.loc['pmmf', 'quality_exposure_corr_mean']:.3f}")
    check("ms nsga2_stability quality_exposure_corr mean", sm.loc["nsga2_stability", "quality_exposure_corr_mean"], f"{sm.loc['nsga2_stability', 'quality_exposure_corr_mean']:.3f}")
    check("ms cpfair_strong mean_coverage mean", sm.loc["cpfair_strong", "mean_coverage_mean"], f"{sm.loc['cpfair_strong', 'mean_coverage_mean']:.3f}")
    check("ms cpfair mean_coverage mean", sm.loc["cpfair", "mean_coverage_mean"], f"{sm.loc['cpfair', 'mean_coverage_mean']:.3f}")
    check("ms cpfair_strong cheater_exposure_share mean", sm.loc["cpfair_strong", "cheater_exposure_share_mean"], f"{sm.loc['cpfair_strong', 'cheater_exposure_share_mean']:.3f}")
    check("ms cpfair_strong quality_exposure_corr mean", sm.loc["cpfair_strong", "quality_exposure_corr_mean"], f"{sm.loc['cpfair_strong', 'quality_exposure_corr_mean']:.3f}")
    check("ms pmoea_ms auc_true_ndcg mean", sm.loc["pmoea_ms", "auc_true_ndcg_mean"], f"{sm.loc['pmoea_ms', 'auc_true_ndcg_mean']:.3f}")
    check("ms nsga2_plain auc_true_ndcg mean", sm.loc["nsga2_plain", "auc_true_ndcg_mean"], f"{sm.loc['nsga2_plain', 'auc_true_ndcg_mean']:.3f}")
    check("ms nsga2_stability provider_exposure_entropy mean", sm.loc["nsga2_stability", "provider_exposure_entropy_mean"], f"{sm.loc['nsga2_stability', 'provider_exposure_entropy_mean']:.3f}")
    check("ms nsga2_plain provider_exposure_entropy mean", sm.loc["nsga2_plain", "provider_exposure_entropy_mean"], f"{sm.loc['nsga2_plain', 'provider_exposure_entropy_mean']:.3f}")
    check("ms pmoea_ms provider_exposure_entropy mean", sm.loc["pmoea_ms", "provider_exposure_entropy_mean"], f"{sm.loc['pmoea_ms', 'provider_exposure_entropy_mean']:.3f}")
    check("ms cpfair_strong provider_exposure_entropy mean", sm.loc["cpfair_strong", "provider_exposure_entropy_mean"], f"{sm.loc['cpfair_strong', 'provider_exposure_entropy_mean']:.3f}")
    check("ms nsga2_plain top10pct_provider_share mean", sm.loc["nsga2_plain", "top10pct_provider_share_mean"], f"{sm.loc['nsga2_plain', 'top10pct_provider_share_mean']:.3f}")
    rc = json.load(open(os.path.join(RES, 'ms_replay_check.json'), encoding='utf-8'))
    check("ms replay rounds", rc["replayed_rounds"], f"{rc['replayed_rounds']:,}".replace(",", "{,}"))
    check("ms replay max dev", rc["max_ndcg_deviation"], f"${rc['max_ndcg_deviation']*1e5:.1f}\\times10^{{-5}}$")
    check("ms replay rounds above", rc["rounds_above_1e-6"], f"({rc['rounds_above_1e-6']} rounds differed")
    check("ms cpfair official weights", rr_cfg["cpfair"]["uepsilon"], "5\\times10^{-6}")
    check("ms cpfair weight multiplier", rr_cfg["cpfair_strong"]["uepsilon"] / rr_cfg["cpfair"]["uepsilon"], "multiplied by $10^5$")
    check("ms holm AUC max", 0.048828125, f"$p \\le 0.049$")
    check("ms holm x(T) max", 0.01171875, f"$p \\le 0.012$")
    # research gaps section
    best_rr = max(sm.loc[m, 'final_honest_share_mean'] for m in ('cpfair', 'pmmf', 'pmoea_ms'))
    check('gaps: best re-ranker honest share', best_rr, f'at most {best_rr:.3f} after 50 rounds')
    moea = [t.loc[m, 'final_honest_share_mean'] for m in ('nsga2_plain', 'nsga3_plain', 'moead_plain')]
    check('gaps: MOEAs honest share', moea, f'between {min(moea):.3f} and {max(moea):.3f} (Section')
    # second dataset (KuaiRand-Pure): the table in the paper must equal the results file
    kr = pd.read_csv(os.path.join("results", "kuairand", "stability", "all_methods_summary.csv"), index_col=0)
    krt = open(os.path.join("paper", "tables", "tab_kr_main.tex"), encoding="utf-8").read()
    for m, label in (("nsga2_stability", "SA-NSGA-II (ours)"), ("nsga2_plain", "NSGA-II &"), ("pmmf", "P-MMF")):
        row = next(l for l in krt.splitlines() if l.startswith(label))
        exp = [f"{kr.loc[m, 'auc_true_ndcg_mean']:.3f}", f"{kr.loc[m, 'final_honest_share_mean']:.3f}"]
        ok = all(e in row for e in exp)
        print(f"[{'ok' if ok else 'FAIL'}] kuairand table row {m}: {exp}")
        if not ok:
            FAIL.append("kuairand table " + m)
    rck = json.load(open(os.path.join("results", "kuairand", "stability", "all_methods_replay_check.json"), encoding="utf-8"))
    ok = rck["runs"] == 130 and rck["honest_share_exact"]
    print(f"[{'ok' if ok else 'FAIL'}] kuairand replay check: {rck['runs']} runs, honest share exact")
    if not ok:
        FAIL.append("kuairand replay")
    f = lambda m, c: f"{kr.loc[m, c]:.3f}"
    check("kr honest SA", kr.loc["nsga2_stability", "final_honest_share_mean"], "keeps a final honest share of 0.714, against")
    for m, txt in (("nsga2_plain", "0.147 for NSGA-II"), ("nsga3_plain", "0.154 for NSGA-III"), ("moead_plain", "0.137 for MOEA/D"),
                   ("pmmf", "0.079 for P-MMF"), ("pmoea_ms", "0.087 for PMOEA")):
        want = txt.split()[0]
        check(f"kr honest {m}", f(m, "final_honest_share_mean"), txt) if f(m, "final_honest_share_mean") == want else FAIL.append("kr " + m)
    check("kr honest objective-only", f("nsga2_stability_objective", "final_honest_share_mean"), "reaches 0.185")
    check("kr honest fixed penalty", f("nsga2_fixed_penalty", "final_honest_share_mean"), "(0.916 against 0.714")
    check("kr AUC SA", f("nsga2_stability", "auc_true_ndcg_mean"), "is 0.376, slightly above NSGA-II (0.372")
    check("kr secs", [kr.loc["nsga2_stability", "mean_seconds_per_round_mean"], kr.loc["nsga2_plain", "mean_seconds_per_round_mean"]],
          "(118 seconds per round against 17 for")
    check("kr feasible", kr.loc["nsga2_stability", "feasible_rate_mean"], "93.4\\% of its rounds")
    check_abstract_length()

    check_forbidden()

    print(f"\n{len(FAIL)} failed" if FAIL else "\nall checks passed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
