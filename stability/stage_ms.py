"""Stage the multi-stakeholder comparison for the paper WITHOUT touching paper/.

    python -m stability.stage_ms

Reads results/kuairec/stability/ms_*.csv (made by stability.compare_ms) and writes, into
paper_pending/:
    tables/tab_ms_outcomes.tex, tab_ms_stakeholders.tex, tab_ms_significance.tex
    rq6_draft.tex                  the RQ6 results subsection, every number taken from the files
    fact_check_additions.py.txt    the fact_check.py lines that verify every number in the draft

Each claim in the draft is asserted against the data first, so the script stops instead of
writing text that the numbers no longer support.
"""
import os

import numpy as np
import pandas as pd

from . import make_paper_assets as mpa

RES = mpa.RES
OUT = "paper_pending"
OURS = "nsga2_stability"


def main():
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    mpa.TAB = os.path.join(OUT, "tables")          # stage the tables here, not in paper/tables
    mpa.ms_assets()

    per = pd.read_csv(os.path.join(RES, "ms_per_seed.csv"))
    sm = pd.read_csv(os.path.join(RES, "ms_summary.csv"), index_col=0)
    sig = pd.read_csv(os.path.join(RES, "ms_significance.csv"))
    checks = []

    def N(method, col, d=3, stat="mean"):
        v = sm.loc[method, f"{col}_{stat}"]
        s = f"{v:.{d}f}"
        checks.append(f'check("ms {method} {col} {stat}", sm.loc["{method}", "{col}_{stat}"], '
                      f'f"{{sm.loc[\'{method}\', \'{col}_{stat}\']:.{d}f}}")')
        return s

    def seeds_better(col, other, higher=True):
        a = per[per.method == OURS].set_index("seed")[col]
        b = per[per.method == other].set_index("seed")[col]
        return int(((a > b) if higher else (a < b)).sum())

    def pmax(col, others):
        r = sig[(sig.metric == col) & (sig.baseline.isin(others))]
        return float(r.p_holm.max())

    others = [m for m in mpa.MS_ORDER if m != OURS]
    mean = lambda m, c: sm.loc[m, f"{c}_mean"]

    # ---- claims that the text below relies on (the script stops if any fails) -------------------
    for o in others:
        assert seeds_better("final_honest_share", o) == 10, f"ours not above {o} on honest share in all seeds"
    auc_seeds = {o: seeds_better("auc_true_ndcg", o) for o in others}
    assert auc_seeds["pmmf"] == 10
    auc_min_other = min(v for o, v in auc_seeds.items() if o != "pmmf")
    assert auc_min_other == 9, f"AUC seed counts changed: {auc_seeds}"   # text says 9 of 10
    for c, higher in (("auc_true_ndcg", True), ("final_honest_share", True), ("p10_user_true_ndcg", True),
                      ("user_ndcg_gini", False)):
        best = max(others, key=lambda m: mean(m, c)) if higher else min(others, key=lambda m: mean(m, c))
        assert (mean(OURS, c) > mean(best, c)) if higher else (mean(OURS, c) < mean(best, c)), f"ours not best on {c}"
    assert max(others, key=lambda m: mean(m, "quality_exposure_corr")) == "cpfair_strong"
    assert mean("cpfair_strong", "quality_exposure_corr") > mean(OURS, "quality_exposure_corr")
    assert min(others, key=lambda m: mean(m, "quality_exposure_corr")) == "pmmf"
    assert min(others, key=lambda m: mean(m, "cheater_exposure_share")) == "pmmf"
    assert mean(OURS, "cheater_exposure_share") < mean("pmmf", "cheater_exposure_share")
    for c, higher in (("provider_exposure_entropy", True), ("mean_coverage", True), ("mean_gini", False),
                      ("top10pct_provider_share", False)):
        best = max(others, key=lambda m: mean(m, c)) if higher else min(others, key=lambda m: mean(m, c))
        assert best == "pmmf", f"P-MMF not best on {c}"
    for o in ("nsga2_plain", "pmoea_ms", "cpfair_strong", "pmmf"):      # where we are behind on spread
        assert mean(OURS, "provider_exposure_entropy") < mean(o, "provider_exposure_entropy")
        assert mean(OURS, "top10pct_provider_share") > mean(o, "top10pct_provider_share")
    for c in per.columns:       # CPFair at its official weights returned the relevance-only lists
        if c in ("method", "seed"):
            continue
        a = per[per.method == "cpfair"].sort_values("seed")[c].to_numpy(dtype=float)
        b = per[per.method == "relevance_only"].sort_values("seed")[c].to_numpy(dtype=float)
        if c in ("mean_seconds_per_round", "total_minutes") or per[c].dtype == object:
            continue                                  # run time differs; not a result
        if np.isnan(a).all() or np.isnan(b).all():
            continue                                  # e.g. policy weights, undefined for a re-ranker
        assert np.nanmax(np.abs(a - b)) < 1e-3, f"CPFair differs from relevance-only on {c}"   # text: within 0.001
    assert max(others, key=lambda m: mean(m, "auc_true_ndcg")) == "cpfair_strong"   # "the best re-ranker"
    assert mean("cpfair_strong", "mean_coverage") > mean("cpfair", "mean_coverage")
    assert mean("cpfair_strong", "cheater_exposure_share") < mean("cpfair", "cheater_exposure_share")
    assert mean("cpfair_strong", "auc_true_ndcg") > mean("nsga2_plain", "auc_true_ndcg")
    assert mean("cpfair_strong", "final_honest_share") < 0.05
    assert mean("pmmf", "final_honest_share") < mean(OURS, "final_honest_share")

    holm_auc, holm_x = pmax("auc_true_ndcg", others), pmax("final_honest_share", others)
    secs = lambda m: mean(m, "mean_seconds_per_round")

    tex = rf"""% RQ6 draft (staged, not yet in main.tex). Every number comes from results/kuairec/stability/ms_*.csv.
\subsection{{RQ6: How does SA-NSGA-II compare with multi-stakeholder re-rankers?}}
\label{{sec:rq6}}

We compare SA-NSGA-II with CPFair, P-MMF and PMOEA, which take the interests of several stakeholders
into account but don't model that providers can cheat (Section~\ref{{sec:setup}}). Plain NSGA-II
and the relevance-only policy are the reference methods, and CPFair is also run with its fairness
weights multiplied by $10^5$, because at its official weights it behaves like the relevance-only
policy (Table~\ref{{tab:ms_outcomes}}). All methods use the default parameters, the same 10 seeds and the same
strategic providers as RQ1--RQ4, and none of the re-rankers uses the detector. The Holm correction
is over the six baselines of this table.

\begin{{table}}[t]
\centering
\caption{{User quality and provider honesty against multi-stakeholder re-rankers (mean $\pm$ sd over
10 seeds). Best value in bold.}}
\label{{tab:ms_outcomes}}
\small
\input{{tables/tab_ms_outcomes.tex}}
\end{{table}}

\textbf{{User quality and honesty.}} SA-NSGA-II has the highest long-run true utility
(AUC$_{{\text{{TU}}}}$ {N(OURS, 'auc_true_ndcg')}, against {N('cpfair_strong', 'auc_true_ndcg')} for
the best re-ranker) and the highest final honest share ({N(OURS, 'final_honest_share')}). The honest
share is higher in all 10 seeds against every baseline (Holm $p \le {holm_x:.3f}$). The utility is
higher in all 10 seeds against P-MMF and in {auc_min_other} of 10 seeds against each of the other
baselines (Holm $p \le {holm_auc:.3f}$, Table~\ref{{tab:ms_significance}}). The re-rankers don't stop the collapse
of honesty: the final honest share is {N('pmoea_ms', 'final_honest_share')} for PMOEA,
{N('cpfair_strong', 'final_honest_share')} for CPFair with strong weights and
{N('pmmf', 'final_honest_share')} for P-MMF, and CPFair at its official weights gives the same
{N('cpfair', 'final_honest_share')} as the relevance-only policy. SA-NSGA-II also gives the cheaters
the smallest share of the exposure ({N(OURS, 'cheater_exposure_share')}, against
{N('pmmf', 'cheater_exposure_share')} for P-MMF, the next smallest), and the highest P10 user NDCG
({N(OURS, 'p10_user_true_ndcg')}).

\textbf{{P-MMF.}} P-MMF is the best method for the provider side. It reaches full coverage
({N('pmmf', 'mean_coverage')}), the highest exposure entropy ({N('pmmf', 'provider_exposure_entropy')})
and the lowest share of exposure at the top 10\% of providers ({N('pmmf', 'top10pct_provider_share')},
against {N(OURS, 'top10pct_provider_share')} for SA-NSGA-II). It pays for this on the user side: its
AUC$_{{\text{{TU}}}}$ is {N('pmmf', 'auc_true_ndcg')}, and the 10th percentile user NDCG is
{N('pmmf', 'p10_user_true_ndcg')}, against {N(OURS, 'p10_user_true_ndcg')}. Even exposure doesn't make
honesty pay either (final honest share {N('pmmf', 'final_honest_share')}), and its exposure is the
least related to the quality of the providers (correlation {N('pmmf', 'quality_exposure_corr')}, against
{N(OURS, 'quality_exposure_corr')} for SA-NSGA-II).

\textbf{{CPFair and PMOEA.}} With its official weights CPFair is the relevance-only policy in
practice: in every seed it is within 0.001 of it on every quality and exposure metric of
Table~\ref{{tab:ms_outcomes}} and Table~\ref{{tab:ms_stakeholders}} (only the run time differs). With
weights $10^5$ times larger it spreads the exposure more (coverage {N('cpfair_strong', 'mean_coverage')}
against {N('cpfair', 'mean_coverage')}), which raises AUC$_{{\text{{TU}}}}$ to
{N('cpfair_strong', 'auc_true_ndcg')} and lowers the cheater exposure share to
{N('cpfair_strong', 'cheater_exposure_share')}, and it has the highest correlation between a provider's
exposure and its quality ({N('cpfair_strong', 'quality_exposure_corr')}, against
{N(OURS, 'quality_exposure_corr')} for SA-NSGA-II), but honesty still collapses. PMOEA behaves like plain
NSGA-II with a slightly lower utility ({N('pmoea_ms', 'auc_true_ndcg')} against
{N('nsga2_plain', 'auc_true_ndcg')}).

\begin{{table}}[t]
\centering
\caption{{Provider-side and user-side fairness metrics (mean over 10 seeds). Best value in bold.}}
\label{{tab:ms_stakeholders}}
\small
\input{{tables/tab_ms_stakeholders.tex}}
\end{{table}}

\begin{{table}}[t]
\centering
\caption{{SA-NSGA-II against each baseline: mean difference $\Delta$ (SA-NSGA-II minus baseline) and
Holm-corrected $p$ of a paired Wilcoxon test over 10 seeds.}}
\label{{tab:ms_significance}}
\small
\input{{tables/tab_ms_significance.tex}}
\end{{table}}

\textbf{{Where SA-NSGA-II is behind.}} SA-NSGA-II doesn't spread exposure as evenly as the methods
that are designed to. Its exposure entropy ({N(OURS, 'provider_exposure_entropy')}) is lower than that of plain
NSGA-II ({N('nsga2_plain', 'provider_exposure_entropy')}), PMOEA ({N('pmoea_ms', 'provider_exposure_entropy')}),
CPFair with strong weights ({N('cpfair_strong', 'provider_exposure_entropy')}) and P-MMF, and the top 10\%
of providers receive more of the exposure ({N(OURS, 'top10pct_provider_share')} against
{N('nsga2_plain', 'top10pct_provider_share')} for NSGA-II). A possible reason, which we did not test, is
that the stability constraint restricts the search to policies that make honesty pay. SA-NSGA-II is also the
slowest method, with {secs(OURS):.1f} seconds per round against {secs('nsga2_plain'):.1f} for NSGA-II,
{secs('pmoea_ms'):.1f} for PMOEA and under {np.ceil(max(secs('cpfair'), secs('cpfair_strong'), secs('pmmf'))):.0f}
for CPFair and P-MMF.
"""
    with open(os.path.join(OUT, "rq6_draft.tex"), "w", encoding="utf-8") as fh:
        fh.write(tex)

    # ---- the other staged paragraphs (B3 methods, B4 limitations, B5 replay note) ----------------
    import json
    import yaml
    with open("configs/stability.yaml", encoding="utf-8") as fh:
        rr = yaml.safe_load(fh)["rerankers"]
    with open(os.path.join(RES, "ms_replay_check.json"), encoding="utf-8") as fh:
        rc = json.load(fh)

    def sci(x):                                    # 5e-06 -> 5\times10^{-6}
        m, e = f"{x:.0e}".split("e")
        return f"{int(m)}\\times10^{{{int(e)}}}"

    ratio = rr["cpfair_strong"]["uepsilon"] / rr["cpfair"]["uepsilon"]
    assert abs(ratio - 1e5) < 1 and abs(rr["cpfair_strong"]["iepsilon"] / rr["cpfair"]["iepsilon"] - 1e5) < 1
    other = rf"""% ---- B3: add to "Methods compared", after the re-ranker paragraph ------------------------------
CPFair is run twice: with its official fairness weights (${sci(rr['cpfair']['uepsilon'])}$ for the user
groups and ${sci(rr['cpfair']['iepsilon'])}$ for the item groups), and with both weights multiplied by
$10^5$. The second run is a sensitivity check with a single multiplier that we did not tune. We added
it because at the official weights CPFair behaves like the relevance-only policy (Section~\ref{{sec:rq6}}).

% ---- B4: add to "Discussion and Limitations" ----------------------------------------------------------
The comparison with multi-stakeholder re-rankers (RQ6) has limits. None of the re-rankers uses the
detector, because none of them was designed to, and a variant of each that penalises flagged providers
would be a closer comparison, which we did not run. PMOEA is our reimplementation from the paper, with a
smaller budget than the paper's, and the provider-exposure objective is our addition. The CPFair result
with larger weights uses one multiplier that we did not tune, so it shows that the method can be moved,
not its best setting. SA-NSGA-II spreads exposure less evenly than P-MMF, plain NSGA-II, PMOEA and
CPFair with larger weights, and it is the slowest method.

% ---- B5: add to the end of "Evaluation metrics" (replay note) --------------------------------------------
The re-rankers were run on a predictor re-trained for this comparison, which may differ from the one
behind the other runs at the level of rounding. To compute the new metrics for SA-NSGA-II, NSGA-II and the
relevance-only policy, we replayed their logged policies on it. Over {rc['replayed_rounds']:,} replayed rounds the
honest share was reproduced exactly, and the true NDCG differed from the logged value by at most
${rc['max_ndcg_deviation']*1e5:.1f}\times10^{{-5}}$ ({rc['rounds_above_1e-6']} rounds differed by more than $10^{{-6}}$), because two
near-tied videos of one provider can swap places.
"""
    other = other.replace(f"{rc['replayed_rounds']:,}", f"{rc['replayed_rounds']:,}".replace(",", "{,}"))
    with open(os.path.join(OUT, "other_text_additions.tex"), "w", encoding="utf-8") as fh:
        fh.write(other)
    checks += [
        "rc = json.load(open(os.path.join(RES, 'ms_replay_check.json'), encoding='utf-8'))",
        'check("ms replay rounds", rc["replayed_rounds"], f"{rc[\'replayed_rounds\']:,}".replace(",", "{,}"))',
        'check("ms replay max dev", rc["max_ndcg_deviation"], f"${rc[\'max_ndcg_deviation\']*1e5:.1f}\\\\times10^{{-5}}$")',
        'check("ms replay rounds above", rc["rounds_above_1e-6"], f"({rc[\'rounds_above_1e-6\']} rounds differed")',
        'check("ms cpfair official weights", rr_cfg["cpfair"]["uepsilon"], "5\\\\times10^{-6}")',
        'check("ms cpfair weight multiplier", rr_cfg["cpfair_strong"]["uepsilon"] / rr_cfg["cpfair"]["uepsilon"], "multiplied by $10^5$")',
    ]

    checks += [
        f'check("ms holm AUC max", {holm_auc}, f"$p \\\\le {holm_auc:.3f}$")',
        f'check("ms holm x(T) max", {holm_x}, f"$p \\\\le {holm_x:.3f}$")',
    ]
    header = ("# Add these to paper/fact_check.py (inside main(), after the other checks) when RQ6 is applied.\n"
              "# They need:  sm = pd.read_csv(os.path.join(RES, 'ms_summary.csv'), index_col=0)\n"
              "#             rr_cfg = yaml.safe_load(open('configs/stability.yaml'))['rerankers']   (import yaml)\n"
              "# and the text of rq6_draft.tex and other_text_additions.tex must be in main.tex.\n")
    with open(os.path.join(OUT, "fact_check_additions.py.txt"), "w", encoding="utf-8") as fh:
        fh.write(header + "\n".join(dict.fromkeys(checks)) + "\n")
    print(f"staged: {OUT}/rq6_draft.tex, 3 tables, {len(set(checks))} fact-check lines")


if __name__ == "__main__":
    main()
