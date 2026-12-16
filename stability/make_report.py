"""Build the explanatory PDF for the stability-aware recommender.

    python -m stability.make_report

Reads results/kuairec/stability/*.csv and figures, draws two explanatory figures, and lays the
document out as A4 pages with PyMuPDF (Story API). Output:
results/kuairec/stability/Stability_Aware_Recommendation_Explained.pdf
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pymupdf  # noqa: E402

from . import theory  # noqa: E402

RES = os.path.join("results", "kuairec", "stability")
FIG = os.path.join(RES, "figures")
ASSETS = os.path.join(RES, "report_assets")
OUT = os.path.join(RES, "Stability_Aware_Recommendation_Explained.pdf")

LABEL = {
    "nsga2_stability": "Stability-aware NSGA-II (ours)",
    "nsga2_fixed_penalty": "NSGA-II + fixed penalty",
    "weighted_sum": "Weighted sum",
    "moead_plain": "MOEA/D",
    "nsga3_plain": "NSGA-III",
    "nsga2_plain": "Plain NSGA-II",
    "relevance_only": "Relevance only",
    "nsga2_stability_objective": "Stability as 4th objective",
    "oracle": "Oracle (sees true quality)",
}
ORDER = ["nsga2_stability", "nsga2_fixed_penalty", "weighted_sum", "moead_plain", "nsga3_plain",
         "nsga2_plain", "relevance_only", "nsga2_stability_objective", "oracle"]


# ---------------------------------------------------------------------------
# Explanatory figures
# ---------------------------------------------------------------------------

def figure_worked_example(path):
    """Plan 4.4: discrete replicator update, 20 rounds, with and without a penalty."""
    rounds = np.arange(21)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for label, pi_c, color in (("No penalty: cheaters earn 1.0", 1.0, "#c0392b"),
                               ("Penalty: cheaters earn 0.7", 0.7, "#1e8449")):
        x = [0.5]
        for _ in rounds[1:]:
            xt = x[-1]
            x.append(xt * 0.8 / (xt * 0.8 + (1 - xt) * pi_c))
        ax.plot(rounds, x, marker="o", ms=3.5, lw=2.2, color=color, label=label)
    ax.axhline(0.5, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("Round")
    ax.set_ylabel("Honest share x")
    ax.set_title("Honest providers earn 0.8 (exposure 1.0 minus effort 0.2)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def figure_min_penalty(path):
    """Proposition 2: P* against detector quality, for several kappa (cheating gain)."""
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    gaps = np.linspace(0.02, 0.9, 200)
    f = 0.1
    for kappa, color in ((0.0, "#1f4e9c"), (0.2, "#2e86c1"), (0.5, "#85c1e9")):
        P = [theory.min_penalty(f + g, f, kappa, 0.2) for g in gaps]
        ax.plot(gaps, np.clip(P, 0, 2), lw=2.2, color=color, label=f"kappa = {kappa}")
    ax.axhline(1.0, color="black", lw=1, ls="--")
    ax.text(0.62, 1.04, "P = 1: the strongest possible penalty", fontsize=8)
    ax.set_xlabel("Detector quality  a - f")
    ax.set_ylabel("Minimum penalty P*")
    ax.set_title("Honesty is an ESS only above P* (c_hat = 0.2, f = 0.1)")
    ax.set_ylim(0, 2)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def figure_auc_bars(table, path):
    """Mean true NDCG over the 50 rounds and final honest share, per method."""
    methods = [m for m in ORDER if m in table.index and m != "oracle"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
    for ax, col, err, title in ((axes[0], "auc_true_ndcg_mean", "auc_true_ndcg_std",
                                 "Long-run true NDCG@10 (AUC)"),
                                (axes[1], "final_honest_share_mean", "final_honest_share_std",
                                 "Final honest share x(50)")):
        vals = table.loc[methods, col]
        errs = table.loc[methods, err]
        colors = ["#c0392b" if m == "nsga2_stability" else "#7f8c8d" for m in methods]
        ax.barh([LABEL[m] for m in methods], vals, xerr=errs, color=colors, capsize=3)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
        for y, v in enumerate(vals):
            ax.text(v, y, f"  {v:.3f}", va="center", fontsize=7)
        if col.startswith("auc"):
            ax.set_xlim(0.65, 0.84)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------------------
# HTML content
# ---------------------------------------------------------------------------

CSS = """
@font-face { font-family: Body; src: url(arial.ttf); }
@font-face { font-family: Body; src: url(arialbd.ttf); font-weight: bold; }
@font-face { font-family: Body; src: url(ariali.ttf); font-style: italic; }
@font-face { font-family: Body; src: url(arialbi.ttf); font-weight: bold; font-style: italic; }
* { font-family: Body; }
body { font-size: 10pt; line-height: 1.38; color: #1b1b1b; }
h1 { font-size: 21pt; color: #12355b; margin: 0 0 4pt 0; line-height: 1.15; }
h2 { font-size: 14.5pt; color: #12355b; margin: 16pt 0 5pt 0; border-bottom: 1px solid #12355b; }
h3 { font-size: 11.5pt; color: #1f4e79; margin: 10pt 0 3pt 0; }
p { margin: 0 0 6pt 0; text-align: justify; }
.subtitle { font-size: 12pt; color: #444444; margin-bottom: 10pt; }
.meta { font-size: 9pt; color: #555555; }
.eq { margin: 5pt 0 7pt 22pt; font-size: 10.5pt; color: #0b2545; }
.box { border: 1px solid #9fb6cd; background-color: #eef4fa; padding: 6pt 8pt; margin: 6pt 0 8pt 0; }
.warn { border: 1px solid #d4a017; background-color: #fff8e1; padding: 6pt 8pt; margin: 6pt 0 8pt 0; }
.good { border: 1px solid #58a55c; background-color: #edf7ed; padding: 6pt 8pt; margin: 6pt 0 8pt 0; }
table { border-collapse: collapse; margin: 4pt 0 8pt 0; width: 100%; }
th { color: #12355b; font-size: 8.5pt; padding: 3pt 4pt; text-align: left; border-bottom: 2px solid #12355b; }
td { font-size: 8.5pt; padding: 2.5pt 4pt; border-bottom: 1px solid #d0d7de; }
tr.ours td { color: #b03a2e; font-weight: bold; }
.caption { font-size: 8.5pt; color: #555555; margin: 2pt 0 10pt 0; text-align: center; }
ul, ol { margin: 0 0 6pt 0; }
li { margin-bottom: 2pt; }
.small { font-size: 8.5pt; color: #444444; }
"""


def fmt(v, d=3):
    return "inf" if v == np.inf else f"{v:.{d}f}"


def build_html(table, sig, static, heat):
    t = table
    ours = t.loc["nsga2_stability"]
    plain = t.loc["nsga2_plain"]
    fixed = t.loc["nsga2_fixed_penalty"]

    def sig_p(baseline, metric):
        row = sig[(sig.baseline == baseline) & (sig.metric == metric)]
        return float(row.p_holm.iloc[0]) if len(row) else float("nan")

    # results table rows
    rows = []
    for m in ORDER:
        if m not in t.index:
            continue
        r = t.loc[m]
        cls = ' class="ours"' if m == "nsga2_stability" else ""
        rows.append(
            f"<tr{cls}><td>{LABEL[m]}</td><td>{r.auc_true_ndcg_mean:.3f} ± {r.auc_true_ndcg_std:.3f}</td>"
            f"<td>{r.final_honest_share_mean:.3f} ± {r.final_honest_share_std:.3f}</td>"
            f"<td>{r.final_true_ndcg_mean:.3f}</td><td>{r.round0_true_ndcg_mean:.3f}</td>"
            f"<td>{r.mean_gini_mean:.3f}</td><td>{r.mean_coverage_mean:.3f}</td>"
            f"<td>{r.observed_minus_true_mean:+.3f}</td><td>{r.mean_seconds_per_round_mean:.0f}</td></tr>")
    results_rows = "\n".join(rows)

    sig_rows = []
    for b in ["nsga2_plain", "nsga3_plain", "moead_plain", "relevance_only", "weighted_sum",
              "nsga2_fixed_penalty", "nsga2_stability_objective"]:
        a = sig[(sig.baseline == b) & (sig.metric == "auc_true_ndcg")].iloc[0]
        h = sig[(sig.baseline == b) & (sig.metric == "final_honest_share")].iloc[0]
        verdict_a = "yes" if a.p_holm < 0.05 else "no"
        verdict_h = "yes" if h.p_holm < 0.05 else "no"
        sig_rows.append(
            f"<tr><td>{LABEL[b]}</td><td>{a.mean_diff:+.3f}</td><td>{a.p_holm:.3f}</td><td>{verdict_a}</td>"
            f"<td>{h.mean_diff:+.3f}</td><td>{h.p_holm:.3f}</td><td>{verdict_h}</td></tr>")
    sig_rows = "\n".join(sig_rows)

    st = static.groupby("method").agg(hv=("hypervolume", "mean"), front=("front_size", "mean"),
                                      feas=("feasible", "sum"), secs=("seconds", "mean"))
    pred = heat.predicted_margin > 0
    simu = heat.final_honest_share > 0.5
    agree = float((pred == simu).mean())
    n_pred = int(pred.sum())
    n_both = int((pred & simu).sum())
    kappa = float(heat.kappa.mean())
    low_gap = heat[heat.a_minus_f <= 0.2].final_honest_share.max()

    return f"""
<h1>Stability-Aware Multi-Stakeholder Recommendation</h1>
<p class="subtitle">How evolutionary game theory keeps cheating providers from taking over a recommender system,
the mathematics behind it, how it is evaluated, and what the experiments on KuaiRec show</p>
<p class="meta">Dataset: KuaiRec small matrix (1,411 users × 3,327 videos, 2,031 providers) · 9 methods × 10 seeds × 50 rounds ·
Implementation: <i>stability/</i> package, configuration <i>configs/stability.yaml</i></p>

<div class="box"><b>In one paragraph.</b> A recommender that balances users, providers and the platform is usually
optimised once, on a fixed snapshot of data. Real providers react: if clickbait earns more exposure than honest effort,
clickbait spreads and the "optimal" recommender slowly decays. We model providers as a population that copies whatever
strategy pays (evolutionary game theory), derive when honesty is an <b>evolutionarily stable strategy</b>, and
build that condition into NSGA-II as a constraint, so the optimiser only deploys ranking rules under which cheating does
not pay. Over 50 simulated rounds the method keeps <b>{ours.final_honest_share_mean:.0%}</b> of strategic providers
honest, against <b>{plain.final_honest_share_mean:.0%}</b> for plain NSGA-II, and gives the best long-run true quality
of all non-oracle methods (true NDCG {ours.auc_true_ndcg_mean:.3f} vs {plain.auc_true_ndcg_mean:.3f}). It is <b>not</b>
yet better than a simple fixed penalty on flagged providers; Section 9 explains why and what would settle it.</div>

<h2>1. The problem: optimisers that reward cheating</h2>
<p>A multi-stakeholder recommender serves three parties at once: <b>users</b> want relevant items, <b>providers</b>
(here, video authors) want exposure, and the <b>platform</b> wants a healthy catalogue. Multi-objective evolutionary
algorithms (MOEAs) such as NSGA-II, NSGA-III and MOEA/D search for ranking rules that trade these goals off, and return a
Pareto front of non-dominated rules.</p>
<p>The weakness is that they optimise a <b>frozen snapshot</b>. Providers are not frozen. They watch what the recommender
rewards and adapt. Clickbait thumbnails, fake engagement and keyword stuffing all raise a video's <i>predicted</i>
relevance while lowering the quality users actually experience. If the recommender rewards those tricks, they spread.</p>
<div class="box"><b>Analogy.</b> A teacher grades essays by length. At first long essays happen to be good ones. Students
notice and pad their essays, so the rule now rewards the wrong thing. The recommender is the teacher and the providers are
the students. A fix that only looks at today's essays cannot see this coming; a fix that asks "will this rule make padding
pay?" can.</div>
<p>The platform never sees true quality directly. It only sees <i>observed</i> scores, which cheaters have inflated.
So an optimiser can look excellent on the numbers it measures while the real experience gets worse every round. This gap
is the core of the problem and one of the things we measure.</p>

<h2>2. Why traditional methods fail</h2>
<p>Plain NSGA-II optimises observed user utility. A cheater's items have high observed scores, so removing or penalising
them costs observed utility. The high-utility end of the Pareto front is therefore filled with <b>low-penalty</b> rules.
Under low penalties cheating earns more than honesty, cheaters spread, and true quality falls even though observed utility
looks fine. In our runs this is exactly what happened: plain NSGA-II, NSGA-III and MOEA/D all drove the honest share from
0.51 to about 0.02–0.03 within 50 rounds (hypothesis H1, confirmed).</p>
<p>Three things are missing from the traditional approach, and each is supplied by game theory:</p>
<ol>
<li><b>A model of provider behaviour</b>: who cheats, and why they switch (Section 4).</li>
<li><b>A stability test</b>: given a ranking rule, does honesty survive or does cheating invade (Section 5)?</li>
<li><b>A way to enforce it during optimisation</b>, not after the fact (Section 6).</li>
</ol>

<h2>3. The system model</h2>
<h3>3.1 Entities</h3>
<p>Users U (m = |U|), items I, and providers P (N = |P|); item i belongs to provider o(i). A fraction ρ of the eligible
providers are <b>strategic</b>: each round t they choose Honest (H) or Cheat (C). Write z<sub>j</sub>(t) = 1 if provider
j cheats. All other providers are always honest. The main state variable is the honest share</p>
<p class="eq">x(t) = (1 / N<sub>s</sub>) · Σ<sub>j ∈ strategic</sub> (1 − z<sub>j</sub>(t))</p>

<h3>3.2 Two scores for every user–item pair</h3>
<p>True quality r<sub>ui</sub> ∈ [0, 1] is what the user experiences; on KuaiRec it is min(watch_ratio, 2) / 2, known for
almost every pair because the small matrix is 99.6% observed. Predicted relevance ŝ<sub>ui</sub> comes from a matrix
factorisation trained on the separate big matrix. Cheating changes both:</p>
<p class="eq">s̃<sub>ui</sub> = ŝ<sub>ui</sub> + δ · z<sub>o(i)</sub><br/>r̃<sub>ui</sub> = r<sub>ui</sub> − q · z<sub>o(i)</sub></p>
<p>δ &gt; 0 is the boost that fools the recommender, q &gt; 0 is the quality drop users feel. The platform sees only s̃;
users experience only r̃.</p>

<h3>3.3 An imperfect cheat detector</h3>
<p>Each round every provider gets a flag φ<sub>j</sub> ∈ {{0, 1}}: P(φ = 1 | cheat) = a (catch rate) and
P(φ = 1 | honest) = f (false-flag rate), with 0 ≤ f &lt; a ≤ 1. Defaults: a = 0.8, f = 0.1.</p>

<h3>3.4 The ranking policy</h3>
<p>A policy is three weights w = (w<sub>1</sub>, w<sub>2</sub>, w<sub>3</sub>) ∈ [0, 1]<super>3</super>. Every user–item
pair gets</p>
<p class="eq">score<sub>ui</sub> = w<sub>1</sub> · norm<sub>u</sub>(s̃<sub>ui</sub>) + w<sub>2</sub> · b<sub>o(i)</sub> − w<sub>3</sub> · φ<sub>o(i)</sub></p>
<p>norm<sub>u</sub> is min–max normalisation over the user's items, b<sub>j</sub> = 1 − E<sub>j</sub>(t−1) / max<sub>k</sub> E<sub>k</sub>(t−1)
is a fairness boost for providers that got little exposure last round, and w<sub>3</sub> is the <b>penalty</b> on flagged
providers. Each user receives the top K = 10 items. Searching three weights instead of whole rankings keeps NSGA-II fast.</p>

<h3>3.5 Exposure</h3>
<p>A provider's exposure counts the slots its items fill, discounted by position (θ<sub>k</sub> = 1 / log<sub>2</sub>(k + 1)),
and is normalised to average 1 across providers:</p>
<p class="eq">e<sub>j</sub> = Σ<sub>u</sub> Σ<sub>k=1..K</sub> θ<sub>k</sub> · 1[o(L<sub>u</sub>[k]) = j]<br/>E<sub>j</sub> = N · e<sub>j</sub> / Σ<sub>l</sub> e<sub>l</sub></p>

<h2>4. The evolutionary game</h2>
<p>This is <b>evolutionary</b> game theory, not classical rational-player game theory. Providers do not solve for an
equilibrium; they copy strategies that are doing well. Five ideas are used: a <i>population</i> of providers,
<i>strategies</i> H and C, a <i>payoff</i> for each, <i>replicator dynamics</i> (strategies that earn more than average
spread), and the <i>evolutionarily stable strategy</i> (ESS), a strategy that a small group of deviators cannot invade.</p>

<h3>4.1 Payoffs</h3>
<p>With v the value of one unit of exposure and c the cost of honest effort per round,</p>
<p class="eq">Π<sub>j</sub>(t) = v · E<sub>j</sub>(t) − c · (1 − z<sub>j</sub>(t))</p>
<p>Honest providers pay c; cheaters pay nothing but are flagged more often. Everything depends on the payoff advantage of
honesty, the difference between the average honest and average cheating payoff:</p>
<p class="eq">Δ(t) = Π<sub>H</sub>(t) − Π<sub>C</sub>(t)<br/><span class="small">(Π<sub>H</sub>, Π<sub>C</sub>: average payoffs of honest and of cheating strategic providers)</span></p>

<h3>4.2 Replicator dynamics</h3>
<p>In continuous time the honest share follows the replicator equation; in discrete rounds (with background fitness B &gt; 0
so fitness stays positive) it is a share-weighted update:</p>
<p class="eq">dx/dt = x (1 − x) Δ(x)<br/>x<sub>t+1</sub> = x<sub>t</sub> (Π<sub>H</sub> + B) / [ x<sub>t</sub> (Π<sub>H</sub> + B) + (1 − x<sub>t</sub>) (Π<sub>C</sub> + B) ]</p>
<p>If Δ &gt; 0 honesty grows, if Δ &lt; 0 it shrinks; the factor x(1 − x) slows change near all-honest and all-cheat.</p>

<h3>4.3 Imitation dynamics (what the simulation actually runs)</h3>
<p>With real data every provider earns its own payoff, so the simulation updates providers one by one. Each round a
strategic provider j reconsiders with probability η = 0.2. It picks a random strategic provider k and copies k's strategy
with the Fermi probability</p>
<p class="eq">P(j adopts k's strategy) = 1 / (1 + exp(−β (Π<sub>k</sub> − Π<sub>j</sub>)))</p>
<p>β = 5 is the selection intensity: large β means providers copy almost only better earners. For large populations this
rule approximates the replicator equation (Traulsen, Claussen &amp; Hauert, 2005), so the analysis of Section 5 applies to
the simulation.</p>

<h3>4.4 Worked example</h3>
<p>Start 50/50, effort cost 0.2, exposure 1.0 for everyone. Without a penalty honest providers earn 0.8 and cheaters 1.0, so
the honest share falls to 0.5 × 0.8 / 0.9 = 0.444 after one round. If flagged cheaters lose 0.3 of their exposure they earn
0.7 and the honest share rises to 0.5 × 0.8 / 0.75 = 0.533. Repeated for 20 rounds:</p>
<img src="fig_worked_example.png" width="470"/>
<p class="caption">Figure 1. The only difference between the two curves is whether a cheater's lost exposure (0.3) exceeds the
honest effort cost (0.2). That single comparison decides whether honesty survives.</p>

<h2>5. Stability analysis: when does honesty survive?</h2>
<h3>5.1 Equilibria</h3>
<p>Write dx/dt = g(x) = x(1 − x)Δ(x). The equilibria are x = 0 (all cheat), x = 1 (all honest) and any interior x* with
Δ(x*) = 0. Differentiating, g′(1) = −Δ(1) and g′(0) = Δ(0). An equilibrium of a one-dimensional system is stable when
g′ &lt; 0 there, which gives:</p>
<div class="box"><b>Proposition 1 (stability).</b> All-honest is stable if Δ(1) &gt; 0. All-cheat is stable if Δ(0) &lt; 0.
An interior equilibrium x* is stable if Δ′(x*) &lt; 0.<br/>
Δ(1) &gt; 0 says that a rare cheater entering an all-honest population earns less than the residents, which is exactly the
ESS condition. So "x = 1 is stable" and "honesty is an ESS" are the same statement.</div>

<h3>5.2 A closed-form model</h3>
<p>Assume an unflagged honest provider receives exposure E<sub>0</sub>; cheating multiplies unflagged exposure by (1 + κ)
(κ ≥ 0 is the gain from inflated scores); a flag cuts exposure by a fraction P ∈ [0, 1] (the effective penalty produced by
w<sub>3</sub>); and exposures do not depend on x. Then</p>
<p class="eq">E[Π<sub>H</sub>] = v E<sub>0</sub> (1 − fP) − c<br/>E[Π<sub>C</sub>] = v E<sub>0</sub> (1 + κ)(1 − aP)</p>
<p>and, with the relative effort cost ĉ = c / (v E<sub>0</sub>), the scaled stability margin is</p>
<p class="eq">Δ / (v E<sub>0</sub>) = P · [ (1 + κ) a − f ] − κ − ĉ</p>
<p>In the simplest case (κ = 0, vE<sub>0</sub> = 1) this is Δ = (a − f) P − c: <b>detector quality times penalty must exceed
the cost of honest effort.</b></p>
<div class="box"><b>Proposition 2 (minimum penalty).</b> If (1 + κ) a &gt; f, honesty is an ESS if and only if
<br/>P &gt; P* = (κ + ĉ) / ((1 + κ) a − f),<br/>
and such a penalty exists (P* &lt; 1) if and only if a − f &gt; κ (1 − a) + ĉ.<br/>
<i>Proof.</i> Δ is linear and increasing in P when (1 + κ)a &gt; f; set Δ = 0 and solve for P. P* &lt; 1 rearranges to the
second inequality. ∎</div>
<div class="box"><b>Proposition 3 (penalties cannot replace detection).</b> If a = f, then Δ &lt; 0 for every P, so
honesty is never stable.<br/>
<i>Proof.</i> Substitute a = f: Δ / (vE<sub>0</sub>) = Pκa − κ − ĉ = −κ(1 − aP) − ĉ &lt; 0, since aP ≤ 1 and ĉ &gt; 0. ∎<br/>
If the detector cannot tell the two types apart, a bigger penalty punishes everyone equally and changes nothing.</div>
<img src="fig_min_penalty.png" width="470"/>
<p class="caption">Figure 2. The minimum penalty P* falls as the detector improves and rises with the cheating gain κ. Where the
curve is above the dashed line, no penalty can make honesty stable.</p>

<h2>6. The method: stability-aware NSGA-II</h2>
<h3>6.1 Objectives (observable quantities only)</h3>
<p>The platform cannot see true quality, so the optimiser only uses observed scores:</p>
<ul>
<li><b>F<sub>1</sub> observed user utility</b> (maximise): average position-weighted normalised observed score of the lists,
F<sub>1</sub> = (1/m) Σ<sub>u</sub> [Σ<sub>k</sub> θ<sub>k</sub> norm<sub>u</sub>(s̃<sub>u,L<sub>u</sub>[k]</sub>)] / Σ<sub>k</sub> θ<sub>k</sub>.</li>
<li><b>F<sub>2</sub> exposure Gini</b> (minimise): F<sub>2</sub> = Σ<sub>j</sub> Σ<sub>l</sub> |E<sub>j</sub> − E<sub>l</sub>| / (2 N<super>2</super> mean(E)).</li>
<li><b>F<sub>3</sub> provider coverage</b> (maximise): share of providers with E<sub>j</sub> &gt; 0.</li>
</ul>

<h3>6.2 Stability margins: the game-theoretic ingredient</h3>
<p>For each candidate policy w the method simulates the provider game and measures two margins, each averaged over R = 3
detector draws:</p>
<ul>
<li><b>Current margin M<sub>now</sub>(w, t)</b>: Δ under the providers' actual strategies today. It says which way the
population will move next round.</li>
<li><b>Invasion margin M<sub>inv</sub>(w)</b>: Δ when only a small fraction ε = 5% of strategic providers cheat. This is
the ESS test of Proposition 1, measured numerically on real exposures instead of the closed form.</li>
</ul>
<p class="eq">M(w, t) = min{{ M<sub>now</sub>(w, t), M<sub>inv</sub>(w) }}</p>
<p>Requiring both means the population moves towards honesty now <i>and</i> stays there once it arrives. The closed form of
Section 5 is used for intuition and for the heatmap test; the method itself does not assume exposures are independent of x.</p>

<h3>6.3 The stability-aware problem</h3>
<p class="eq">minimise ( −F<sub>1</sub>, F<sub>2</sub>, −F<sub>3</sub> )<br/>subject to g(w, t) = τ − M(w, t) ≤ 0</p>
<p>τ = 0.05 is a safety margin so that estimation noise cannot let a borderline policy through. NSGA-II handles the
constraint with <b>constrained domination</b> (Deb, 2000), with no penalty weights to tune: (1) a feasible solution beats
an infeasible one; (2) between two infeasible solutions the one with the smaller violation wins; (3) between two feasible
solutions ordinary Pareto dominance applies. If nothing is feasible, the least-violating policy is kept. Variant B instead
adds −M as a fourth objective.</p>

<h3>6.4 Choosing one policy: Nash bargaining</h3>
<p>NSGA-II returns a front; one policy must be deployed. With utilities u<sub>1</sub> = F<sub>1</sub>, u<sub>2</sub> = 1 − F<sub>2</sub>,
u<sub>3</sub> = F<sub>3</sub> and the disagreement point d<sub>s</sub> = u<sub>s</sub>(w<sub>0</sub>), where w<sub>0</sub> = (1, 0, 0)
is the relevance-only policy,</p>
<p class="eq">w* = argmax<sub>w ∈ front, u<sub>s</sub>(w) &gt; d<sub>s</sub></sub>  Σ<sub>s</sub> log( u<sub>s</sub>(w) − d<sub>s</sub> )</p>
<p>This picks a unique, weight-free policy under which no stakeholder is worse off than under a plain relevance ranker. If no
front member improves on w<sub>0</sub> for everyone, the knee point (closest to the ideal point) is used. Nash bargaining is
a supporting component, not the novelty; it is already used in fair ranking.</p>

<h3>6.5 One round of the algorithm</h3>
<ol>
<li>Draw detector flags φ(t); compute observed scores s̃(t) and true quality r̃(t).</li>
<li>Run NSGA-II on the constrained problem (warm-started from last round; 50 generations in round 0, 10 later), on a
sample of 300 users.</li>
<li>Select w<sub>t</sub> by Nash bargaining; build top-10 lists for all 1,411 users.</li>
<li>Compute exposures and payoffs; log honest share, true NDCG, Gini, coverage and observed utility.</li>
<li>Providers update their strategies with the imitation rule.</li>
</ol>
<p>Plain NSGA-II runs the identical loop without the constraint, so the only difference between them is the stability
margin. All methods share the data, the detector's random numbers and the imitation random numbers within a seed
(common random numbers), so differences come from the ranking policy alone.</p>

<h2>7. Experimental setup</h2>
<table>
<tr><th>Item</th><th>Setting</th></tr>
<tr><td>Data</td><td>KuaiRec small matrix: 1,411 users × 3,327 videos, 99.6% observed; providers are the 2,031 video authors;
256 authors with ≥ 3 videos are eligible to be strategic</td></tr>
<tr><td>Predicted relevance</td><td>Matrix factorisation (64 factors, 10 epochs) trained on the KuaiRec big matrix
(7,176 users, 12.5M interactions); correlation with true quality ≈ 0.58</td></tr>
<tr><td>Strategic providers</td><td>ρ = 30% of eligible authors (about 77), half start as cheaters</td></tr>
<tr><td>Cheating</td><td>δ = 0.5 × sd(ŝ), q = 0.5 × sd(r); effort cost c = 0.2; v = 1</td></tr>
<tr><td>Detector</td><td>a = 0.8, f = 0.1, R = 3 draws per margin; ε = 0.05; τ = 0.05</td></tr>
<tr><td>Dynamics</td><td>Imitation, η = 0.2, β = 5; T = 50 rounds; K = 10</td></tr>
<tr><td>Optimiser</td><td>Population 50; 50 generations in round 0, 10 later; 300 optimisation users</td></tr>
<tr><td>Repetitions</td><td>10 seeds per method; paired Wilcoxon signed-rank tests by seed, Holm correction across baselines</td></tr>
</table>
<table>
<tr><th>Method</th><th>What it is and why it is included</th></tr>
<tr class="ours"><td>Stability-aware NSGA-II</td><td>Our method: NSGA-II + stability-margin constraint + Nash selection</td></tr>
<tr><td>Plain NSGA-II</td><td>The standard approach and the main opponent (same loop, no constraint)</td></tr>
<tr><td>NSGA-III, MOEA/D</td><td>Other MOEA families, so the result is not tied to one algorithm</td></tr>
<tr><td>NSGA-II + fixed penalty</td><td>Uses the detector with w<sub>3</sub> fixed at 1 but no stability condition: is a penalty alone enough?</td></tr>
<tr><td>Weighted sum</td><td>Simplest non-evolutionary scalarisation (grid over w, equal weights on normalised objectives)</td></tr>
<tr><td>Relevance only</td><td>w = (1, 0, 0): a plain recommender that ignores providers</td></tr>
<tr><td>Stability as 4th objective</td><td>Variant B: margin as an objective instead of a constraint</td></tr>
<tr><td>Oracle</td><td>Ranks on true quality; an upper bound no real platform can reach</td></tr>
</table>

<h2>8. Evaluation metrics and why we use them</h2>
<p>The key design rule is that <b>the optimiser only sees observed scores, but evaluation uses true quality</b>. A method
that is being fooled by cheaters looks good on what it optimises and bad on what users experience.</p>
<h3>8.1 True NDCG@10 (user quality)</h3>
<p class="eq">TrueNDCG@K(t) = (1/m) Σ<sub>u</sub> [ Σ<sub>k=1..K</sub> r̃<sub>u,L<sub>u</sub>[k]</sub>(t) / log<sub>2</sub>(k + 1) ] / IDCG<sub>u</sub>(t)</p>
<p>The usual ranking-quality metric, but computed on the <i>true</i> quality r̃ after cheating, never on observed scores.
IDCG<sub>u</sub> is the best achievable value for user u from the true scores, so the metric is between 0 and 1. It answers
"how good were the recommendations really?"</p>
<h3>8.2 Long-run true utility (AUC)</h3>
<p class="eq">AUC<sub>TU</sub> = (1/T) Σ<sub>t=0..T−1</sub> TrueNDCG@K(t)</p>
<p>The average over all 50 rounds. A method that starts well and decays scores lower than one that holds steady, so this is
the main summary of the dynamic evaluation.</p>
<h3>8.3 Honest share x(t) and final honest share</h3>
<p>The fraction of strategic providers playing honest. It measures the <b>health of the provider ecosystem</b> directly and is
the quantity the game theory predicts. The final value x(50) shows where each method leads the population.</p>
<h3>8.4 Collapse round T<sub>c</sub></h3>
<p class="eq">T<sub>c</sub> = min{{ t : x(t) &lt; 0.5 }}</p>
<p>When honest providers become a minority. <i>Caveat:</i> every run starts at x ≈ 0.51, so the first small dip already
counts; in this setup T<sub>c</sub> is 1 for almost every method and is not informative. A threshold such as 0.25 would be
more useful.</p>
<h3>8.5 Exposure Gini and provider coverage</h3>
<p>The Gini coefficient of provider exposure (0 = perfectly equal, 1 = one provider gets everything) and the share of providers
that receive any exposure. These are the provider-side fairness objectives F<sub>2</sub> and F<sub>3</sub>, tracked over rounds.</p>
<h3>8.6 Observed-minus-true gap</h3>
<p>Mean observed utility F<sub>1</sub> minus true NDCG. This is a <b>"how badly is the platform being fooled"</b> measure: it
grows when cheaters inflate the scores the platform sees without improving what users get.</p>
<h3>8.7 Hypervolume (day one)</h3>
<p class="eq">HV(A) = Λ( ∪<sub>w ∈ A</sub> [ F(w), z<sub>ref</sub> ] )</p>
<p>The volume of objective space dominated by a front, relative to a reference point; larger is better. It compares the
quality of the fronts in round 0, before providers adapt (hypothesis H3).</p>
<h3>8.8 Statistics</h3>
<p>Each method runs on the same 10 seeds. Methods are compared with a <b>Wilcoxon signed-rank test paired by seed</b> (no
normality assumption, and pairing removes seed-to-seed variation), with <b>Holm correction</b> across the baselines so
running many comparisons does not inflate false positives.</p>

<h2>9. Results</h2>
<h3>9.1 Main table (mean ± sd over 10 seeds)</h3>
<table>
<tr><th>Method</th><th>AUC true NDCG</th><th>Final honest share</th><th>Final true NDCG</th><th>Round-0 true NDCG</th>
<th>Gini</th><th>Coverage</th><th>Obs. − true</th><th>s / round</th></tr>
{results_rows}
</table>
<img src="fig_auc_bars.png" width="500"/>
<p class="caption">Figure 3. Long-run true quality (left) and final honest share (right), mean ± sd over 10 seeds. Our method in red;
the oracle is left out because it sees true quality.</p>

<h3>9.2 Over the rounds</h3>
<img src="honest_share_over_rounds.png" width="500"/>
<p class="caption">Figure 4. Honest share over 50 rounds. Plain MOEAs and relevance-only slide towards all-cheat; our method
levels off around 0.36; the fixed-penalty baseline stays slightly higher with a wider spread; the oracle rises to all-honest.</p>
<img src="true_ndcg_over_rounds.png" width="500"/>
<p class="caption">Figure 5. True NDCG@10 over rounds.</p>

<h3>9.3 Significance (ours minus baseline, Holm-corrected p)</h3>
<table>
<tr><th>Baseline</th><th>Δ AUC true NDCG</th><th>p (Holm)</th><th>Significant?</th><th>Δ final honest share</th><th>p (Holm)</th><th>Significant?</th></tr>
{sig_rows}
</table>

<h3>9.4 Day one (hypothesis H3)</h3>
<p>On true quality in round 0 our method matches or beats the others ({ours.round0_true_ndcg_mean:.3f} vs
{plain.round0_true_ndcg_mean:.3f} for plain NSGA-II). On front quality the plan's comparison could not be made: in round 0
<b>no policy met the stability margin in any of the {int(len(static) / 2)} seeds</b>, so the constrained front was a single
least-violating policy (hypervolume {st.loc['nsga2_stability', 'hv']:.4f}) against a full front of
{st.loc['nsga2_plain', 'front']:.0f} policies for plain NSGA-II (hypervolume {st.loc['nsga2_plain', 'hv']:.4f}).</p>

<h3>9.5 Theory against simulation (hypotheses H4 and H5)</h3>
<p>With the optimiser switched off and a fixed penalty policy, we varied detector quality a − f and effort cost c on a 9 × 10
grid, recorded the final honest share, and overlaid the boundary Δ = 0 predicted by Proposition 2 using κ, P and
E<sub>0</sub> measured from the simulated exposures.</p>
<img src="theory_vs_simulation_heatmap.png" width="430"/>
<p class="caption">Figure 6. Final honest share (colour) and the predicted stability boundary Δ = 0 (black line, along the top edge: the theory predicts stable honesty only for the best detectors and lowest effort costs).</p>
<ul>
<li><b>H5 confirmed.</b> When the detector is weak (a − f ≤ 0.2), honesty dies out in every cell (final share ≤ {low_gap:.2f}),
as Proposition 3 says.</li>
<li><b>Direction matches.</b> Honest share rises with detector quality and falls with effort cost, exactly as the formula predicts.</li>
<li><b>Boundary only partly matches (H4).</b> Theory and simulation agree on {agree:.0%} of cells, but mostly where both say
"unstable". Of the {n_pred} cells predicted stable, only {n_both} ended above 0.5 after 30 rounds: the closed form is
optimistic here.</li>
<li><b>Why:</b> the measured cheating gain is κ ≈ {kappa:.0f}, i.e. an unflagged cheater gets about {kappa + 1:.0f}× the exposure
of an honest provider. The default boost δ = 0.5 × sd(ŝ) pushes cheaters into almost every top-10 list, which is far
stronger than the closed form's small-provider assumption expects.</li>
</ul>

<h2>10. So, are we better than the traditional methods?</h2>
<div class="good"><b>Yes, against the standard multi-objective optimisers.</b>
<ul>
<li>Plain NSGA-II, NSGA-III and MOEA/D let cheaters take over: about 2–3% honest providers after 50 rounds. Ours keeps
{ours.final_honest_share_mean:.0%} (significant against each, Holm p = {sig_p('nsga2_plain', 'final_honest_share'):.3f}).</li>
<li>Our method has the best long-run true quality of all non-oracle methods: AUC true NDCG {ours.auc_true_ndcg_mean:.3f}
vs {plain.auc_true_ndcg_mean:.3f} for plain NSGA-II (significant, p = {sig_p('nsga2_plain', 'auc_true_ndcg'):.3f}), and
also significantly better than NSGA-III and relevance-only.</li>
<li>It is fooled less: the observed-minus-true gap is {ours.observed_minus_true_mean:.3f} against
{plain.observed_minus_true_mean:.3f} for plain NSGA-II.</li>
<li>It does this with no loss on day one, and it explains its behaviour: the propositions say when honesty can and cannot be
sustained, which plain MOEA papers cannot offer.</li>
</ul></div>
<div class="warn"><b>Not yet, against a simple fixed penalty.</b>
<ul>
<li>NSGA-II with the penalty weight fixed at 1 keeps slightly <i>more</i> providers honest
({fixed.final_honest_share_mean:.0%} vs {ours.final_honest_share_mean:.0%}) and has nearly the same long-run quality
({fixed.auc_true_ndcg_mean:.3f} vs {ours.auc_true_ndcg_mean:.3f}). Neither difference is significant.</li>
<li>So on these settings the main lesson is that <b>punishing flagged providers is what matters</b>; the extra benefit of
measuring the stability margin has not been shown.</li>
<li>Variant B (margin as an objective) performs worst, because the final Nash choice uses only the three stakeholder
utilities, so the margin barely influences which policy is deployed.</li>
<li>The method is about 6× slower ({ours.mean_seconds_per_round_mean:.0f} s vs {plain.mean_seconds_per_round_mean:.0f} s per round),
because it simulates the margins for every candidate policy.</li>
</ul></div>
<p><b>Where the stability check should win.</b> A fixed penalty is blind to its own side effects. When the detector flags many
honest providers (high f), a strong fixed penalty also punishes the innocent and costs accuracy; when cheating pays a lot
(large κ), a fixed penalty may be too weak. The stability margin measures both effects for every candidate policy, so in
those regimes it should choose a better penalty than any fixed value. Testing this is the next step.</p>

<h2>11. Limitations and next steps</h2>
<ul>
<li><b>Calibrate the cheating parameters from data</b> (plan Section 7.4). The boost δ, the quality drop q and the detector rates
a and f use default multiples, not values measured from KuaiRec's clickbait signals (short-play share, reports, "reduce
similar"). The measured κ ≈ {kappa:.0f} suggests δ is too strong; this is the most important fix.</li>
<li><b>Sensitivity sweeps</b> over δ, q, c, a, f, ρ and η to find where the stability constraint beats a fixed penalty, and where
it fails.</li>
<li><b>Ablations</b>: M<sub>now</sub> only, M<sub>inv</sub> only, and knee selection instead of Nash bargaining.</li>
<li><b>Collapse metric</b>: use a lower threshold (for example x &lt; 0.25), because every run starts at x ≈ 0.51.</li>
<li><b>Model limits</b>: cheating is semi-synthetic; there are only two strategies and one provider type; users are not
strategic; the detector is fixed and external; the closed form assumes exposure does not depend on x (the method itself does
not).</li>
<li><b>Not yet implemented</b>: the FairRec / Nash-social-welfare fair-ranking baseline from the plan.</li>
</ul>

<h2>12. Notation</h2>
<table>
<tr><th>Symbol</th><th>Meaning</th><th>Symbol</th><th>Meaning</th></tr>
<tr><td>x(t)</td><td>honest share of strategic providers</td><td>z<sub>j</sub></td><td>1 if provider j cheats</td></tr>
<tr><td>r, r̃</td><td>true quality, after cheating</td><td>ŝ, s̃</td><td>predicted score, observed after cheating</td></tr>
<tr><td>δ, q</td><td>score boost, quality drop from cheating</td><td>a, f</td><td>detector catch rate, false-flag rate</td></tr>
<tr><td>φ<sub>j</sub></td><td>detector flag</td><td>w = (w<sub>1</sub>, w<sub>2</sub>, w<sub>3</sub>)</td><td>relevance, fairness-boost, penalty weights</td></tr>
<tr><td>E<sub>j</sub></td><td>normalised exposure (mean 1)</td><td>v, c</td><td>value of exposure, honest effort cost</td></tr>
<tr><td>Π<sub>j</sub></td><td>provider payoff</td><td>Δ</td><td>honesty's payoff advantage Π<sub>H</sub> − Π<sub>C</sub></td></tr>
<tr><td>κ, P, E<sub>0</sub></td><td>cheating gain, effective penalty, base exposure</td><td>ĉ</td><td>relative effort cost c / (vE<sub>0</sub>)</td></tr>
<tr><td>P*</td><td>minimum penalty for honesty to be an ESS</td><td>η, β</td><td>revision rate, selection intensity</td></tr>
<tr><td>M<sub>now</sub>, M<sub>inv</sub></td><td>current and invasion margins</td><td>ε, τ, R</td><td>invasion fraction, safety margin, detector draws</td></tr>
<tr><td>F<sub>1</sub>, F<sub>2</sub>, F<sub>3</sub></td><td>observed utility, exposure Gini, coverage</td><td>d<sub>s</sub>, w<sub>0</sub></td><td>disagreement point, relevance-only policy</td></tr>
</table>
<p class="small">References: Maynard Smith (1982), Evolution and the Theory of Games; Taylor &amp; Jonker (1978), replicator dynamics;
Traulsen, Claussen &amp; Hauert (2005), Coevolutionary dynamics; Deb (2000), constraint handling in GAs; Deb et al. (2002), NSGA-II;
Nash (1950), The bargaining problem; Gao et al. (2022), KuaiRec, CIKM.</p>
"""


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def render(html, out_path):
    archive = pymupdf.Archive()
    archive.add(r"C:\Windows\Fonts")
    archive.add(ASSETS)
    archive.add(FIG)
    story = pymupdf.Story(html=html, user_css=CSS, archive=archive)
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (48, 46, -48, -54)
    writer = pymupdf.DocumentWriter(out_path)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()

    # page numbers and running footer
    doc = pymupdf.open(out_path)
    n = doc.page_count
    for i, page in enumerate(doc):
        footer = f"Stability-Aware Multi-Stakeholder Recommendation  ·  page {i + 1} of {n}"
        page.insert_text((48, page.rect.height - 28), footer, fontsize=8, fontname="helv", color=(0.4, 0.4, 0.4))
    doc.save(out_path, incremental=True, encryption=0)
    doc.close()
    return n


def main():
    os.makedirs(ASSETS, exist_ok=True)
    table = pd.read_csv(os.path.join(RES, "summary_table.csv"), index_col=0)
    sig = pd.read_csv(os.path.join(RES, "significance.csv"))
    static = pd.read_csv(os.path.join(RES, "static_hypervolume.csv"))
    heat = pd.read_csv(os.path.join(RES, "heatmap.csv"))

    figure_worked_example(os.path.join(ASSETS, "fig_worked_example.png"))
    figure_min_penalty(os.path.join(ASSETS, "fig_min_penalty.png"))
    figure_auc_bars(table, os.path.join(ASSETS, "fig_auc_bars.png"))

    n = render(build_html(table, sig, static, heat), OUT)
    print(f"wrote {OUT} ({n} pages)")


if __name__ == "__main__":
    main()
