# AGENTS.md: context for LLMs and new contributors

Read this file before changing anything. It explains what the repository holds and how the
parts connect. It also lists the rules that keep the reported numbers honest. `README.md`
covers the original OMNI-BAR pipeline in depth. This file covers the whole repository, and
especially the three research threads added on top of OMNI-BAR.

> ## ⛔ HARD RULE: the research paper never mentions OMNI-BAR
> `paper/` (the stability paper, thread 4) must contain **no mention of OMNI-BAR or anything
> related to it**, in any wording, at any time, no matter who asks or what the edit is for.
> That covers:
> - the names OMNI-BAR / OmniBar / Omni Bar, and MSRS (its former name);
> - its components: CAPE (Capacity-Aware Progressive Exposure), the DOPM and serendipity
>   objectives as used there, the PSNR sweet-spot filter and weighted roulette seeding;
> - the methods built on it: the KS selector over its fronts, and BARGAIN-Rec;
> - its MovieLens-100K experiments and results.
>
> The paper is about SA-NSGA-II on KuaiRec only. `python paper/fact_check.py` enforces this
> and **fails** if `paper/main.tex` contains any of these terms. Do not weaken or remove that
> check. If new paper text (for example related work pasted in by an author) touches any of
> this, leave it out of the paper and tell the authors. OMNI-BAR code may stay elsewhere in
> the repository; it just never appears in the paper.

---

## 1. What this repository is

This is a college ML-lab research project on **multi-stakeholder recommendation**: making
recommendation lists that balance users, item providers (producers) and the platform. It has
four threads. Each later thread builds on the earlier ones.

| # | Thread | Dataset | Code | Results | Status |
|---|---|---|---|---|---|
| 1 | **OMNI-BAR**: NSGA-II re-ranker over NCF candidates (DOPM, serendipity, CAPE fairness), plus 5 fairness re-ranking baselines and 4 base recommenders | MovieLens-100K | root `*.py`, `baselines/`, `evaluation/`, `external/` | `results/ml-100k/` | original project; see `README.md`, `OMNIBAR_EXPLAINED.md` |
| 2 | **KS selector**: picks one list from each OMNI-BAR Pareto front with the Kalai–Smorodinsky bargaining solution (and compares 6 other pickers) | MovieLens-100K | `ks_selection/`, hooks in `main.py`, `genetic_algorithm.py`, `compare_models.py` | `results/ml-100k_ks50u/` (40-user run), `results/ml-100k/ks_selection/` | done |
| 3 | **BARGAIN-Rec**: a game-theoretic list builder: three players (DOPM, serendipity, NCF accuracy) bargain over a ranking policy (Nash and KS solutions) | MovieLens-100K, 40 users | `gametheory/` | `results/ml-100k/gametheory/` | done |
| 4 | **Stability-aware recommendation (SA-NSGA-II)**: providers may cheat, imitation dynamics, NSGA-II constrained so honesty is an evolutionarily stable strategy. **This is the research paper.** | KuaiRec 2.0 | `stability/` | `results/kuairec/stability/` | done; paper in `paper/` |

Authors of the paper: Yashwant Bhagwat, Thanay Bodda, Adwaitha Sivaraj, Mukesh Teja Reddipali.

---

## 2. Repository map

```
AGENTS.md / CLAUDE.md     this context (CLAUDE.md just imports AGENTS.md)
README.md                 OMNI-BAR pipeline, baselines, protocol, known constraints
docs/RESULTS.md           catalogue of every results folder + headline numbers (verified)
OMNIBAR_EXPLAINED.md      OMNI-BAR algorithm, stage by stage, with file/line pointers
FAIRNESS_OBJECTIVE_README.md, ARNAV_README.md   history of the fairness objective / baselines

main.py                   OMNI-BAR full pipeline (NCF -> NSGA-II -> selection -> evaluation)
compare_models.py         baselines + evaluation orchestration
genetic_algorithm.py      OMNI-BAR NSGA-II (pymoo); exports Pareto fronts for the KS selector
dopm.py serendipity.py fairness.py psnr_filter.py weighted_roulette.py   OMNI-BAR objectives/operators
ncf_model.py ncf_trainer.py ncf_inference.py    NeuMF base recommender (candidate pool = top 200)
data_loader.py dataset_linker.py download_datasets.py   MovieLens + IMDb data
evaluation/               shared metrics (accuracy, beyond-accuracy, provider, fairness)
baselines/  external/     baseline adapters / vendored official code (see external/README.md)
plot_results.py significance_test.py recompute_metrics.py pareto3d.py

ks_selection/             thread 2  (README.md inside)
gametheory/               thread 3  (README.md inside)
stability/                thread 4  (README.md inside)
paper/                    thread 4 LaTeX paper for Overleaf (README.md inside)
configs/                  one YAML per method; stability*.yaml, gametheory.yaml, ks_selection.yaml
results/                  all outputs (see docs/RESULTS.md)
saved_model/              trained NCF weights used by every ml-100k thread
data/                     NOT in git (datasets, caches); see Section 4
```

---

## 3. The methods in one paragraph each

**OMNI-BAR (thread 1).** For each user, a NeuMF model scores the catalogue and the top 200
unseen items become candidates. A per-user NSGA-II searches 10-item lists that trade off
DOPM (personalised genre novelty), BERT-based serendipity and CAPE provider fairness. One list
is then picked from the Pareto front. Everything is evaluated with `evaluation/` at K = 5..30.

**KS selector (thread 2).** This thread replaces OMNI-BAR's "closest to ideal" pick with the
Kalai–Smorodinsky solution. It normalises each objective between the front's nadir and ideal,
then picks the list that maximises the smallest normalised gain. "Robust" KS uses percentile
nadir/ideal points. `ks_selection` also runs 6 other pickers (closest-to-ideal, knee, max-HV,
Nash, equal-weight) and an IIA probe. It is not game-theoretic search, only selection from a
front that already exists.

**BARGAIN-Rec (thread 3).** Three players bargain over a ranking policy P (a doubly stochastic
matrix: 200 candidates × K slots). The consumer is the mean DOPM of the list, the producer is
mean serendipity and the system is mean NCF accuracy. Each utility is linear in P. The
disagreement point is *adversarial*: d_k is player k's utility when the other two maximise
their own sum. The method has two solutions. **Nash** maximises Σ_k w_k log(U_k − d_k).
**KS** maximises the soft-min of the normalised gains (U_k − d_k)/(ideal_k − d_k). Both are
solved by Frank–Wolfe with an exact Hungarian assignment oracle. The policy is then decoded to
a deterministic list, ordered by NCF score. Only BARGAIN-Rec is game-theoretic; the baselines
are unchanged.

**SA-NSGA-II (thread 4, the paper).** It is independent of OMNI-BAR: `stability/` imports
nothing from threads 1–3, and the paper must not mention them.

**Model details.** KuaiRec's small matrix is fully observed (1,411 users ×
3,327 videos), so true quality r = min(watch_ratio, 2)/2 is known. A matrix factorisation
trained on the big matrix gives the platform's predicted score ŝ. Video authors are providers:
2,031 in total, of which 256 have at least 3 videos and are eligible to be strategic. 30% of
the eligible ones are strategic. A strategic provider plays **H**onest or **C**heat. Cheating
raises observed scores by δ and lowers true quality by q. An honest provider pays an effort
cost c. A detector flags cheaters with rate a and honest providers with rate f. The platform
ranks with a policy w = (w1, w2, w3): score = w1·(normalised observed score) + w2·(boost for
providers under-exposed last round) − w3·(detector flag). Providers update by Fermi imitation (η = 0.2, β = 5). Each round, NSGA-II
optimises observed utility, Gini and coverage **subject to an honesty-margin constraint**:
the honest-minus-cheat payoff margin, now (M_now) and against an ε-invasion (M_inv), must
exceed τ. Constrained domination handles the constraint, and Nash bargaining picks the policy
to deploy. Theory (`stability/theory.py`):

- **Closed form:** Δ/(vE₀) = P[(1+κ)a − f] − κ − ĉ.
- **Prop. 2:** P\* = (κ+ĉ)/((1+κ)a − f).
- **Prop. 3:** if a = f, honesty is never stable.
- **Prop. 4 (imitation drift):** E[Δx] = η x(1−x) D, with D = mean tanh(β(Π_h − Π_c)/2).

---

## 4. Setup

```bash
pip install -r requirements.txt          # Python 3.12 used; torch, pymoo, sklearn, pyyaml, pytest
python download_datasets.py              # MovieLens-100K, ml-latest-small, IMDb reviews -> data/
```

KuaiRec 2.0 is not downloaded by the script. Get it from the official KuaiRec project page
(kuairec.com) and unzip it so this file exists:
`data/kuairec/KuaiRec 2.0/data/small_matrix.csv` (plus `big_matrix.csv` and
`item_daily_features.csv`). Then run `python -m stability.experiment prepare`. It writes
`data/kuairec/prepared.npz`, a cache of r, ŝ and the providers, which every other stability
command reads.

`data/` is git-ignored on purpose: it holds the raw datasets and caches, which are large and
have their own licences. `saved_model/` (the NCF weights) **is** tracked, so the ml-100k
threads run without retraining.

All commands run from the repository root. Windows paths contain spaces (`sem V/ML/ML LAB`),
so quote them.

---

## 5. How to run each thread

| Task | Command | Time |
|---|---|---|
| All tests (70) | `python -m pytest stability ks_selection gametheory -q` | ~2 min (gametheory is slow: Frank–Wolfe) |
| OMNI-BAR + baselines | `DATASETS=ml-100k EVAL_USER_LIMIT=40 python main.py` | long (~65 s/user) |
| KS selector on saved fronts | `python -m ks_selection --front results/ml-100k_ks50u/predictions/omnibar_pareto_fronts.json --out results/ml-100k/ks_selection` | seconds |
| BARGAIN-Rec | `python -m gametheory.run_bargain_ml100k --config configs/gametheory.yaml --users 40` | minutes |
| BARGAIN-Rec plots | `python -m gametheory.plot_topn --run results/ml-100k/gametheory/bargain_k30` | seconds |
| Stability: data | `python -m stability.experiment prepare` | ~minutes |
| Stability: main comparison | `python -m stability.experiment dynamic` (10 seeds × 50 rounds × 9 methods; resumable) | many hours |
| Stability: summaries | `python -m stability.experiment static` / `heatmap` / `report` | |
| Stability: extra metrics | `python -m stability.extra_metrics` (replays logged policies, no re-optimisation) | minutes |
| Stability: calibration | `python -m stability.calibrate` → `configs/stability_calibrated.yaml` | ~1 min |
| Stability: theory check | `python -m stability.theory_check run` then `report` (900 runs) | ~1 h |
| Paper figures/tables | `python -m stability.make_paper_assets` | seconds |
| Paper numbers + no-OMNI-BAR check | `python paper/fact_check.py` (must print 0 FAIL) | seconds |
| Paper Overleaf zip | `python paper/finalize.py` | seconds |

---

## 6. Rules: keep these true when you change things

1. **Numbers in the paper come from files, never from memory.** Tables in `paper/tables/`
   and figures in `paper/figures/` are generated by `stability/make_paper_assets.py`.
   `paper/fact_check.py` recomputes 44 numbers cited in `main.tex` from the result CSVs. Run
   it after any edit to `main.tex` or the results. Do not hand-type a table.
2. **The main stability comparison uses the default parameters** (`configs/stability.yaml`:
   δ = 0.5·sd(ŝ), q = 0.5·sd(r), a = 0.8, f = 0.1). **It was not rerun with the calibrated
   parameters.** `configs/stability_calibrated.yaml` (δ = 0.018, q = 0.114, a = 0.654,
   f = 0.196) is used only by `theory_check`. Do not write that the main table is calibrated.
3. **Common random numbers.** Within a seed, every stability method sees the same strategic
   set, starting strategies, detector draws and imitation draws. Keep this when adding a
   method (see `stability/loop.py`).
4. **The oracle deploys on true quality.** It is an upper bound, not a competitor. An earlier
   bug made it rank on observed scores. Those runs are in `runs_oracle_buggy/`, which is
   git-ignored and invalid; do not use it.
5. **ml-100k threads share one split, one NCF model and one candidate pool (top 200).**
   BARGAIN-Rec reads the KS selector's cached 40-user predictions from
   `results/ml-100k_ks50u/predictions/`. That folder is tracked on purpose. Do not delete it.
6. **The baselines are not game-theoretic.** Only BARGAIN-Rec (thread 3) and the bargaining
   selection steps (KS selector; Nash selection in SA-NSGA-II) use game theory. The project
   owner asked to keep the baselines as they were.
7. **ml-100k only** for threads 2 and 3 (not ML-1M), with **40 evaluation users**.
8. **The paper never mentions OMNI-BAR or anything related to it** (see the hard rule at the
   top). `paper/fact_check.py` must keep passing its "no mention of ..." checks.
9. The paper text was humanised by the authors. When editing `paper/main.tex`, fix only
   technically wrong words and keep their phrasing.

---

## 7. Known pitfalls and past bugs (already fixed; do not reintroduce)

| Area | Bug | Fix |
|---|---|---|
| `stability/data.py` MF | Adam `weight_decay` shrank every embedding row → all users got the same 10 items | L2 only on the batch's rows (`mf_reg`), 64 factors, 10 epochs |
| `stability/loop.py` oracle | oracle ranked on observed scores at deployment | ranks on true quality; its 10 runs rerun |
| `stability/optim.py` MOEA/D | population ≠ number of reference directions (IndexError 47/45) | sampling trimmed/padded to the ref_dirs count |
| `stability/sim.py` | Fermi `exp` overflow | exponent clipped |
| `stability/calibrate.py` | Youden-optimal detector point had f = 0.43 (unrealistic) | operating point = max(a − f) subject to f ≤ 0.2 |
| `gametheory` Sinkhorn mirror ascent | slow, did not converge to feasibility | default solver is Frank–Wolfe (exact feasibility) |
| `gametheory/solvers.py` popularity disagreement | referenced a removed attribute | fixed; covered by a test |
| shell edits | heredoc/f-string escaping broke `\` in LaTeX | `paper/finalize.py` writes backslashes as `chr(92)` |

Behaviours that look like bugs but are not:
- BARGAIN-Rec's Nash optimum can be a **mixed** policy. The deterministic list is a rounding,
  and it can flip between near-tied candidates. Utilities and gains are what is invariant.
- Frank–Wolfe is sublinear, so on tiny toy problems it often stops at `max_iter`
  (`converged=False`) while it is already very close to the optimum.
- In the theory check, the closed form predicts the **sign of the round-0 margin** (94%
  agreement, calibrated), but **not** the dynamics. The imitation drift D (Prop. 4) predicts
  the dynamics. This is a reported finding, not an error.
- KuaiRec's recommender is not fooled by short-play clickbait. The plan's δ recipe gives a
  negative δ (−0.010), which is recorded in `calibration.json`.

---

## 8. Known stale or known-limited files

- `stability/make_report.py` builds an explanatory PDF that predates calibration and the
  theory check. The PDF is git-ignored; rebuild it if needed (`pip install pymupdf`).
- `results/ml-100k/gametheory/bargain/` is the first BARGAIN-Rec run (bargaining at list
  length 10). The final run is `bargain_k30/` (bargaining at K = 30, evaluated at 5..30).
- `paper/figures/fig_heatmap.*` is generated but no longer used in `main.tex`.
- `gametheory/run_ks_ml100k.py` regenerates KS picks through the full OMNI-BAR pipeline. It
  was not needed for the final run, which reads `results/ml-100k_ks50u/`.
- In thread 1, CPFair, P-MMF (genre mode) and FairSort barely differ from plain top-K at
  their official defaults (see `README.md` and `ARNAV_README.md` §8).

Headline numbers for every thread are in [`docs/RESULTS.md`](docs/RESULTS.md).
