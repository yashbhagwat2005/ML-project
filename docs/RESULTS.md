# Results catalogue

This file lists where every result lives and the headline numbers. Each number below was read
from the files named next to it, not typed from memory. If you rerun something, update this
file from the new files. For the paper, `python paper/fact_check.py` does this check
automatically.

---

## Thread 4: Stability-aware recommendation on KuaiRec (the paper)

Folder: `results/kuairec/stability/`

### Setup

| Setting | Value |
|---|---|
| Users | 1,411 (KuaiRec small matrix, fully observed) |
| Videos | 3,327 |
| Providers | 2,031, of which 256 are eligible (≥ 3 videos); 30% of eligible are strategic |
| Run size | 10 seeds × 50 rounds × 9 main methods (90 runs); 4 re-ranker methods were added later (40 runs, see the multi-stakeholder section) |
| List length | K = 10 |
| Parameters | `configs/stability.yaml` (the defaults) |

### Files

| File | What it is |
|---|---|
| `runs/<method>_seed<k>.csv` | one row per round: deployed w, honest share, true NDCG, Gini, coverage, margins, timing (130 runs: 90 main + 40 re-ranker). Re-rankers have no policy w, so their list metrics are in `runs_lists/` |
| *Which files cover which runs* | `all_rounds.csv`, `per_seed_summary.csv`, `summary_table.csv`, `significance.csv` and `extra_*.csv` cover **the 9 main methods only** (4,500 round rows). The paper's cited p-values come from them. Do **not** regenerate them from `runs/` as it is now: the re-rankers would join the Holm family. Use `ms_*.csv` for the re-rankers. |
| `all_rounds.csv` | all runs concatenated |
| `per_seed_summary.csv`, `summary_table.csv` | per-seed and per-method summaries (AUC of true NDCG, final honest share, ...) |
| `significance.csv` | Wilcoxon signed-rank, SA-NSGA-II vs each method, paired by seed, Holm-corrected |
| `extra_rounds.csv`, `extra_per_seed.csv`, `extra_summary.csv`, `extra_significance.csv` | extra metrics from replaying the logged policies (cheater exposure, satisfied rate, p10 user NDCG, collapse round, ...) |
| `static_hypervolume.csv` | round-0 hypervolume, plain vs stability-aware |
| `heatmap.csv` | first theory-vs-simulation grid (optimiser off) |
| `calibration.json` | calibrated δ, q, a, f and the evidence behind them |
| `theory_check.csv`, `theory_check_summary.json` | 900-run theory check (2 settings × 9 × 10 grid × 5 seeds, 100 rounds) |
| `figures/`, `report_assets/` | plots; the paper's own figures are in `paper/figures/` |

### Headline results (means over 10 seeds; default parameters)

| Method | AUC true NDCG | Final honest share | Cheater exposure share | s / round |
|---|---|---|---|---|
| **SA-NSGA-II (ours, `nsga2_stability`)** | **0.791** | 0.357 | **8.7%** | 174.5 |
| NSGA-II plain | 0.745 | 0.030 | 23.1% | 31.2 |
| NSGA-III plain | 0.750 | 0.029 | 22.4% | |
| MOEA/D plain | 0.760 | 0.021 | 22.3% | |
| Fixed penalty (w3 = 1) | 0.779 | **0.448** | 9.6% | |
| Weighted sum | 0.768 | 0.292 | 13.6% | |
| Relevance only | 0.738 | 0.006 | 44.1% | |
| SA variant B (margin as objective) | 0.730 | 0.017 | 21.0% | |
| Oracle (sees true quality; upper bound) | 1.000 | 0.999 | 0.0% | |

Sources: `summary_table.csv` (AUC, honest share); `extra_summary.csv` (cheater exposure,
`total_minutes` × 60 / 50 rounds for seconds per round).

Significance (`significance.csv`, Holm-corrected p):
- AUC: SA-NSGA-II beats plain NSGA-II, NSGA-III, relevance-only and variant B (p_holm = 0.027
  each). Against MOEA/D, fixed penalty and weighted sum the result is not significant
  (p_holm = 0.252).
- Final honest share: SA-NSGA-II beats every plain MOEA (p_holm = 0.016). Against fixed
  penalty, the fixed penalty is higher (0.448 vs 0.357) but the difference is not significant
  (p_holm = 0.168). Against weighted sum, p_holm = 0.375.

Honest reading: SA-NSGA-II keeps far more providers honest than the plain MOEAs and gives the
best true-quality AUC of the non-oracle methods. A simple fixed penalty does about as well on
honesty. SA-NSGA-II is about 5.6× slower per round than plain NSGA-II.

### Calibration (`calibration.json`, `configs/stability_calibrated.yaml`)

| | default | calibrated |
|---|---|---|
| δ (observed boost) | 0.099 | **0.018** |
| q (quality drop) | 0.126 | **0.114** |
| a (catch rate) | 0.8 | **0.654** |
| f (false-flag rate) | 0.1 | **0.196** |

Notes:
- The detector is a logistic regression on behavioural signals, evaluated out-of-fold. Its
  provider-level AUC is 0.795.
- The operating point is max(a − f) subject to f ≤ 0.2.
- The plan's δ recipe gives −0.010: the recommender is not fooled by clickbait.
- **The main comparison above was not rerun with the calibrated values.**

### Theory check (`theory_check_summary.json`)

| | default | calibrated |
|---|---|---|
| corr(predicted, realised round-0 margin) | 0.998 | 0.997 |
| mean κ | 23.7 | 0.57 |
| sign of round-0 margin predicted correctly | 99.8% | 94.3% |
| runs ending with honest majority (of 450) | 29 | 55 |
| honest share rose in first 10 rounds when D ≤ 0 | 0 of 426 | 0 of 395 |
| D > 0 at round 0 → final honest share > 0.5 | 12 of 12 | 31 of 33 |

Conclusions:
- The closed form (Prop. 2) predicts the payoff margin.
- The imitation drift D (Prop. 4) predicts whether honesty actually spreads.

### Multi-stakeholder re-rankers vs SA-NSGA-II (KuaiRec; reviewer comment 8)

Written by `python -m stability.compare_ms` (new files only): `ms_per_seed.csv`, `ms_summary.csv`, `ms_significance.csv`,
`ms_rounds.csv`, `ms_replay_check.json`. Methods: the three re-rankers of `stability/rerankers.py` (+ the CPFair × 10^5 variant),
with SA-NSGA-II, NSGA-II and relevance-only as references. Means over 10 seeds, default parameters.

| Method | AUC true NDCG | Final honest share | Cheater exposure share | Exposure entropy | Coverage | s / round |
|---|---|---|---|---|---|---|
| **SA-NSGA-II (ours)** | 0.791 | 0.357 | 8.7% | 0.542 | 0.223 | 174.5 |
| NSGA-II plain | 0.745 | 0.030 | 23.1% | 0.578 | 0.257 | 31.2 |
| Relevance only | 0.738 | 0.006 | 44.1% | 0.513 | 0.162 | 0.7 |
| CPFair (official weights) | 0.738 | 0.006 | 44.1% | 0.513 | 0.162 | 1.5 |
| CPFair (weights × 10^5) | 0.762 | 0.027 | 24.6% | 0.597 | 0.240 | 1.5 |
| P-MMF | 0.473 | 0.101 | 10.0% | 0.961 | 1.000 | 2.2 |
| PMOEA (+ exposure objective) | 0.723 | 0.008 | 36.4% | 0.600 | 0.284 | 33.7 |

Reading: SA-NSGA-II is best on true utility, honest share and cheater exposure. P-MMF is far better on provider-side exposure
(coverage, entropy) at a large cost to users and without restoring honesty. SA-NSGA-II spreads exposure less evenly than the
methods designed to, and is the slowest. CPFair at its official weights is within 0.001 of relevance-only on every quality and
exposure metric. The utility advantage over each baseline except P-MMF holds in 9 of 10 seeds, not 10 (Holm p up to 0.049).
The baselines see no detector flags. The multi-stakeholder metrics (entropy, top-10% share, user-NDCG Gini, quality–exposure
correlation) are defined in `stability/listmetrics.py`.

Replay check (`ms_replay_check.json`): the new metrics for the 3 existing reference methods came from replaying their logged
policies on a re-trained predictor: 1500 rounds, honest share exact, true NDCG within 7.3e-05
(39 rounds above 1e-6).

---

## Thread 4, second dataset: KuaiRand-Pure (reviewer comment 11) — done (10 seeds)

Folder: `results/kuairand/stability/` (cache `data/kuairand/prepared.npz`; select it with `STABILITY_DATASET=kuairand`).
Config: `configs/stability_kuairand.yaml`. All 130 runs are done (13 methods × 10 seeds × 50 rounds). Summary, per-seed,
significance and replay-check files: `all_methods_*` (`python -m stability.compare_all`). The replay matches the saved runs
(honest share exact; no round differs in NDCG beyond 1e-6).

| Setting | Value |
|---|---|
| Ground truth | only the videos each user was randomly exposed to (KuaiRand `log_random_4_22_to_5_08_pure.csv`); each user's candidate set is that slate |
| Users | 2,000 (random sample of users with at least 30 slate videos) |
| Videos | 7,490 |
| Slate size | mean 85.3, minimum 30 |
| Providers | 6,440; 832 eligible (at least 2 videos; KuaiRec uses 3); 250 strategic per seed |
| Predictor | the KuaiRec matrix factorisation, same settings, not tuned, trained on the standard logs without any pair of the random log; corr(ŝ, true quality) on candidate pairs = 0.312 (KuaiRec 0.576) |
| Parameters | the KuaiRec defaults; no calibration or theory check on this dataset |

Files: `provider_stats.json`, `all_methods_*`, `runs/`, `runs_lists/`. The paper table is `paper/tables/tab_kr_main.tex`
(from `python -m stability.stage_kuairand`); facts for the authors' note: `paper_pending/kuairand_note_facts.md`.

Headline (final honest share / AUC of true NDCG, mean of 10 seeds, from `all_methods_summary.csv`): SA-NSGA-II 0.714 / 0.376;
NSGA-II + fixed penalty 0.916 / 0.375 (higher honest share than SA-NSGA-II); NSGA-II 0.147 / 0.372; relevance-only and CPFair
0.102 / 0.411; P-MMF 0.079 / 0.319; PMOEA 0.087 / 0.343. SA-NSGA-II takes 118 s/round (NSGA-II 17 s) and was feasible in 93.4% of rounds.

---

## Reproducibility check of SA-NSGA-II on KuaiRec (done)

`results/kuairec/repro_check/`: seed 0 of `nsga2_stability` rerun in the current environment. Round 0 reproduces exactly, later
rounds do not: final honest share 0.312 (rerun) vs 0.455 (saved); mean over the 50 rounds 0.327 vs 0.363; policy weights differ
by up to 0.94 in some rounds. The final-share gap (0.143) is of the size of the seed-to-seed spread (sd of the final honest share over the 10 saved seeds
0.127, median difference between two seeds 0.130), not clearly inside it; the mean-over-rounds gap (0.036) is smaller than that
spread (sd 0.064). The 10-seed means are not in doubt, but single-seed numbers are not bit-reproducible. Cause not established.

---

## Thread 3: BARGAIN-Rec on MovieLens-100K (40 users)

Folder: `results/ml-100k/gametheory/`

| Folder / file | What it is |
|---|---|
| `bargain_k30/` | **final run**: bargaining over a 30-slot list (pool 200), evaluated at K = 5..30 |
| `bargain_k30/metrics_all_k.csv` | every metric × every K × every method (BARGAIN-Rec, KS selector, OMNI-BAR, Pure NCF, BPR, LightGCN, LightGCL, NeuMF, CPFair, FairRec, FairRec+, FairSort) |
| `bargain_k30/game_per_user.csv` | per user and solution: the three player utilities, min gain, spread, iterations, converged |
| `bargain_k30/lists.json` | the recommended lists |
| `bargain_k30/figures_topn/` | metric-vs-Top-N line plots |
| `bargain/` | first run (bargaining at list length 10), kept for reference |

The baselines' numbers come from the cached 40-user run in `results/ml-100k_ks50u/`; they
were not rerun.

@10, from `bargain_k30/metrics_all_k.csv`:

| Method | Precision | NDCG | Recall | DOPM | Serendipity | Catalog cov. | Long-tail cov. |
|---|---|---|---|---|---|---|---|
| BARGAIN-Rec (Nash) | 0.145 | 0.202 | 0.114 | 2.702 | 0.024 | 0.112 | 0.075 |
| BARGAIN-Rec (KS) | 0.143 | 0.197 | 0.130 | 2.691 | 0.024 | 0.115 | 0.085 |
| KS selector (OMNI-BAR) | 0.123 | 0.143 | 0.088 | 2.722 | 0.020 | 0.162 | 0.183 |
| OMNI-BAR (heuristic) | 0.113 | 0.132 | 0.077 | 2.695 | 0.018 | 0.172 | 0.210 |
| Pure NCF | 0.017 | 0.023 | 0.023 | 2.642 | 0.003 | 0.099 | 0.417 |
| NeuMF | 0.175 | 0.214 | 0.144 | 2.559 | 0.023 | 0.148 | 0.165 |
| BPR | 0.260 | 0.336 | 0.241 | 2.672 | 0.032 | 0.102 | 0.068 |
| LightGCN | 0.260 | 0.332 | 0.237 | 2.662 | 0.033 | 0.106 | 0.070 |
| CPFair | 0.140 | 0.158 | 0.106 | 2.623 | 0.020 | 0.128 | 0.123 |
| FairRec | 0.083 | 0.154 | 0.072 | 2.602 | 0.016 | 0.194 | 0.653 |

Honest reading:
- Among the re-rankers of the same NCF candidates, BARGAIN-Rec has the best accuracy and
  keeps DOPM at the OMNI-BAR level.
- It pays for that in catalogue and long-tail coverage.
- Full-catalogue learners (BPR, LightGCN) are far more accurate. They are not limited to the
  200 NCF candidates.

---

## Thread 2: KS selector on MovieLens-100K

| Folder | What it is |
|---|---|
| `results/ml-100k_ks50u/` | 40-user OMNI-BAR run with the KS selector: `predictions/` (KS lists, OMNI-BAR lists, Pareto fronts, Pure NCF), `tables/`, `figures/` (13 metric-vs-Top-N plots, radar, stakeholder panels), `ks_diagnostics/`. **BARGAIN-Rec depends on it.** |
| `results/ml-100k/ks_selection/` | offline selector comparison over 100 saved fronts: `summary.txt`, `comparison_table.csv`, `ks_selection_report.json`, two example front plots |

From `results/ml-100k/ks_selection/summary.txt` (100 fronts):
- Mean of the worst normalised gain: KS (strict) 0.554, closest-to-ideal 0.510, Nash 0.488,
  knee 0.404, equal-weight 0.361.
- Strict and robust KS disagree on 22 of 100 fronts.
- In the IIA probe, KS changed its pick in 23 of 292 trials and Nash in 0.

---

## Thread 1: OMNI-BAR and baselines (original project)

The folder `results/ml-100k/` holds `tables/`, `figures/`, `predictions/` and the `*.pkl`
results. `README.md` documents the layout and the known constraints. Note: the
`results/ml-100k_*` archive folders other than `ml-100k_ks50u` are git-ignored.
