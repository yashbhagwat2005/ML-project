# Multi-Stakeholder Recommendation: OMNI-BAR, KS selection, BARGAIN-Rec and Stability-Aware Recommendation

This is a college ML-lab research project on recommendation lists that balance users, item
providers and the platform. It has four threads; each one builds on the previous.

| Thread | What it is | Code | Results | Docs |
|---|---|---|---|---|
| **1. OMNI-BAR** | NSGA-II re-ranker over NCF candidates (DOPM, serendipity, CAPE fairness), with 5 fairness baselines (MovieLens-100K) | root `*.py`, `baselines/`, `evaluation/` | `results/ml-100k/` | this file, [`OMNIBAR_EXPLAINED.md`](OMNIBAR_EXPLAINED.md) |
| **2. KS selector** | Kalai–Smorodinsky pick from each OMNI-BAR Pareto front | [`ks_selection/`](ks_selection/README.md) | `results/ml-100k_ks50u/`, `results/ml-100k/ks_selection/` | [`ks_selection/README.md`](ks_selection/README.md) |
| **3. BARGAIN-Rec** | three players (DOPM, serendipity, accuracy) bargain over the list: Nash and KS solutions (MovieLens-100K, 40 users) | [`gametheory/`](gametheory/README.md) | `results/ml-100k/gametheory/` | [`gametheory/README.md`](gametheory/README.md) |
| **4. Stability-aware recommendation** (the paper) | providers may cheat; NSGA-II constrained so honesty is an ESS (KuaiRec) | [`stability/`](stability/README.md) | `results/kuairec/stability/` | [`stability/README.md`](stability/README.md), [`paper/README.md`](paper/README.md) |

**Start here:**
- [`AGENTS.md`](AGENTS.md): full context for people and LLMs. It covers the layout, how to run
  each thread, the rules that keep the numbers honest, and past bugs.
- [`docs/RESULTS.md`](docs/RESULTS.md): every results folder and the headline numbers, read
  from the files.
- [`paper/`](paper/README.md): the LaTeX paper. `paper/stability_paper_overleaf.zip` can be
  uploaded to Overleaf as-is.

```bash
pip install -r requirements.txt
python -m pytest stability ks_selection gametheory -q     # 70 tests, no datasets needed
```

The datasets go in `data/`, which is not in git: run `python download_datasets.py` for
MovieLens and IMDb. KuaiRec 2.0 has to be downloaded by hand; see `AGENTS.md` §4.

The rest of this file documents **thread 1 (OMNI-BAR)**.

---

## OMNI-BAR: Multi-Stakeholder Recommendation System

This repository implements and evaluates multi-objective recommendation list optimization using PyTorch (for Neural Collaborative Filtering) and `pymoo` (for evolutionary search with NSGA-II). The system balances **three** conflicting stakeholder objectives:
1. **Personalized Genre Novelty (DOPM):** Balancing accuracy and diversity.
2. **BERT Semantic Serendipity:** Finding unexpected yet highly relevant recommendations using IMDb review text embeddings.
3. **CAPE — Capacity-Aware Progressive Exposure equity** (`fairness.py`): provider-side fairness that is *stateful across users*. It allocates a position-weighted attention budget over the items each user's retrieval stage can actually reach, water-fills that target so it is physically attainable, and rewards lists that relieve the most starved items — combined with genre calibration and catalogue activation through a power mean whose strictness anneals with the system's realised Gini.

CAPE replaces an earlier objective that was a function of the other two (its HDB term was their harmonic mean) and collapsed the Pareto front by ~48%. CAPE reuses none of DOPM, Serendipity, GEP or Quality; measured within-front, DOPM~fairness moved from **+0.559** (redundant) to **−0.627** (genuine conflict). See [`FAIRNESS_OBJECTIVE_README.md`](FAIRNESS_OBJECTIVE_README.md).

OMNI-BAR is compared against five **two-sided fairness re-ranking** baselines, each wrapping that paper's **official implementation**.

---

## Documentation map

| Document | Read it when |
|---|---|
| **This file** | Running experiments, reproducing results, and **[baseline hyperparameters](#baseline-hyperparameters--official-defaults)** |
| [`FAIRNESS_OBJECTIVE_README.md`](FAIRNESS_OBJECTIVE_README.md) | Adding a fairness objective back into the OMNI-BAR genetic algorithm. Documents the exact integration points in `genetic_algorithm.py` / `main.py`, the four measured reasons the previous one was removed, and the validation gates to pass before a full run. |
| [`ARNAV_README.md`](ARNAV_README.md) | Adding the next two fairness baselines — **P-MMF** (WWW'23) and **FairSort** (TKDE'24). Documents the re-ranker scaffolding to reuse, the blockers in each official repo, the exact wiring points, and the correctness invariants to verify. |
| [`external/README.md`](external/README.md) | Checking baseline provenance — upstream repos, exact commits, files vendored, and the one mechanical patch applied to the official code. |
| [`OMNIBAR_EXPLAINED.md`](OMNIBAR_EXPLAINED.md) | Understanding the OMNI-BAR algorithm itself — the end-to-end pipeline, stage by stage, with a file/line pointer for every formula. |

> **Before reporting numbers:** OMNI-BAR is a re-ranker over the top-200 NCF candidates, which caps its
> coverage metrics — see [Known constraints](#known-constraints). The baselines share that same
> candidate set, so the comparison between them is unaffected.

---

## OMNI-BAR (the proposed model)

An optimized NSGA-II approach featuring:
*   **PSNR Sweet-spot Filter:** Variant lists generated by weighted roulette are checked. Only lists whose NCF score variance falls in the sweet spot of the original list are kept.
*   **Weighted Roulette Seeding:** Population is seeded using top NCF rating predictions as probabilities.
*   **Replacement Mutation + Score-sorted Repair:** Mutation swaps list items for unused candidate-pool items so new items can enter the population; a repair step keeps every list sorted by NCF score (canonical form for duplicate elimination, and ranked output for top-k metrics).

Its base recommender is a NeuMF model (GMF + MLP fusion) producing predictions in `[0, 1]` (`ncf_model.py`).

---

## Baselines

| Baseline | Paper | Venue | Official implementation |
|---|---|---|---|
| **FairRec** | [arXiv:2002.10764](https://arxiv.org/abs/2002.10764) | WWW 2020 | [gourabkumarpatro/FairRec](https://github.com/gourabkumarpatro/FairRec) (commit `1d14c80`) |
| **FairRec+** | [arXiv:2002.10764](https://arxiv.org/abs/2002.10764) | WWW 2020 | same repo — `FairRecPlus.py` |
| **CPFair** | [doi:10.1145/3477495.3531959](https://doi.org/10.1145/3477495.3531959) | SIGIR 2022 | [rahmanidashti/CPFairRecSys](https://github.com/rahmanidashti/CPFairRecSys) ("[Official Codes]") |
| **P-MMF** | [arXiv:2303.06660](https://arxiv.org/abs/2303.06660) | WWW 2023 | [XuChen0427/P-MMF](https://github.com/XuChen0427/P-MMF) (commit `a388583`) |
| **FairSort** | [arXiv:2412.00424](https://arxiv.org/abs/2412.00424) | **IEEE TKDE 2024** | [WuGL-CS/FairSort](https://github.com/WuGL-CS/FairSort) (commit `e928d6a`) |

All five are **re-rankers**, not learners: they re-order an existing recommender's relevance
scores rather than training their own model. Each is therefore handed the **same NCF score matrix
that OMNI-BAR re-ranks**, so the only difference between OMNI-BAR and any baseline is the re-ranking
strategy itself. This makes the comparison unusually well controlled — every method starts from an
identical base signal and an identical candidate set.

The official code is vendored **verbatim** under `external/`; see
[`external/README.md`](external/README.md) for exact commits, files taken, and every patch applied.
The adapters in `baselines/` connect that code to the shared evaluation pipeline without altering
it. Four distinct fairness notions are represented: FairRec/FairRec+ guarantee each provider a
share of exposure (envy-freeness + max-min share); CPFair jointly optimises consumer and producer
fairness as a linear program; P-MMF maximises the worst-off provider's exposure (Rawlsian max-min);
and FairSort trades user fairness, provider fairness and utility subject to an NDCG floor.

⚠ **Before reporting numbers, read [`ARNAV_README.md`](ARNAV_README.md) §8**: at their official
default parameters, CPFair, P-MMF (in `genre` mode) and FairSort reproduce a plain top-K ranking
almost exactly — their fairness terms do not bind at this dataset scale and must be re-tuned.

---

## Experimental protocol

Every model — baselines and OMNI-BAR alike — sees exactly the same conditions:

- **One canonical train/test split**, built once in `main.py::build_canonical_split` and passed to all models. Ground truth = held-out items rated ≥ 4.
- **Identical preprocessing** and id-space, via the shared `data_loader.py`.
- **Identical seed** (42) for every model's weight init and negative sampling.
- **Identical candidate generation**: each model scores the full item catalog, minus that user's training history.
- **Identical top-K evaluation** through `evaluation/` at K = 5, 10, 15, 20, 25, 30.

Baselines never see the evaluation hold-out. All five are re-rankers over the shared NCF scores, so they have no training loop and no epoch selection at all.

Hyperparameters live in `configs/*.yaml`, one per baseline, taken from each project's official defaults.

---

## Baseline hyperparameters — official defaults

Every baseline runs at its paper's published hyperparameters. Nothing is tuned for this project,
and the vendored code in `external/` is untouched.

| Config | Parameter | Value | Source |
|---|---|---|---|
| `configs/fairrec.yaml` | `alpha` | 0.5 | authors' README example (`python FairRec.py ... 10 0.5`) |
| `configs/fairrecplus.yaml` | `alpha` | 0.5 | same repo, same default |
| `configs/cpfair.yaml` | `fairness_mode` | `CP` | the paper's headline configuration (joint consumer + producer) |
| | `uepsilon` | 0.000005 | official `fair_model.ipynb` default |
| | `iepsilon` | 0.0000005 | official `fair_model.ipynb` default |
| | `topk` | 50 | candidate list handed to the LP |
| | `short_head_frac` | 0.2 | top 20% most-rated items = shorthead |
| | `active_user_frac` | 0.05 | top 5% most-active users = active group |
| `configs/pmmf.yaml` | `lambd` / `eta` / `alpha` | 1.0 / 0.001 / 0.1 | official `P-MMF.py` argparse defaults |
| | `batch_size` | 256 | official `--Time` default |
| | `provider_mode` | `item` | identity providers, matching the evaluator |
| `configs/fairsort.yaml` | `ndcg_low_bound` | 0.9 | accuracy floor — FairSort's headline knob |
| | `lam` / `gap` / `ratio` | 1.0 / 0.01 / 1.0 | binary-search bounds and precision |
| | `fair_regulation` | 1 | exposure proportional to provider item count |

None has an epoch budget or a learning rate — they are combinatorial/LP re-rankers, not
gradient-trained models, so there is no undertraining risk.

Extra dependencies: `mip` (CPFair — free CBC solver bundled, **no Gurobi licence needed**) and
`cvxpy` (P-MMF). Both are in `requirements.txt`.

### What to expect — and a warning

Measured on ML-100K, 60 eval users, all sharing the same NCF scores. The last row is a plain top-K
ranking of those scores with **no fairness applied at all**:

| Model | P@10 | NDCG@10 | LongTail@10 | CatCov@10 | Time |
|---|---|---|---|---|---|
| FairRec | 0.0850 | 0.1428 | **0.6550** | 0.2747 | 179 s |
| FairRec+ | 0.0800 | 0.1350 | **0.7000** | 0.2771 | 413 s |
| CPFair | 0.2017 | 0.2578 | 0.0383 | 0.1260 | 11 s |
| P-MMF (`genre`) | 0.2017 | 0.2579 | 0.0383 | 0.1260 | 60 s |
| FairSort | 0.2000 | 0.2496 | 0.0433 | 0.1302 | 182 s |
| **plain top-K (no fairness)** | **0.2017** | **0.2578** | **0.0383** | **0.1260** | — |

FairRec and FairRec+ behave as intended: they trade accuracy for a large gain in long-tail
coverage, mapping the frontier OMNI-BAR competes on.

⚠ **CPFair and P-MMF(`genre`) reproduce plain top-K to four decimal places**, and FairSort is
within noise of it — at their official defaults, their fairness terms do not bind at this dataset
scale. See [`ARNAV_README.md`](ARNAV_README.md) §8 for why and how to fix each. Do not report those
three as fairness baselines until their parameters are re-tuned.

---

## Metrics

**Consumer — accuracy:** Precision@K, Recall@K, F1@K, MAP@K, NDCG@K
**Consumer — beyond accuracy:** Novelty@K, Serendipity@K, Genre Entropy@K, ILD@K (genre diversity), Catalog Coverage, Long Tail Coverage@K
**Provider:** DOPM@K
**System fairness:** Fairness@K

Additional diagnostics (Provider Reach, Gini, JS divergence, System Utility, embedding-space Diversity, Explainability) are also computed and land in the per-stakeholder tables.

---

## Reproducing every experiment from scratch

```bash
pip install -r requirements.txt
```

```bash
python download_datasets.py
```

This fetches MovieLens-100K, MovieLens-latest-small (for IMDb linking), and the IMDb review corpus used by the OMNI-BAR serendipity model. For ML-1M, also download `ml-1m.zip` from GroupLens into `data/`.

**Full pipeline** — trains NCF, runs OMNI-BAR, trains all six baselines, evaluates everything, and writes tables, figures, CSVs, and significance tests:

```bash
python main.py
```

Run a single dataset, or cap evaluation users / epochs for a quick check:

```bash
DATASETS=ml-100k EVAL_USER_LIMIT=200 python main.py
```

**Baselines only** (reuses cached OMNI-BAR predictions if present):

```bash
python compare_models.py --dataset ml-100k
```

**Regenerate figures** or **re-run significance tests** from saved results, without retraining:

```bash
python plot_results.py --dataset ml-100k
```

```bash
python significance_test.py --dataset ml-100k
```

### Environment variables

| Variable | Effect |
|---|---|
| `DATASETS` | which datasets to run (default `ml-100k,ml-1m`) |
| `EVAL_USER_LIMIT` | cap the number of evaluation users |
| `OMNIBAR_POP_SIZE`, `OMNIBAR_GENERATIONS`, `OMNIBAR_VARIATIONS` | OMNI-BAR search budget |

### Runtime

The three baselines are combinatorial/LP re-rankers with no training loop, so they are fast: ML-100K finishes in minutes. **OMNI-BAR dominates the runtime** at roughly 65 s/user for its per-user NSGA-II search. ML-1M is correspondingly larger on both counts.

---

## Outputs

Written to `results/<dataset>/`:

```
tables/
  stakeholder_{consumer,producer,system}_<ds>.csv   per-stakeholder metrics @10
  accuracy_<ds>.csv, beyond_accuracy_<ds>.csv       consumer metric splits @10
  omnibar_vs_baselines_{...}_<ds>.csv                  OMNI-BAR vs best baseline
  all_metrics_<ds>.csv                              every metric, every cutoff
  significance_<ds>.csv                             paired tests vs OMNI-BAR
figures/
  01..13_*.png        the 13 comparison figures
  overview_*.png      grouped accuracy / beyond-accuracy panels
  stakeholder_*.png   per-stakeholder panels
  pareto3d_msrs_*.png OMNI-BAR Pareto front (DOPM / serendipity / fairness)
predictions/<model>_recommendations.json
topn_results_<ds>.pkl, peruser_results_<ds>.pkl
```

### The 13 comparison figures

Twelve metric-vs-Top-N line plots — Precision, Recall, F1, MAP, NDCG, Novelty, Serendipity, ILD, Genre Entropy, Long Tail Coverage, Fairness, DOPM — plus a Catalog Coverage bar chart at K=10. Legend: Pure NCF, FairRec, FairRec+, CPFair, P-MMF, FairSort, **OMNI-BAR (Proposed)** (bold red, star marker). All 13 are metric-vs-Top-N line plots at N = 5, 10, 15, 20, 25, 30, matching the paper's figure conventions. Catalog Coverage is additionally emitted as a bar chart at K=10 (`11b_catalog_coverage_bar_*`).

**Pure NCF** is the un-re-ranked base recommender, plotted as a dashed cyan reference line. Every other model (OMNI-BAR included) re-ranks exactly these scores, so it is the control: a re-ranker whose curve sits on top of Pure NCF is not doing anything.

---

## Statistical significance

`significance_test.py` compares each baseline against OMNI-BAR with both a **paired t-test** (`ttest_rel`) and a **Wilcoxon signed-rank test**, over per-user scores paired across the users both models scored. Both are reported so no conclusion depends on the t-test's normality assumption.

Only metrics that decompose to one value per user can be paired this way: Precision, Recall, F1, MAP, NDCG, Novelty, Serendipity, Genre Entropy, ILD, DOPM. **Catalog Coverage, Fairness, and the Gini / divergence indices are computed across the whole user population at once** — one number per model, with no per-user decomposition — so no paired test applies and they are reported as point values only.

---

## Known constraints

Measured properties of the current design. State these in the paper rather than letting a
reviewer find them.

### OMNI-BAR is a re-ranker, so its coverage metrics are capped

`ncf_inference.py:9` hardcodes `CANDIDATE_POOL = 200`, and `get_pure_signal()` truncates there.
OMNI-BAR therefore only ever re-ranks the **top-200 NCF items per user** — it never sees the rest of
the catalog. (Note that `OMNIBAR_CANDIDATE_POOL` in `main.py` slices an already-capped list, so it can
only *shrink* the pool; setting it above 200 silently does nothing.)

Measured over the 300 evaluation users on ML-100K:

| Pool size | Items reachable | % head items | Max achievable LongTailCoverage |
|---|---|---|---|
| **200 (current)** | 1221 / 1682 | 62.8% | **37.2%** |
| 400 | 1496 | 48.3% | 51.7% |
| 600 | 1584 | 38.8% | 61.2% |
| 1000 | 1657 | 26.7% | 73.3% |
| 1682 (full) | 1682 | 17.6% | 82.4% |

The three fairness baselines re-rank the **same** candidate set, so they share this ceiling and the
comparison between them and OMNI-BAR is unaffected. It only matters when comparing against a
full-catalog retriever. To lift the ceiling, raise `CANDIDATE_POOL` in `ncf_inference.py` and
report coverage-vs-pool-size as an ablation.

### Genre rarity is not item unpopularity

DOPM rewards rare **genres** (IGF); LongTailCoverage rewards unpopular **items**. A list can
maximize genre rarity by picking the single most popular film in each rare genre. This is why OMNI-BAR
leads on DOPM / ILD / Genre Entropy — all per-list genre-spread measures that move together —
while trailing on popularity-based coverage. Treat those three as *one* result, not three
independent ones.

### Popularity profile

OMNI-BAR recommends a **higher** share of head items (87.0%) than plain NeuMF (81.1%), partly because
the removed fairness objective's quality term correlated with popularity
(`corr(popularity, avg_rating) = 0.430`; head items average 3.649 vs 2.933 for tail).

### PSNR filtering is a fixed-quantile cut

The 10th–90th percentile window accepts **exactly 80.0% of variants for every user** by
construction — it is not an adaptive quality gate. Per-run diagnostics are written to
`results/<dataset>/psnr_filter_stats.json`. Pre-empt the obvious reviewer question ("how does this
compare to a random 80% subsample?") with an ablation.

---

## Repository layout

```
main.py                 full pipeline entry point
compare_models.py       baseline training + evaluation orchestration
plot_results.py         all figures
significance_test.py    paired significance tests
configs/                per-baseline hyperparameters (official defaults)
baselines/              adapters over the official implementations
external/               vendored official code (see external/README.md)
evaluation/             shared metrics + evaluators
dopm.py, fairness.py, serendipity.py, genetic_algorithm.py,
psnr_filter.py, weighted_roulette.py                       OMNI-BAR internals
ncf_model.py, ncf_trainer.py, ncf_inference.py             NCF base model
data_loader.py, dataset_linker.py                          data pipeline
ks_selection/           thread 2: KS selection from Pareto fronts
gametheory/             thread 3: BARGAIN-Rec
stability/              thread 4: stability-aware recommendation (KuaiRec)
paper/                  thread 4 paper (LaTeX, Overleaf zip, fact check)
docs/RESULTS.md         results catalogue
```
