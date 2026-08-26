# Adding P-MMF and FairSort as Baselines

**Audience:** whoever (or whatever AI assistant) integrates the next two fairness baselines.

> ## ✅ STATUS: BOTH ARE NOW INTEGRATED
> P-MMF and FairSort are implemented (`baselines/pmmf.py`, `baselines/fairsort.py`), vendored
> (`external/pmmf/`, `external/fairsort/`), wired into `compare_models.py`, and verified against
> real ML-100K NCF scores. This document is kept as the record of *how*, and because
> **§8 documents a parameter problem you must fix before reporting results.**

**What already exists:** three two-sided fairness re-rankers are integrated, tested and working —
**FairRec**, **FairRec+** (WWW'20) and **CPFair** (SIGIR'22). P-MMF and FairSort are the same
*kind* of thing, so most of the hard work is already done and you should reuse it rather than
start fresh.

**Do not touch OMNI-BAR.** `dopm.py`, `serendipity.py`, `genetic_algorithm.py`, `psnr_filter.py`,
`weighted_roulette.py`, `ncf_model.py`, `ncf_trainer.py`, `ncf_inference.py`, `data_loader.py`
and the OMNI-BAR-running parts of `main.py` are read-only for this task.

---

## 0. Read this first — the scaffolding you inherit

Every baseline in this project is a **re-ranker**: it does not learn a model, it re-orders an
existing recommender's scores. All of them (and OMNI-BAR) are handed the **same NCF relevance
matrix**, so the only difference between them is the re-ranking strategy. That makes the
comparison genuinely controlled.

Two classes in `baselines/_reranker.py` do the shared work — read that file before writing code:

| Class | What it gives you |
|---|---|
| `BaseScores` | The NCF score matrix in id-space: `.scores` (n_users × n_items), `.user_ids`, `.item_ids`, plus `.user_pos` / `.item_pos` lookups |
| `RerankerBaseline` | Base class implementing `recommend()` as a lookup into `self.allocation`, plus `_build_relevance_matrix()` which slices the scores to your users and **masks each user's training history to `-inf`** |

So a new baseline only has to implement **`fit()`**: run the official algorithm and populate

```python
self.allocation = {user_id: [item_id, ...]}     # length n_recommend, ordered best-first
```

`recommend()`, `recommend_all()` and score lookup are already handled.

**Look at `baselines/fairrec.py` first — it is the shortest complete example** (~120 lines,
including how to call vendored official code that reads module-level globals).

---

## 1. Where the official code goes

Vendored third-party code lives under `external/`, **verbatim**, one directory per repo:

```
external/
  README.md          <- provenance table: repo URL, commit, files taken, patches applied
  fairrec/           <- FairRec.py, FairRecPlus.py, baselines.py   (commit 1d14c80)
  cpfair/            <- fair_model.py  (extracted from the official notebook)
  pmmf/              <- YOU ADD THIS
  fairsort/          <- YOU ADD THIS
```

Rules, in order of importance:

1. **Copy the official files byte-for-byte.** Do not reformat, rename, optimise or "clean up".
2. If a change is unavoidable to make it run, **mark it with a `DEVIATION` comment** stating what
   the original said and why it had to change. See `external/cpfair/fair_model.py` for the format.
3. **Record it in `external/README.md`** — repo URL, commit hash, files taken, every patch.
4. Never edit vendored code to make results look better. Only to make it *run*.

---

## 2. P-MMF (WWW 2023)

**Repo:** https://github.com/XuChen0427/P-MMF — ⚠️ **default branch is `master`, not `main`**
**Paper:** Xu, Chen, Xu, Shen, Zhang, Wang & Dong, *"P-MMF: Provider Max-min Fairness Re-ranking
in Recommender System"*, The Web Conference 2023.

**What it does:** treats recommendation slots as a resource to allocate across providers, and
maximises the *worst-off* provider's exposure (Rawlsian max-min fairness). Solved in the dual with
momentum gradient descent, processing users as an online stream.

### Files to vendor

| File | Why |
|---|---|
| `P-MMF.py` | the algorithm — `P_MMF_CPU()`, `compute_next_dual()`, `CPU_layer()`, `sigmoid()` |
| `oracle.py` | optional — the offline optimum, useful as an upper-bound reference row |

Ignore `dataset/` and `tmp/` (their Yelp simulation data) — you supply your own scores.

⚠️ **Rename on vendoring:** `P-MMF.py` contains a hyphen, so it is not importable as a module.
Vendor it as `external/pmmf/p_mmf.py` and load it by file path with `importlib.util`, exactly as
`baselines/fairrec.py::_load_official()` does. Note the rename in `external/README.md`.

### ⚠️ Blocker 1 — `np.int` / `np.float` (REQUIRED PATCH)

The code uses `np.int` and `np.float`, **removed in NumPy 1.24 and a hard error on NumPy 2.x**.
This project runs NumPy 2.0.2, so P-MMF will not run unmodified. Occurrences:

```
line  93:  .astype(np.int)      ->  .astype(int)
line 134:  .astype(np.float)    ->  .astype(float)
line 195:  .astype(np.int)      ->  .astype(int)     (GPU path)
line 273:  .astype(np.int)      ->  .astype(int)     (GPU path)
```

These are pure aliases (`np.int is int` was always true), so the change is semantically identical.
Mark each with a `DEVIATION` comment and record it in `external/README.md`.

### ⚠️ Blocker 2 — the algorithm is welded to file I/O

`P_MMF_CPU(lambd, args)` does three things in one function: loads `tmp/*.npy` + `dataset/*.inter`,
runs the allocation, then evaluates. You cannot call it directly on our data.

**Do not rewrite it.** Extract the **allocation loop only** — the `for t in range(T):` block that
maintains `mu_t`, `B_t` and appends to `result_x` (lines ~128-152) — into a function that
takes `(batch_UI, A, rho, K, T, eta, alpha, lambd)` and returns `result_x`. Keep every line inside
that loop identical; you are only changing where its inputs come from. Document it as a DEVIATION.

### What P-MMF needs from us

| Input | Source in this project |
|---|---|
| `trained_preference_scores` | `BaseScores.scores` (the NCF matrix) — note it applies `sigmoid()`; our NCF already outputs [0,1], so **skip the sigmoid or apply it consistently and say which** |
| provider of each item (`A`, `iid2pid`) | identity map — each item is its own provider, matching `Evaluator.providers_of_item` in `evaluation/evaluator.py` |
| `rho` (provider capacity share) | `(1 + 1/num_providers) * providerLen / sum(providerLen)`, where `providerLen` is the per-provider item count (all 1 under identity mapping) |
| `T` (batch size) | official default 256 — with identity providers and ~300 eval users, start with `T = len(eval_users)` and note it |
| `K` | `self.n_recommend` (30 here, not the official 10) |

### Adapter sketch — `baselines/pmmf.py`

```python
class PMMF(RerankerBaseline):
    name = "P-MMF"

    def __init__(self, lambd=..., eta=1e-3, alpha=0.1, T=256,
                 base_scores=None, n_recommend=30, seed=42):
        super().__init__(base_scores=base_scores, n_recommend=n_recommend, seed=seed)
        ...

    def fit(self, ratings_df, items_df):
        V, kept_users, items = self._build_relevance_matrix(ratings_df, list(self.base_scores.user_ids))
        # -inf breaks the argsort mask arithmetic -> use a finite floor, as fairrec.py does
        finite = V[np.isfinite(V)]
        V = np.where(np.isfinite(V), V, finite.min() - 1.0)

        A = np.eye(len(items))                 # identity provider map
        rho = ...                              # per the table above
        mod = _load_official()                 # importlib on external/pmmf/p_mmf.py
        result_x = mod.pmmf_allocate(V, A, rho, K=self.n_recommend, ...)

        self.allocation = {int(kept_users[t]): [int(items[j]) for j in result_x[t]]
                           for t in range(len(kept_users))}
```

**Config:** `configs/pmmf.yaml`, using the official argparse defaults —
`eta: 0.001`, `alpha: 0.1`, `Time: 256`, `topk: 10` (override to 30 and say so), `lambd` per the paper.

---

## 3. FairSort (TKDE 2024)

**Repo:** https://github.com/WuGL-CS/FairSort — branch `main`
**Paper:** *"FairSort: Learning to Fair Rank for Personalized Recommendations in Two-Sided
Platforms"*, IEEE TKDE, accepted Nov 2024.

**What it does:** re-ranks each user's list to trade off user-side fairness, provider-side fairness
and utility, subject to an **NDCG lower bound** — it will not degrade accuracy past a floor you set.

### Files to vendor

| File | Why |
|---|---|
| `FairSort_OffLine/FairSort_Offline.py` | the algorithm — `FairSortForUser()`, `FairSortForTheWhole()`, `getReSortNDCG()`, `refreshExposureAlloaction()`, `getFairliftFactorAndVar_Rate1/2()` |
| `FairSort_OffLine/FairSort_Utils.py` | helpers it imports (`load_variavle`, exposure/quality utilities) |

Use the **OffLine** variant — it matches our batch evaluation. `FairSort_OnLine/` is for streaming
and does not fit this pipeline.

Ignore `.idea/`, `.git.bfg-report/`, `Results/`, and the `TFROM_*.py` files at the repo root
(those are a *different* baseline — see §6).

### ⚠️ Blocker 1 — flat imports

`FairSort_Offline.py` does `import FairSort_Utils as Utils`, i.e. a same-directory import with no
package. Vendor **both files into the same directory** (`external/fairsort/`) and prepend that
directory to `sys.path` before loading, or the import fails.

### ⚠️ Blocker 2 — hardcoded pickle path (THE IMPORTANT ONE)

Inside `FairSortForTheWhole` (line 214):

```python
provider_quality = Utils.load_variavle(
    filename="../datasets/Temp_Value/TFROM_" + dataSetName + "_provider_quality.pkl")
```

It loads a **precomputed pickle that only exists for the authors' datasets** (amazon, ctrip,
google). There is no such file for MovieLens, so this line will crash.

**The fix is already in the repo:** the loop that *computes* `provider_quality` is sitting
commented out directly above that line. Uncomment it (or reimplement those exact lines) so the
quality vector is computed from our score matrix instead of loaded. Mark it as a DEVIATION —
you are restoring the authors' own computation, not inventing one.

### ⚠️ Blocker 3 — relative paths and CSV side effects

Several functions write results to `../datasets/...` and `Results/...` relative to the *current
working directory*. Either `chdir` into the vendored directory during the call, or pass absolute
paths. Do not let it write into `results/` — that is our output tree.

### What FairSort needs from us

| Parameter | Meaning | Source / value |
|---|---|---|
| `score` | user × item relevance | `BaseScores.scores` sliced to eval users |
| `sorted_score` | per-user item ids sorted by score | `np.argsort(-score)` |
| `K` | list length | `self.n_recommend` (30) |
| `λ` | fairness strength | sweep it — this is FairSort's main knob |
| `NDCG_low_bound` | accuracy floor | the paper's headline control; try 0.8–0.95 |
| `ratio` | fraction of the list to re-rank | [0, 1] |
| `gap` | λ search precision | small positive, e.g. 0.01 |
| `item_ProducerList`, `producerClassName` | item→provider table | build a one-column DataFrame mapping `item_id -> item_id` (identity providers) |

Because `NDCG_low_bound` and `λ` are explicit knobs, FairSort gives you a **fairness–accuracy
frontier from one model** — sweep them and plot the curve. That is a strong figure and worth doing.

**Config:** `configs/fairsort.yaml` with `lambda`, `ndcg_low_bound`, `ratio`, `gap`.

---

## 4. Wiring into the pipeline

Four small edits. Follow exactly what FairRec/CPFair already do.

**1. `baselines/__init__.py`** — export the new classes:
```python
from .pmmf import PMMF
from .fairsort import FairSort
__all__ = [..., "PMMF", "FairSort"]
```

**2. `compare_models.py`** (line 224) — three dicts must all be updated:
```python
BASELINE_ORDER  = ["FairRec", "FairRec+", "CPFair", "P-MMF", "FairSort"]
BASELINE_CLASSES = {..., "P-MMF": PMMF, "FairSort": FairSort}
BASELINE_CONFIG_STEM = {..., "P-MMF": "pmmf", "FairSort": "fairsort"}
```
`BASELINE_CONFIG_STEM` exists because display names contain characters (`+`, `-`) that do not
match config filenames. `build_models()` needs no change — it passes `base_scores` to everything.

**3. `configs/pmmf.yaml`, `configs/fairsort.yaml`** — official defaults, with a source comment
per value (see `configs/cpfair.yaml` for the format).

**4. `plot_results.py`** (line 44) — add colour / marker / linestyle entries and extend
`MODEL_ORDER`. Keep `"OMNI-BAR"` last and black; `LEGEND_LABELS` maps it to *"OMNI-BAR (Proposed)"*.

`main.py` needs **no change** — it already builds `BaseScores` from `R_hat` and passes it through.

---

## 5. Verifying it works

Run these in order. Do not skip step 2.

**1. Synthetic smoke test** — catches crashes in seconds, no dataset needed:
```python
import numpy as np, pandas as pd, sys; sys.path.insert(0, ".")
from baselines import BaseScores, PMMF
rng = np.random.default_rng(0)
users, items = list(range(1, 61)), list(range(101, 301))
bs = BaseScores(rng.random((60, 200)), users, items)
train = pd.DataFrame([(u, int(i), 4, 0) for u in users
                      for i in rng.choice(items, 20, replace=False)],
                     columns=["user_id", "item_id", "rating", "timestamp"])
items_df = pd.DataFrame({"item_id": items, "genres": [["Drama"]] * 200})
m = PMMF(base_scores=bs, n_recommend=30, seed=42); m.fit(train, items_df)
recs, _ = m.recommend_all(users, n=30, user_histories=train.groupby("user_id")["item_id"].apply(list).to_dict())
print("lists:", len(recs), "len:", {len(v) for v in recs.values()})
```

**2. Correctness invariants** — all four must hold, or the baseline is broken:

| Check | Requirement |
|---|---|
| List length | every user gets exactly `n_recommend` items |
| **History leak** | **zero** recommended items appear in that user's training history |
| Duplicates | no item appears twice in one list |
| Coverage | more than a handful of distinct items across all users |

A history leak means `_build_relevance_matrix`'s mask was bypassed — usually because the official
code re-sorts raw scores somewhere and re-admits masked items. FairRec had exactly this problem;
see how `baselines/fairrec.py::fit()` filters the final allocation against `seen`.

**3. Real ML-100K run** — cheap sanity check on 80 users:
```bash
EVAL_USER_LIMIT=80 DATASETS=ml-100k python -c "import main; main.main()"
```

**4. Sanity-check the numbers.** Both are *fairness* re-rankers, so expect:
- **Lower** Precision/NDCG than plain relevance ranking — that is the trade-off, not a bug
- **Higher** LongTailCoverage / lower ProviderGini than OMNI-BAR

For reference, measured on ML-100K with the same NCF scores:

| | Precision@10 | NDCG@10 | LongTailCoverage@10 |
|---|---|---|---|
| FairRec | 0.0738 | 0.1225 | **0.6525** |
| FairRec+ | 0.0675 | 0.1132 | — |
| CPFair | 0.1850 | 0.2380 | — |
| OMNI-BAR | ~0.10 | ~0.15 | 0.1330 |

If P-MMF or FairSort lands far outside this range — say Precision@10 near 0, or LongTailCoverage
below OMNI-BAR — something is wired wrong. Check the provider mapping first.

⚠️ **Metric keys are suffixed:** `Fairness@10`, `CatalogCoverage@10`, `DOPM@10` — *not* `Fairness`.
`res.get("Fairness", 0)` silently returns `0` and looks like a bug. It isn't.

---

## 6. Bonus available in these repos

Neither is required, but both are nearly free once the repo is vendored:

- **TFROM** (SIGIR'21, two-sided fairness) — eight `TFROM_*.py` variants at the FairSort repo root.
- **P-MMF's `oracle.py`** — the offline optimum, a legitimate upper-bound row for the fairness metric.
- **FairSort's `BaseLine/`** — its own re-implementations of CPFair, FairRec, Top-K, Random-K.
  Useful as a **cross-check**: if their CPFair roughly matches ours, both integrations are sound.

---

## 7. Quick reference

| | P-MMF | FairSort |
|---|---|---|
| Repo | XuChen0427/P-MMF (**branch `master`**) | WuGL-CS/FairSort (branch `main`) |
| Venue | WWW 2023 | IEEE TKDE 2024 |
| Fairness notion | Provider max-min (Rawlsian) | User + provider + utility, NDCG-bounded |
| Entry point | `P_MMF_CPU()` → extract the `for t in range(T)` loop | `FairSortForTheWhole()` |
| Main blocker | `np.int`/`np.float` removed in NumPy 2 | hardcoded `provider_quality.pkl` |
| Extra deps | none | none |
| Effort | medium — must extract the loop from file I/O | medium — must restore the commented-out quality computation |

Both are pure numpy/pandas. Neither needs a solver, a GPU, or training.

**Reference implementations in this repo:** `baselines/fairrec.py` (simplest — official code with
module-level globals) and `baselines/cpfair.py` (most complex — builds structured inputs, handles
groups, documents deviations). Read both before starting.


---

## 8. ⚠ AFTER INTEGRATION: the default parameters are no-ops on ML-100K

Measured on ML-100K, 60 eval users, all sharing the same NCF scores. The last row is a plain
top-K ranking of those scores with **no fairness at all**:

| Model | P@10 | NDCG@10 | LongTail@10 | CatCov@10 | Time |
|---|---|---|---|---|---|
| FairRec | 0.0850 | 0.1428 | **0.6550** | 0.2747 | 179 s |
| FairRec+ | 0.0800 | 0.1350 | **0.7000** | 0.2771 | 413 s |
| CPFair | 0.2017 | 0.2578 | 0.0383 | 0.1260 | 11 s |
| P-MMF (`genre`) | 0.2017 | 0.2579 | 0.0383 | 0.1260 | 60 s |
| FairSort | 0.2000 | 0.2496 | 0.0433 | 0.1302 | 182 s |
| **plain top-K (no fairness)** | **0.2017** | **0.2578** | **0.0383** | **0.1260** | — |

**CPFair and P-MMF(genre) reproduce plain top-K to four decimal places.** Their fairness terms are
not binding. FairSort is within noise of it. Only FairRec/FairRec+ genuinely re-rank.

This is the same lesson as the GNN baselines' epoch budgets: **defaults tuned on the authors'
datasets do not transfer to a 100K-interaction dataset.** Three fixes:

**CPFair — raise the epsilons.** The objective is
`maximize Σ(S·W) − uepsilon·(consumer gap) − iepsilon·(producer gap)`. With S ≈ 0.9 over
60 users × 50 candidates, the relevance term is ~10³ while the penalty at the official
`uepsilon=5e-6` / `iepsilon=5e-7` is ~10⁻³ — six orders of magnitude too small to matter. Sweep
both upward (try 1e-2 … 1e0) until the trade-off appears, and report the value used.

**P-MMF — use `provider_mode="item"`, not `genre`.** With ~19 genre providers the budget
`B_t = T·K·ρ` carries `(1 + 1/19)` slack and never binds, so the availability mask is always open
and the allocation degenerates to relevance ranking. With identity providers (1682) it **does**
bind — measured on 8 users: 68% top-10 overlap with plain top-K (i.e. a third of each list
changes) and 240 distinct items vs 178.
⚠ The cost is **~64 s/user** (≈5.4 h for 300 users), because `CPU_layer` builds a QP with one
constraint per provider. That is inherent to the method at this provider granularity, not a bug.

**FairSort — lower `ndcg_low_bound`.** At the shipped 0.9 the accuracy floor blocks nearly all
re-ranking. Sweep it down (0.9 → 0.5) to expose the trade-off; this is FairSort's headline knob and
sweeping it gives you a fairness–accuracy frontier from a single model.

**Do not report the default-parameter numbers as fairness baselines** — three of them are plain
relevance ranking wearing a fairness label, and a reviewer who checks will notice they match top-K
exactly.
