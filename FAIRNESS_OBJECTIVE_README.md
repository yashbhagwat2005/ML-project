# Adding a Fairness Objective Back Into OMNI-BAR

**Audience:** the developer (or AI assistant) re-introducing a fairness objective into the OMNI-BAR
genetic algorithm.

> ## ✅ STATUS: DONE — CAPE is now the third objective
> OMNI-BAR runs a **3-objective** NSGA-II over **DOPM**, **Serendipity** and **CAPE**
> (Capacity-Aware Progressive Exposure equity, `fairness.py`), per the CAPE report
> (August 2026). This document is kept as the record of *why* the previous objective was
> removed and what contract a replacement must satisfy — CAPE satisfies all of it.
>
> Measured on ML-100K (12 users, 40 generations), within-front correlations:
>
> | | old HDB objective | **CAPE** |
> |---|---|---|
> | DOPM ~ fairness | **+0.559** (redundant) | **−0.627** (genuine conflict) |
> | mean front size | 2453 / 4745 = 51.7% | **50.0 / 50 = 100%** |

**Historical state (before CAPE):** OMNI-BAR ran a 2-objective NSGA-II over DOPM and Serendipity
after the original HDB x GEP x Quality objective was removed. This document tells you exactly
where the integration points are, what contract a fairness objective must satisfy, and which
mistakes the previous version made.

Everything below refers to files in this directory (`recommender-systems/`).

---

## 0. TL;DR checklist

To add objective `f3`:

1. Write your fairness model class (suggested: replace the body of `fairness.py`).
2. `genetic_algorithm.py` — 6 edits (§3).
3. `main.py` — 5 edits (§4).
4. `pareto3d.py` — restore the 3D plot, or leave it 2D (§5).
5. **Invalidate the OMNI-BAR cache** or nothing will re-run (§6). ← most common mistake
6. Decide whether `evaluation/metrics.py::fairness` should match your objective (§7).
7. Validate against §8 before running the full experiment.

---

## 1. What OMNI-BAR currently does

Pipeline, per user (see `main.py::run_msrs_pipeline`):

```
NCF scores  →  top-200 candidate pool   (ncf_inference.get_pure_signal)
            →  1000 roulette variants   (weighted_roulette.py)
            →  PSNR sweet-spot filter   (psnr_filter.py, keeps 10th–90th pct ≈ 80%)
            →  seeds NSGA-II population (genetic_algorithm.py)
            →  compromise programming picks ONE list from the Pareto front
```

Current objectives (both **maximized**, negated internally because pymoo minimizes):

| | Objective | Computed by |
|---|---|---|
| `f1` | mean DOPM over the 30 recommended items | `dopm.DOPMRecommender.calculate_dopm` |
| `f2` | mean Serendipity over the 30 items | `serendipity.SerendipityModel.calculate_serendipity` |

**Do not modify DOPM or serendipity.** They are validated and in use.

---

## 2. Why the previous fairness objective was removed — READ THIS FIRST

The old objective was

```
F(C) = (1/N) · Σ_{i∈C}  HDB(i) × GEP(i) × Quality(i)

HDB(i)     = 2·N_i·S_i / (N_i + S_i + ε)      # harmonic mean of DOPM and Serendipity
GEP(i)     = 1 − rating_count(i) / max_rating_count
Quality(i) = avg_rating(i) / 5
```

It was removed for four measured reasons. **Your replacement must avoid all four.**

### 2a. `HDB` was a function of the other two objectives
`f3 = g(f1, f2)`. In Pareto optimization, if `g` increases in both arguments then dominance in
2D implies dominance in 3D — the third objective adds *no* dominance information.

Measured on 4,745 real non-dominated solutions from a 100-user run:

| within-front correlation | old fairness | HDB version |
|---|---|---|
| DOPM ~ fairness | −0.479 (healthy tension) | **+0.559** (redundant) |
| non-dominated solutions retained | 4,745 (100%) | **2,453 (51.7%)** |

Introducing it **collapsed the Pareto front by ~48%**.

### 2b. `GEP` was byte-identical to a term already inside serendipity

```python
# fairness.py (old)          gep = 1.0 - (rating_count / self.max_rating_count)
# serendipity.py:290         return float(1.0 - (pop_i / pop_max))
```

Both read `data.item_popularity`, and `data.pop_max == max(item_popularity.values())`.
Serendipity already multiplies by this factor. **Any pure function of item popularity is
rank-identical (Spearman = 1.0) to serendipity's novelty term** — log-scaling does not fix this.

### 2c. `Quality` is a popularity signal in disguise

Measured on ML-100K:

```
corr(popularity, avg_rating) = 0.430   (Spearman 0.503)
mean avg_rating — HEAD items : 3.649
mean avg_rating — TAIL items : 2.933
```

`Quality = avg_rating/5` therefore *penalizes* long-tail items by ~20%, multiplicatively.
Also, 22.8% of items have ≤5 ratings, so their `avg_rating` is unreliable — and 10 items with
`avg = 5.0` from ≤5 raters scored a perfect 1.0.

**If you keep a quality term, use Bayesian shrinkage:**

```
Quality(i) = (v_i/(v_i+m)) · (r̄_i/5) + (m/(v_i+m)) · (C/5)
   v_i = rating count,  m = 25,  C = 3.530  (ML-100K global mean rating)
```

### 2d. The normalization contradicted the spec
The design doc said DOPM/serendipity were *"globally normalized to [0,1]"*. The code called
`normalize_to_unit()` on **only the ~30 items in the current chromosome**, so every list had at
least one item at exactly 1.0 by construction. A list of poor items was rescaled identically to a
list of excellent ones. If you normalize, normalize **globally, once, in `fit()`**.

---

## 3. `genetic_algorithm.py` — 6 edits

### 3.1 Constructor signature — line ~119
```python
# FROM
def __init__(self, user_idx, candidate_pool, ncf_scores, dopm_recommender, serendipity_model, user_history, N=10):
# TO
def __init__(self, user_idx, candidate_pool, ncf_scores, dopm_recommender, serendipity_model, fairness_model, user_history, N=10):
```
and store it: `self.fairness_model = fairness_model`

### 3.2 Objective count — line ~138
```python
n_obj=2,   →   n_obj=3,
```

### 3.3 `_evaluate()` — line ~145
Add the `f3` array and populate it inside the existing per-individual loop:
```python
        f1 = np.zeros(pop_size)
        f2 = np.zeros(pop_size)
        f3 = np.zeros(pop_size)                                    # ADD
        ...
            f2[p] = -np.mean(ser_scores)
            # 3. Fairness  (NEGATED — pymoo minimizes)             # ADD
            f3[p] = -self.fairness_model.compute_fairness(actual_movies, self.user_idx)
```

> **Sign convention:** all objectives are *maximized*, so every `f` is stored negated.
> If your fairness score is "lower is better", negate it twice (i.e. don't negate).

> **Argument choice:** the signature above (`chromosome, user_idx`) is recommended —
> a fairness objective that does **not** need `dopm_scores_dict`/`serendipity_scores_dict`
> is structural proof you have avoided mistake §2a.

### 3.4 Objective stacking — line ~168
```python
out["F"] = np.column_stack([f1, f2])   →   np.column_stack([f1, f2, f3])
```

### 3.5 Runner signature + problem construction — lines ~170 and ~187
```python
def run_nsga2_optimization(user_idx, candidate_pool, ncf_scores, dopm_recommender,
                           serendipity_model, fairness_model, user_history,   # ADD fairness_model
                           initial_population_variants, N=10, pop_size=50, n_generations=500):
```
and in the `RecommendationProblem(...)` call add `fairness_model=fairness_model,`.

### 3.6 Pareto metrics — line ~266
```python
        pareto_metrics.append({
            "dopm": float(-f[0]),
            "serendipity": float(-f[1]),
            "fairness": float(-f[2]),        # ADD
        })
```

**No change needed** to `OrderCrossover`, `ReplacementMutation`, `SortByScoreRepair`, or the
compromise-programming selection at line ~252 — it is dimension-agnostic and already
normalizes each objective before taking the distance to the ideal point.

---

## 4. `main.py` — 5 edits

| Line | Change |
|---|---|
| imports (~line 53) | add `from fairness import FairnessObjective` |
| `initialize_shared_models` (~208) | build + `fit()` your model; return **3** models |
| `return dopm_model, serendipity_model` (~221) | → `return dopm_model, serendipity_model, fairness_model` |
| `run_msrs_pipeline(...)` def (~246) | add `fairness_model` parameter |
| `run_nsga2_optimization(...)` call (~334) | add `fairness_model=fairness_model,` |
| `get_or_run_msrs(...)` def (~374) + call (~391) | thread `fairness_model` through |
| `run_dataset` (~441–443) | unpack 3 models, pass to `get_or_run_msrs` |

Anything precomputable (per-item constants, per-user genre distributions) belongs in
`fit()`, called **once** in `initialize_shared_models` — **never inside `_evaluate`**, which
runs `pop_size × n_generations` = 5,000 times per user.

---

## 5. `pareto3d.py`

Currently a **2D** DOPM-vs-Serendipity plot: `generate_msrs_pareto_front()`, output
`pareto_msrs_<dataset>.png`.

With a third objective you may restore the 3D version (`git log` has it) — re-add
`from mpl_toolkits.mplot3d import Axes3D`, read `sol["fairness"]` as the z-axis, and use
`fig.add_subplot(111, projection="3d")`. `_non_dominated_mask()` is already dimension-agnostic
and needs no change.

Update the call site in `main.py` (~line 449) if you rename the function.

---

## 6. ⚠ Invalidate the OMNI-BAR cache — most common mistake

`get_or_run_msrs()` **loads cached predictions and skips the GA entirely** if this file exists:

```
results/<dataset>/predictions/omnibar_recommendations.json
```

If you do not remove it, your new objective **will never run** and you will silently evaluate the
old results. Also delete `omnibar_pareto_fronts.json` (its cached entries lack a `fairness` key).

```powershell
cd "C:\yash\ML\will this work\recommender-systems"
Move-Item results\ml-100k\predictions\omnibar_recommendations.json results\ml-100k\predictions\omnibar_recommendations.bak
Move-Item results\ml-100k\predictions\omnibar_pareto_fronts.json  results\ml-100k\predictions\omnibar_pareto_fronts.bak
```

---

## 7. The evaluation metric is a SEPARATE thing

There are two unrelated "fairness" quantities. Do not confuse them.

| | GA objective | Evaluation metric |
|---|---|---|
| File | `fairness.py` (this document) | `evaluation/metrics.py::fairness` (line ~193) |
| Scope | OMNI-BAR only, drives the search | **All 7 models**, scored identically |
| Formula | yours | genre-distribution deviation vs the global distribution (Eq. 7) |
| Registered in | — | `SYSTEM_METRICS`, `REPORTED_METRICS` (`evaluation/stakeholder_metrics.py:54,59`) |

**Known issue with the reported metric:** it spans only 0.9629–0.9687 across all seven models
(no discriminative power), because it penalizes a user's recommendations for deviating from the
*global* genre distribution, weighted by that user's *own* genre preference — i.e. it penalizes
personalization. If you want it to measure something useful, the standard fix is **calibration**
(Steck, *Calibrated Recommendations*, RecSys 2018):

```
Fairness(u, C) = 1 − JSD( P_genres(C) ‖ P_genres(history_u) )
```

`jensen_shannon_divergence()` already exists in `evaluation/stakeholder_metrics.py` (line ~118),
is base-2 and bounded [0,1]. This is also a good candidate for the **GA objective** itself: it is
independent of DOPM/serendipity, it is **non-separable** (depends on the whole list, so the GA is
genuinely justified), and it creates real tension — calibration pulls toward the user's familiar
genre mix while DOPM/serendipity push away.

Changing the evaluation metric affects **all 7 models**, so re-run the full comparison, not just OMNI-BAR.

---

## 8. Validation before the full run

Run these **before** committing to a multi-hour experiment.

### 8.1 Smoke test on 3 users (writes nothing to `results/`)
```python
import sys; sys.path.insert(0, ".")
import main as M
from data_loader import MovieLensData
from dataset_linker import DatasetLinker
from ncf_inference import load_trained_model
from ncf_trainer import model_path

data = MovieLensData(dataset="ml-100k"); M.build_canonical_split(data, 0.2)
model = load_trained_model(data, save_path=model_path("ml-100k"))
R = M.generate_full_r_hat(model, data.n_users, data.n_items)
dopm, seren, fair = M.initialize_shared_models(data, DatasetLinker())
recs, fronts, stats = M.run_msrs_pipeline(data, R, [0, 1, 2], dopm, seren, fair)

k = list(fronts)[0]
print("objective keys:", list(fronts[k][0].keys()))   # expect dopm, serendipity, fairness
print("front size:", len(fronts[k]))                  # expect > 20; if ~1, objectives are degenerate
```

### 8.2 Independence check — the one that matters
Your objective must **not** be a function of the other two.

```python
import pandas as pd, numpy as np
df = pd.DataFrame([s for f in fronts.values() for s in f])
print(df.corr().round(3))
```
- `dopm ~ fairness` should be **negative** (a real trade-off). If it is strongly **positive**
  (≈ +0.5), you have rebuilt mistake §2a.
- Front size should hold near the 2-objective baseline, not halve.

**Verified 2-objective baseline** (users 0–2, `OMNIBAR_GENERATIONS=100`) — reproduce this *before*
your change, then compare after:

```
objective keys: ['dopm', 'serendipity']
front size:     38          (user 0)

              dopm  serendipity
dopm         1.000       -0.333
serendipity -0.333        1.000
```

DOPM and serendipity genuinely conflict (r = −0.333). A healthy 3-objective front keeps that
negative and adds a fairness column that is **not** strongly positive with either.

### 8.3 Discrimination check
After a full run, `Fairness@10` should **spread** across the 7 models in
`results/ml-100k/tables/`. If everything sits within ~0.01, the metric is not measuring anything.

### 8.4 Popularity sanity check
OMNI-BAR currently recommends **87.0% head items** (more than plain NeuMF at 81.1%), partly because
the old Quality term rewarded popularity. After your change, check that this does not get worse.

---

## 9. Known constraints (not bugs to fix here)

- **`ncf_inference.py:9` hardcodes `CANDIDATE_POOL = 200`.** `get_pure_signal()` caps there, so
  `OMNIBAR_CANDIDATE_POOL` in `main.py` can only *shrink* the pool — setting it to 1000 silently does
  nothing. OMNI-BAR is therefore a **re-ranker over the top-200 NCF items**, and 62.8% of that pool is
  head items, capping `LongTailCoverage` at **37.2%** no matter what the objectives do.
- **All current objectives are separable** (a mean of independent per-item scores). Formally,
  maximizing such a mean over a fixed-size subset is solved exactly by taking the top-N by that
  score — so a GA is not strictly required. A **list-level** term (ILD, genre entropy, calibration)
  makes the search genuinely necessary and is worth adding for that reason alone.
- **PSNR filtering accepts exactly 80.0% of variants for every user** — a 10th–90th percentile
  window is a fixed-quantile cut by construction, not an adaptive quality gate. Diagnostics are
  written to `results/<dataset>/psnr_filter_stats.json`.

---

## 10. Running the experiment

```powershell
cd "C:\yash\ML\will this work\recommender-systems"
$env:DATASETS = "ml-100k"
$env:OMNIBAR_GENERATIONS = "100"
$env:EVAL_USER_LIMIT = "300"      # omit for all 920 users (~17h)
python -u main.py > run.log 2>&1
```

Runtime ≈ **65 s/user** for OMNI-BAR, plus ~1 h for the six baselines. Outputs land in
`results/ml-100k/` → `figures/` (13 comparison plots), `tables/` (incl.
`all_metrics_ml-100k.csv`, `significance_ml-100k.csv`), `predictions/`.

Useful env vars: `OMNIBAR_POP_SIZE` (50), `OMNIBAR_VARIATIONS` (1000), `OMNIBAR_PARETO_SAMPLE` (100).

**Note:** the baselines are now FairRec, FairRec+ and CPFair — two-sided fairness re-rankers with
no training loop, so there is no epoch budget to tune. See the main `README.md`.
