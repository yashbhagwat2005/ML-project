# `external/` — vendored official baseline implementations

Everything in this directory is **third-party code copied verbatim from the
official repositories** of the corresponding papers. It is kept separate from
project code so its provenance is unambiguous. Do not refactor, optimize, or
"clean up" these files — the point of vendoring them is that the baselines are
the authors' own implementations.

The adapters that connect this code to the project's evaluation pipeline live in
`../baselines/` and are project code, not vendored code.

## Provenance

| Baseline | Upstream repository | Branch | Commit | Files vendored |
|---|---|---|---|---|
| FairRec | https://github.com/gourabkumarpatro/FairRec | `master` | `1d14c80` | `FairRec.py`, `FairRecPlus.py`, `baselines.py` |
| FairRec+ | https://github.com/gourabkumarpatro/FairRec | `master` | `1d14c80` | (same repo — `FairRecPlus.py`) |
| CPFair | https://github.com/rahmanidashti/CPFairRecSys | `main` | — | `fair_model.ipynb` → `cpfair/fair_model.py` |
| P-MMF | https://github.com/XuChen0427/P-MMF | **`master`** | `a388583` | `P-MMF.py` → `pmmf/p_mmf.py` |
| FairSort | https://github.com/WuGL-CS/FairSort | `main` | `e928d6a` | `FairSort_OffLine/{FairSort_Offline.py, FairSort_Utils.py}` |
| LightGCN | https://github.com/Coder-Yu/SELFRec | `main` | `5b02294` | `model/graph/LightGCN.py`, `conf/LightGCN.yaml`, plus the shared `base/`, `data/`, `util/` packages it imports |
| LightGCL | https://github.com/HKUDS/LightGCL | `main` | `5590453` | `model.py`, `utils.py`, `parser.py` |

### Papers

- FairRec / FairRec+ — https://arxiv.org/abs/2002.10764 (WWW 2020)
- CPFair — https://doi.org/10.1145/3477495.3531959 (SIGIR 2022)
- P-MMF — https://arxiv.org/abs/2303.06660 (WWW 2023)
- FairSort — https://arxiv.org/abs/2412.00424 (IEEE TKDE 2024)
- LightGCN — https://arxiv.org/abs/2002.02126 (SIGIR 2020)
- LightGCL — https://arxiv.org/abs/2302.08191 (ICLR 2023)

### Substituted source for LightGCN

The originally-listed `kuandeng/LightGCN` is TensorFlow 1.x, which has no build for
Python 3.12. SELFRec provides a maintained PyTorch implementation of the same paper
and is used instead. `HKUDS/LightGCL` is the authors' own code and is used directly.

### Renames

Two files could not keep their original names:

- `P-MMF.py` → `pmmf/p_mmf.py` — a hyphen is not a legal Python identifier, so
  the original name is not importable. Contents unchanged.
- CPFair ships its implementation inside `fair_model.ipynb`; the
  `fairness_optimisation()` cell is extracted verbatim into
  `cpfair/fair_model.py`.

---

## Patches applied

Every change below is mechanical and required to make the code **run** on this
environment. None alters an algorithm, an objective, a hyperparameter, or a
training loop. Each is marked with a `DEVIATION` comment at its site.

### `cpfair/fair_model.py`

1. **`k` was hardcoded to 10** inside `fairness_optimisation()`. This project
   builds lists of length 30 and evaluates at K = 5..30, so `k` is read from the
   module-level `K_RECOMMEND` instead. It is still assigned to a local `k` in the
   same place, because the original rebinds `k` in later `for k in V3/V4` loops
   and that scoping must be preserved.
2. **`user_idcg_i` was hardcoded to `7.137938133620551`** — the ideal DCG for
   k = 10 only. It is now computed from `k`:
   `sum(1/log2(i+2) for i in range(k))`.

### `pmmf/p_mmf.py`

1. **`np.int` / `np.float`** (4 sites) → `int` / `float`. Both aliases were
   removed in NumPy 1.24 and are a hard error on the NumPy 2.x this project runs.
   `np.int is int` was always true, so the change is semantically identical.
2. **`from cvxpylayers.torch import CvxpyLayer` made optional.** `cvxpylayers`
   depends on `diffcp`, which requires a C++ toolchain and does not build on
   Windows. It is used *only* by `GPU_layer` (the `--gpu=true` path). This
   project uses the CPU path, which the authors' own README documents as a
   first-class option (`python P-MMF.py --gpu=false`) and which needs only
   `cvxpy`. `GPU_layer` will fail if actually used.
3. **`pmmf_allocate()` added** (pure addition, appended at end of file). The
   official `P_MMF_CPU()` welds three things together: loading `tmp/*.npy` +
   `dataset/*.inter`, running the allocation, and evaluating it — so it cannot be
   called on another dataset. `pmmf_allocate()` is the **allocation loop only**,
   lifted verbatim from `P_MMF_CPU` (the `mu_t` / `B_t` / `result_x` block).
   Every line inside the loop is unchanged: the dual update, the availability
   mask, the argsort re-allocation, the momentum gradient, and the
   `compute_next_dual` call. Only the inputs are passed in rather than read from
   disk. `CPU_layer` and `compute_next_dual` are untouched.

### `fairsort/FairSort_Offline.py`

1. **`provider_quality` pickle load replaced by the authors' own computation.**
   The original loaded
   `"../datasets/Temp_Value/TFROM_<dataset>_provider_quality.pkl"`, a file
   shipped only for the authors' datasets (amazon / ctrip / google). It does not
   exist for MovieLens and the load crashes. The loop that *computes*
   `provider_quality` is the authors' own code, commented out directly above the
   load; it is restored verbatim (minus a per-user progress `print`).
2. **Per-user re-ranked lists are now collected** into a module-level
   `_fairsort_rerank_lists` dict. Purely additive: `FairSortForTheWhole()`
   returns only aggregate statistics (`row`) and discards the lists it produces,
   which would make the actual recommendations unreachable.

---

## Dependencies these add

| Package | Needed by | Notes |
|---|---|---|
| `mip` | CPFair | Free CBC solver bundled — **no Gurobi licence required** |
| `cvxpy` | P-MMF | Used by `CPU_layer` for the dual projection QP |
| `cvxpylayers` | P-MMF (GPU path only) | **Not installed / not required** — see patch 2 above |
| `numba` | LightGCN (SELFRec `util/algorithm.find_k_largest`) | |

---

## Runtime note for P-MMF

`CPU_layer` builds a quadratic program with **one constraint per provider** and
solves it once per user, so cost grows steeply with the provider count. Measured
on this machine:

| Providers | Time per user |
|---|---|
| 50 | ~0.10 s |
| 200 | ~0.31 s |
| 1682 | **~54 s** |

1682 is the ML-100K catalog size, i.e. what `provider_mode="item"` (identity
providers, matching `Evaluator.providers_of_item`) implies — roughly 4.5 h for
300 users. P-MMF was designed for datasets where providers are businesses or
sellers and are far fewer than items. `provider_mode="genre"` groups items by
primary genre (~19 providers) and is dramatically faster. **State which mode was
used when reporting results.**


---

## ⚠ .gitignore trap (fixed, but worth knowing)

`.gitignore` originally contained a bare `data/` pattern, intended to exclude the
downloaded MovieLens datasets. Git applies such a pattern at **any depth**, so it
also silently excluded `external/selfrec/data/` — the vendored SELFRec data package
that `LightGCN.py` imports as `data.data`.

The result: the package was never committed, and LightGCN failed with
`ModuleNotFoundError: No module named 'data.data'` for anyone cloning the repo.

The pattern is now anchored as `/data/`, which excludes only the top-level dataset
directory. If you vendor another project that ships a `data/` package, check
`git check-ignore -v <path>` before assuming it was committed.
