# Stability-aware multi-stakeholder recommendation (KuaiRec)

This package implements the plan *Stability-Aware Multi-Stakeholder Recommendation* and holds
the code behind the paper in `paper/`.

- **Providers.** Providers are a strategic population. Each one is honest or cheats, and they
  update their choice by imitation dynamics.
- **Search.** NSGA-II searches a three-weight ranking policy. It is constrained so that honest
  behaviour is stable (an ESS).
- **Selection.** Nash bargaining picks the policy to deploy from the front.

Repository-wide context is in `../AGENTS.md`. The numbers are in `../docs/RESULTS.md`.

## Run (from the repository root)

```bash
python -m stability.experiment prepare      # KuaiRec + MF, cached to data/kuairec/prepared.npz
python -m stability.experiment dynamic      # all methods x seeds x rounds (resumable: finished runs are skipped)
python -m stability.experiment static       # round-0 hypervolume, plain vs stability-aware (H3)
python -m stability.experiment heatmap      # theory vs simulation, optimiser off (H4, H5)
python -m stability.experiment report       # summary table, Wilcoxon + Holm, figures
python -m stability.extra_metrics           # extra metrics by replaying the logged policies
python -m stability.calibrate               # delta, q, a, f from KuaiRec -> configs/stability_calibrated.yaml
python -m stability.theory_check run        # 900-run theory check (default + calibrated)
python -m stability.theory_check report
python -m stability.make_paper_assets       # paper/figures + paper/tables
python -m pytest stability -q               # 18 tests, synthetic data only
```

`experiment.py` takes `--config`, `--seeds`, `--rounds`, `--methods`, `--workers` and `--out`.
Job errors go to `errors.log` in the output folder, and the pool keeps running.

The data must be at `data/kuairec/KuaiRec 2.0/data/` (`small_matrix.csv`, `big_matrix.csv`,
`item_daily_features.csv`). Download KuaiRec 2.0 from the official project page.

## Files

| File | Plan section | Contents |
|---|---|---|
| `data.py` | 7.2 | KuaiRec loading; r = min(watch_ratio, 2)/2; MF on the big matrix; authors as providers |
| `sim.py` | 3, 4 | observed / true scores, detector, scores, top-K, exposure, payoffs, Gini, true NDCG, Fermi imitation |
| `theory.py` | 5 | closed-form margin, P\* (Prop. 2), Prop. 3, frozen-exposure simulation |
| `optim.py` | 6.1–6.4 | margins M_now / M_inv, pymoo problem (variant A: constraint; variant B: objective), Nash / knee selection |
| `loop.py` | 6.5 | round loop for every method, common random numbers per seed |
| `experiment.py` | 9 | runner, static HV, heatmap, summaries, significance, plots |
| `extra_metrics.py` | 9 | replay of the logged policies (self-checked) → cheater exposure, satisfied rate, collapse round, ... |
| `calibrate.py` | 7.4 | δ, q from KuaiRec gaps; a, f from an out-of-fold logistic detector, with f ≤ 0.2 |
| `theory_check.py` | 9.4 | closed form and imitation drift (Prop. 4) against simulation on a 9 × 10 grid, 5 seeds, 100 rounds |
| `make_paper_assets.py` | – | every figure and table in the paper |
| `make_report.py` | – | older explanatory PDF; predates calibration; needs `pymupdf` |
| `test_stability.py` | – | 18 unit tests |

## Methods

| Name | Role |
|---|---|
| `nsga2_stability` | **proposed**, variant A: the margin is a constraint |
| `nsga2_stability_objective` | variant B: the margin is an objective |
| `nsga2_plain`, `nsga3_plain`, `moead_plain` | plain MOEAs with no honesty term |
| `nsga2_fixed_penalty` | w3 = 1; only w1 and w2 are searched |
| `weighted_sum` | 5³ grid, equal weights on the normalised objectives |
| `relevance_only` | w = (1, 0, 0) |
| `oracle` | plain NSGA-II that ranks on true quality; an upper bound |

Ablations: `nsga2_stability_now`, `nsga2_stability_inv`, `nsga2_stability_knee`.

## Modelling choices (all in code, easy to change)

- **MF:** PyTorch MF with biases and sigmoid output, trained with squared loss on
  min(watch_ratio, 2)/2 from the big matrix. 64 factors, 10 epochs, L2 only on each batch's
  rows (`mf_reg`). The output ŝ is in [0, 1], the same scale as r.
- **Policy score:** w1·norm(observed score) + w2·(boost for providers under-exposed last
  round) − w3·(detector flag).
- **Detector:** flags every provider each round. Non-strategic providers are honest, so they
  are flagged with probability f.
- **Common random numbers:** within a seed, every method sees the same strategic set,
  starting strategies, detector draws and imitation draws.
- **Margins:** R = 3 detector draws, shared across all candidate policies in a round. The
  invasion profile flips a random ε share of strategic providers to cheat. If everyone plays
  one strategy, M_now is undefined and only the invasion margin is used.
- **NSGA-III / MOEA/D:** Das–Dennis reference directions, 8 partitions (45 directions).
- **Calibration:** done (`calibrate.py`). However, the main comparison uses the plan's
  defaults in `configs/stability.yaml`. The calibrated values in
  `configs/stability_calibrated.yaml` are used only by `theory_check.py`.
- **Not implemented:** the FairRec / Nash-social-welfare baseline from plan 9.2.
