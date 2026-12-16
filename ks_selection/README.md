# KS selector: Kalai–Smorodinsky selection from OMNI-BAR Pareto fronts

OMNI-BAR's NSGA-II returns a Pareto front of lists for each user. This package picks one list
per front with the Kalai–Smorodinsky (KS) bargaining solution:

1. Normalise each objective between the front's nadir and ideal points.
2. Pick the list that maximises the smallest normalised gain.

"Robust" KS uses percentile nadir and ideal points instead of the extremes. Nothing is
re-optimised: the selector works on saved fronts.

It also compares six other pickers on the same fronts: closest-to-ideal (OMNI-BAR's original
rule), knee point, max hypervolume contribution, Nash bargaining and equal-weight sum. It runs
an IIA probe too: remove the solution that defines one player's ideal and check whether the
pick changes.

| File | Contents |
|---|---|
| `core.py` | normalisation, strict and robust KS, tie-breaking, warnings |
| `baselines.py` | the other selection rules |
| `config.py` | loads `configs/ks_selection.yaml` |
| `plotting.py` | per-front plots |
| `__main__.py` | CLI (see below) |
| `test_ks_selection.py` | 16 tests |

```bash
python -m ks_selection --front results/ml-100k_ks50u/predictions/omnibar_pareto_fronts.json \
    --config configs/ks_selection.yaml --out results/ml-100k/ks_selection
python -m pytest ks_selection -q
```

Integration with the pipeline:
- `main.py` reads each user's finished front a second time with the KS selector when
  `KS_SELECTION=1` (the default). The search itself does not change.
- The KS list is evaluated as a separate model, "OMNI-BAR (KS)", next to the
  closest-to-ideal "OMNI-BAR".
- `compare_models.py` adds the head-to-head tables. The 40-user run is in `results/ml-100k_ks50u/`.
