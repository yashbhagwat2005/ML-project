# BARGAIN-Rec: game-theoretic list bargaining (MovieLens-100K)

Three players bargain over one user's top-K list. The candidates are the 200 best unseen
items by the shared NCF model, the same pool as OMNI-BAR and the KS selector.

| Player | Utility of a list | Source |
|---|---|---|
| consumer | mean DOPM (personalised genre novelty) | `dopm.py` |
| producer | mean serendipity (BERT review embeddings) | `serendipity.py` |
| system | mean NCF accuracy score | `ncf_inference.py` |

## How it works

- **Policy.** The method optimises a ranking policy P: N candidates × K slots, every slot
  filled once, no item used more than once. The deterministic lists are the corners of this
  set.
- **Utilities.** Every utility is a list mean, so it is linear in P. The best list for any
  weighted sum of utilities is therefore an exact assignment problem, solved by the
  Hungarian algorithm.
- **Disagreement point (`adversarial`, the default).** d_k is player k's utility when the
  other two players maximise their own sum. `reservation` and `popularity` are also
  implemented.
- **Two solutions.**
  - **Nash** maximises Σ w_k log(U_k − d_k), with equal weights.
  - **KS** maximises the soft-min of the normalised gains (U_k − d_k)/(ideal_k − d_k), with
    temperature τ = 0.01.
- **Solver.** Frank–Wolfe with the Hungarian oracle, so feasibility is exact.
  `method: mirror` is the older Sinkhorn mirror ascent. It is slower and is not used.
- **Final list.** The optimal policy is decoded to the max-mass assignment, then sorted by NCF
  score. The Nash optimum can be a mixed policy, so near-tied candidates can swap in the
  rounding.

## Files

| File | Contents |
|---|---|
| `problem.py` | `ListProblem(values (B,N,3), K, order_score)`: utilities and linear weights |
| `solvers.py` | Frank–Wolfe / mirror ascent, Nash and KS objectives, ideal/minimum/disagreement points, `solve_bargaining` |
| `sinkhorn.py` | doubly stochastic projection, uniform start, Hungarian decoding |
| `setup_ml100k.py` | the shared split, NCF matrix and candidate pool (as in `main.py`) |
| `run_bargain_ml100k.py` | **main runner**: solves Nash + KS per user in parallel, evaluates at K = 5..30, merges cached baselines from `results/ml-100k_ks50u/` |
| `plot_topn.py`, `plot_bargain.py` | metric-vs-Top-N plots / bar and trade-off plots |
| `run_ks_ml100k.py` | regenerates OMNI-BAR KS picks through the full pipeline (not needed for the final run) |
| `test_gametheory.py` | 18 tests on toy problems, no data needed (~2 min) |

## Run

```bash
python -m gametheory.run_bargain_ml100k --config configs/gametheory.yaml --users 40
python -m gametheory.plot_topn --run results/ml-100k/gametheory/bargain_k30
python -m pytest gametheory -q
```

This needs `data/ml-100k`, the IMDb embeddings in `data/`, `saved_model/ncf_model.pt` and
the cached run `results/ml-100k_ks50u/`. The results and headline numbers are in
`docs/RESULTS.md`.
