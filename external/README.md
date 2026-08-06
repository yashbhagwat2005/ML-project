# `external/` — vendored official baseline implementations

Everything in this directory is **third-party code copied verbatim from the
official repositories** of the corresponding papers. It is kept separate from
project code so its provenance is unambiguous. Do not refactor, optimize, or
"clean up" these files — the point of vendoring them is that the baselines are
the authors' own implementations.

The adapters that connect this code to the project's evaluation pipeline live in
`../baselines/` and are project code, not vendored code.

## Provenance

| Baseline | Upstream repository | Commit | Files vendored |
|---|---|---|---|
| LightGCN | https://github.com/Coder-Yu/SELFRec | `5b02294` | `model/graph/LightGCN.py`, `conf/LightGCN.yaml` |
| SGL | https://github.com/Coder-Yu/SELFRec | `5b02294` | `model/graph/SGL.py`, `conf/SGL.yaml` |
| SimGCL | https://github.com/Coder-Yu/SELFRec | `5b02294` | `model/graph/SimGCL.py`, `conf/SimGCL.yaml` |
| XSimGCL | https://github.com/Coder-Yu/SELFRec | `5b02294` | `model/graph/XSimGCL.py`, `conf/XSimGCL.yaml` |
| LightGCL | https://github.com/HKUDS/LightGCL | `5590453` | `model.py`, `utils.py`, `parser.py` |

Shared SELFRec infrastructure imported by the four SELFRec models is vendored
alongside them: `base/{recommender,graph_recommender,torch_interface}.py`,
`data/{data,graph,ui_graph,augmentor,loader}.py`, and
`util/{sampler,loss_torch,algorithm,conf,evaluation,logger,structure}.py`.

### Papers

- LightGCN — https://arxiv.org/abs/2002.02126
- SGL — https://arxiv.org/abs/2010.10783
- SimGCL — https://arxiv.org/abs/2112.08679
- XSimGCL — https://arxiv.org/abs/2209.02544
- LightGCL — https://arxiv.org/abs/2302.08191
- NeuMF / NCF — https://arxiv.org/abs/1708.05031

## Substitutions

Two of the originally-requested repositories cannot run on this environment
(Python 3.12), so a functionally equivalent official source was used instead:

- **LightGCN**: https://github.com/kuandeng/LightGCN is TensorFlow 1.x
  (session/placeholder API). TF 1.x has no build for Python 3.12 — pip offers
  only TF >= 2.16. SELFRec's PyTorch `LightGCN.py` is used instead: same paper,
  actively maintained, and the same framework as the other three SELFRec models.
- **SGL**: https://github.com/wujcan/SGL pins `tensorflow==1.12.3`,
  `numpy==1.16.4`, and `pandas==0.17` — none of which build on Python 3.12.
  SELFRec's PyTorch `SGL.py` is used instead, configured as SGL-ED
  (`aug_type: 1`, edge dropout), the paper's primary variant.
- **NeuMF**: https://github.com/hexiangnan/neural_collaborative_filtering is
  Theano + Keras 1.x. Theano fails to build on Python 3.12
  (`configparser.SafeConfigParser` was removed), and the Keras 1 API it uses
  (`Merge`, `keras.initializations`) no longer exists. This project's own
  `ncf_model.NeuMF` — the same GMF + MLP fusion architecture described in the
  paper — is wrapped as the NeuMF baseline instead. It therefore lives in
  `../ncf_model.py`, not here.

## The only modification made to vendored files

Every upstream file calls `.cuda()` unconditionally. This project runs on a
CPU-only PyTorch build, so those calls raise `RuntimeError` immediately and no
baseline could train at all. The single mechanical change applied is:

- SELFRec models: `.cuda()` → `.to(DEVICE)`, with `from util.device import DEVICE`
  added. `util/device.py` is a new shim file (clearly marked as such) that
  resolves to CUDA when available and CPU otherwise.
- LightGCL: `.cuda(torch.device(x))` → `.to(torch.device(x))`. These files
  already carried a `device` variable, so no shim was needed.

No architecture, loss function, hyperparameter, propagation math, or training
loop was altered. `git diff` against the upstream files shows only the lines
above.

## Compatibility note

These repos use `torch.sparse.FloatTensor`, which is deprecated in modern
PyTorch but still functional (it emits a `UserWarning`). Verified working on
torch 2.12 along with `torch.sparse.mm`, `torch.spmm`, and `torch.svd_lowrank`
on sparse input. The warning is expected and harmless.
