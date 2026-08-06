"""
ADAPTATION SHIM — not part of the original SELFRec repository.

The upstream SELFRec models call ``.cuda()`` unconditionally. This project runs
on a CPU-only PyTorch build, where those calls raise. The only modification made
to the vendored model files is replacing each ``.cuda()`` with ``.to(DEVICE)``,
where DEVICE resolves to CUDA when it is actually available and CPU otherwise.

No model architecture, loss, hyperparameter, or training-loop logic is changed.
"""

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
