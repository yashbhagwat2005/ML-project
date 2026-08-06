"""
LightGCN baseline.

Paper : LightGCN: Simplifying and Powering Graph Convolution Network for
        Recommendation (SIGIR'20) — https://arxiv.org/abs/2002.02126
Code  : https://github.com/Coder-Yu/SELFRec (model/graph/LightGCN.py), vendored
        verbatim under ``external/selfrec``.

The original authors' repository (kuandeng/LightGCN) is TensorFlow 1.x, which
has no build for this Python version; see ``external/README.md``.
"""

from __future__ import annotations

from ._official import official_imports
from .selfrec_adapter import SELFREC_DIR, SelfRecAdapter, SelfRecConf


class LightGCN(SelfRecAdapter):
    name = "LightGCN"
    model_key = "LightGCN"

    def _build_model(self, conf: SelfRecConf, training_set: list, test_set: list):
        with official_imports(SELFREC_DIR):
            from model.graph.LightGCN import LightGCN as OfficialLightGCN

            return OfficialLightGCN(conf, training_set, test_set)
