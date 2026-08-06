"""
SimGCL baseline.

Paper : Are Graph Augmentations Necessary? Simple Graph Contrastive Learning
        for Recommendation (SIGIR'22) — https://arxiv.org/abs/2112.08679
Code  : https://github.com/Coder-Yu/SELFRec (model/graph/SimGCL.py), the
        authors' own repository, vendored verbatim under ``external/selfrec``.
"""

from __future__ import annotations

from ._official import official_imports
from .selfrec_adapter import SELFREC_DIR, SelfRecAdapter, SelfRecConf


class SimGCL(SelfRecAdapter):
    name = "SimGCL"
    model_key = "SimGCL"

    def _build_model(self, conf: SelfRecConf, training_set: list, test_set: list):
        with official_imports(SELFREC_DIR):
            from model.graph.SimGCL import SimGCL as OfficialSimGCL

            return OfficialSimGCL(conf, training_set, test_set)
