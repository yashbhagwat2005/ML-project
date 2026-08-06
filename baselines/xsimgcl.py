"""
XSimGCL baseline.

Paper : XSimGCL: Towards Extremely Simple Graph Contrastive Learning for
        Recommendation — https://arxiv.org/abs/2209.02544
Code  : https://github.com/Coder-Yu/SELFRec (model/graph/XSimGCL.py), the
        authors' own repository, vendored verbatim under ``external/selfrec``.
"""

from __future__ import annotations

from ._official import official_imports
from .selfrec_adapter import SELFREC_DIR, SelfRecAdapter, SelfRecConf


class XSimGCL(SelfRecAdapter):
    name = "XSimGCL"
    model_key = "XSimGCL"

    def _build_model(self, conf: SelfRecConf, training_set: list, test_set: list):
        with official_imports(SELFREC_DIR):
            from model.graph.XSimGCL import XSimGCL as OfficialXSimGCL

            return OfficialXSimGCL(conf, training_set, test_set)
