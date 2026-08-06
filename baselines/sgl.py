"""
SGL baseline.

Paper : Self-supervised Graph Learning for Recommendation (SIGIR'21)
        https://arxiv.org/abs/2010.10783
Code  : https://github.com/Coder-Yu/SELFRec (model/graph/SGL.py), vendored
        verbatim under ``external/selfrec``. SELFRec's PyTorch port is used in
        place of wujcan/SGL (TensorFlow 1.x); see ``external/README.md``.
"""

from __future__ import annotations

from ._official import official_imports
from .selfrec_adapter import SELFREC_DIR, SelfRecAdapter, SelfRecConf


class SGL(SelfRecAdapter):
    name = "SGL"
    model_key = "SGL"

    def _build_model(self, conf: SelfRecConf, training_set: list, test_set: list):
        with official_imports(SELFREC_DIR):
            from model.graph.SGL import SGL as OfficialSGL

            return OfficialSGL(conf, training_set, test_set)
