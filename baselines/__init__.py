"""
Baseline recommenders compared against MSRS.

Each class is a thin adapter over the official implementation of its paper —
see ``external/README.md`` for the source repository, commit, and provenance of
every vendored file.
"""

from .neumf import NeuMF
from .lightgcn import LightGCN
from .simgcl import SimGCL
from .xsimgcl import XSimGCL
from .sgl import SGL
from .lightgcl import LightGCL

__all__ = ["NeuMF", "LightGCN", "SimGCL", "XSimGCL", "SGL", "LightGCL"]
