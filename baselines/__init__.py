"""Baseline recommenders.

Every baseline here is a **two-sided fairness re-ranker** wrapping that paper's
official implementation (vendored verbatim under ``external/``). All three take
the same NCF relevance scores OMNI-BAR re-ranks, so the only difference between them
and OMNI-BAR is the re-ranking strategy.

    FairRec, FairRec+  -- Patro et al., WWW 2020
    CPFair             -- Naghiaei, Rahmani & Deldjoo, SIGIR 2022
    P-MMF              -- Xu et al., WWW 2023
    FairSort           -- Wu et al., IEEE TKDE 2024

Plus two **learners** (not re-rankers), which train their own embeddings from the
interaction graph rather than re-ordering NCF scores:

    BPR (BPR-MF)       -- Rendle et al., UAI 2009
    NeuMF (NCF)        -- He et al., WWW 2017
    LightGCN           -- He et al., SIGIR 2020
    LightGCL           -- Cai et al., ICLR 2023

And ``PureNCF``: the un-re-ranked base recommender, included as the reference
row so a re-ranker that does nothing can be identified as such.
"""

from ._reranker import BaseScores, RerankerBaseline
from .bpr import BPR
from .cpfair import CPFair
from .fairrec import FairRec, FairRecPlus
from .lightgcl import LightGCL
from .neumf import NeuMF
from .lightgcn import LightGCN
from .fairsort import FairSort
from .moea_miae import MOEAMIAE
from .pmoea import PMOEA
from .purencf import PureNCF
from .pmmf import PMMF

__all__ = [
    "BaseScores",
    "RerankerBaseline",
    "FairRec",
    "FairRecPlus",
    "CPFair",
    "PMMF",
    "FairSort",
    "MOEAMIAE",
    "PMOEA",
    "PureNCF",
    "LightGCN",
    "LightGCL",
    "BPR",
    "NeuMF",
]
