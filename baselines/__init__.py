"""Baseline recommenders.

Every baseline here is a **two-sided fairness re-ranker** wrapping that paper's
official implementation (vendored verbatim under ``external/``). All three take
the same NCF relevance scores MSRS re-ranks, so the only difference between them
and MSRS is the re-ranking strategy.

    FairRec, FairRec+  -- Patro et al., WWW 2020
    CPFair             -- Naghiaei, Rahmani & Deldjoo, SIGIR 2022
    P-MMF              -- Xu et al., WWW 2023
    FairSort           -- Wu et al., IEEE TKDE 2024

Plus ``PureNCF``: the un-re-ranked base recommender, included as the reference
row so a re-ranker that does nothing can be identified as such.
"""

from ._reranker import BaseScores, RerankerBaseline
from .cpfair import CPFair
from .fairrec import FairRec, FairRecPlus
from .fairsort import FairSort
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
    "PureNCF",
]
