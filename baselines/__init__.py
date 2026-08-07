"""Baseline recommenders.

Every baseline here is a **two-sided fairness re-ranker** wrapping that paper's
official implementation (vendored verbatim under ``external/``). All three take
the same NCF relevance scores MSRS re-ranks, so the only difference between them
and MSRS is the re-ranking strategy.

    FairRec, FairRec+  -- Patro et al., WWW 2020
    CPFair             -- Naghiaei, Rahmani & Deldjoo, SIGIR 2022
"""

from ._reranker import BaseScores, RerankerBaseline
from .cpfair import CPFair
from .fairrec import FairRec, FairRecPlus

__all__ = [
    "BaseScores",
    "RerankerBaseline",
    "FairRec",
    "FairRecPlus",
    "CPFair",
]
