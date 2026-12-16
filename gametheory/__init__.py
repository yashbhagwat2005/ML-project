"""BARGAIN-Rec: game-theoretic multi-stakeholder top-K list selection (Nash / Kalai-Smorodinsky).

Three players bargain over a doubly stochastic ranking policy: consumer (DOPM),
producer (serendipity) and system (accuracy). See problem.py for the utilities.
"""
from .problem import ListProblem, PLAYERS
from .solvers import SolverConfig, solve_bargaining

__all__ = ["ListProblem", "PLAYERS", "SolverConfig", "solve_bargaining"]
