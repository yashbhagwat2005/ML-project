"""Kalai–Smorodinsky bargaining selection over a saved Pareto front.

    from ks_selection import SelectionConfig, select_from_records
    cfg = SelectionConfig.from_yaml("configs/ks_selection.yaml")
    result = select_from_records(front_records, cfg)
    result.selected["strict"], result.selected["robust"], result.comparison

CLI:  python -m ks_selection --help
"""
from .config import ObjectiveSpec, SelectionConfig
from .core import InfeasibleFrontError, SelectionResult, select, select_from_records

__all__ = [
    "ObjectiveSpec",
    "SelectionConfig",
    "SelectionResult",
    "InfeasibleFrontError",
    "select",
    "select_from_records",
]
