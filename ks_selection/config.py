"""Configuration for the Kalai–Smorodinsky selection module.

Everything that describes the objectives - how many there are, what they are
called, where to read them from a saved front, whether they are maximised or
minimised, and any hard minimums - comes from here. Nothing about the objectives
is hardcoded anywhere else in the package.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

_DIRECTIONS = ("max", "min")


@dataclass(frozen=True)
class ObjectiveSpec:
    """One negotiating party.

    name              label used in reports and plots
    key               field name in a saved front record
    direction         "max" or "min" - the objective's NATURAL direction. It is
                      stored explicitly, never inferred from the data.
    stakeholder       optional label (e.g. consumer / system / producer)
    worst_acceptable  optional hard limit on the RAW value, in the objective's
                      own direction: for "max" the raw value must be >= it, for
                      "min" (e.g. Gini) the raw value must be <= it.
    """

    name: str
    key: str
    direction: str
    stakeholder: Optional[str] = None
    worst_acceptable: Optional[float] = None

    def __post_init__(self):
        if self.direction not in _DIRECTIONS:
            raise ValueError(
                f"objective '{self.name}': direction must be one of {_DIRECTIONS}, "
                f"got {self.direction!r}"
            )

    @property
    def sign(self) -> float:
        """Multiplier that turns the raw value into a to-be-maximised value."""
        return 1.0 if self.direction == "max" else -1.0

    @property
    def label(self) -> str:
        return f"{self.name} [{self.stakeholder}]" if self.stakeholder else self.name


@dataclass(frozen=True)
class SelectionConfig:
    objectives: tuple
    top_k: int = 5
    # (nadir percentile, ideal percentile) for the robust reference points.
    robust_percentiles: tuple = (5.0, 95.0)
    # Two solutions are duplicates if they differ by at most this much on every
    # objective, measured as a fraction of that objective's range on the front.
    dedup_tol: float = 1e-6
    # ideal - nadir below this fraction of the objective's scale -> "narrow" warning.
    narrow_range_rel_tol: float = 1e-3
    # ideal - nadir at or below this (times the scale) -> objective is constant.
    constant_range_abs_tol: float = 1e-12
    # Scores are rounded to this many decimals before ranking, so floating-point
    # noise cannot reorder genuine ties. Remaining ties go to the lower input index.
    tie_decimals: int = 12
    # Spread at or below this counts as "balanced" in the one-line descriptions.
    balanced_spread: float = 0.10
    # Hypervolume reference point = nadir minus this, in normalised units.
    hv_ref_offset: float = 0.1
    # Below this many solutions (after cleaning), selection is not meaningful.
    min_front_size: int = 3
    # Run the Nash-vs-KS independence-of-irrelevant-alternatives probe.
    iia_probe: bool = True

    def __post_init__(self):
        if not self.objectives:
            raise ValueError("config must define at least one objective")
        names = [o.name for o in self.objectives]
        if len(set(names)) != len(names):
            raise ValueError(f"objective names must be unique, got {names}")
        lo, hi = self.robust_percentiles
        if not 0.0 <= lo < hi <= 100.0:
            raise ValueError(f"robust_percentiles must satisfy 0 <= lo < hi <= 100, got {lo, hi}")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")

    @property
    def n_objectives(self) -> int:
        return len(self.objectives)

    @property
    def names(self) -> list:
        return [o.name for o in self.objectives]

    @classmethod
    def from_dict(cls, d: dict) -> "SelectionConfig":
        d = dict(d)
        objectives = tuple(ObjectiveSpec(**o) for o in d.pop("objectives"))
        if "robust_percentiles" in d:
            d["robust_percentiles"] = tuple(float(p) for p in d["robust_percentiles"])
        known = set(cls.__dataclass_fields__)
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(objectives=objectives, **d)

    @classmethod
    def from_yaml(cls, path: str) -> "SelectionConfig":
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f))
