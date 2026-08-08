"""
Import isolation for the vendored official implementations.

The two vendored trees both use absolute imports rooted at their own directory
(SELFRec: ``from base.graph_recommender import ...``; LightGCL:
``from utils import ...``), so each needs its root on ``sys.path``. Their
top-level names collide — SELFRec has a ``model/`` package, LightGCL has a
``model.py`` — so they cannot both sit on the path at once.

:func:`official_imports` scopes a root to a single import block and clears the
colliding names around it. Classes imported inside the block keep working
afterwards: Python holds the module objects alive through the class's
``__globals__`` regardless of what ``sys.modules`` says.
"""

from __future__ import annotations

import contextlib
import sys
from typing import Iterator, Sequence

#: Top-level names either vendored tree may bind.
VENDORED_NAMES = ("base", "data", "util", "model", "utils", "parser")


def _purge(names: Sequence[str]) -> dict:
    """Remove and return every loaded module rooted at one of ``names``."""
    removed = {}
    for key in list(sys.modules):
        if key.split(".")[0] in names:
            removed[key] = sys.modules.pop(key)
    return removed


@contextlib.contextmanager
def official_imports(root: str) -> Iterator[None]:
    """Make ``root`` importable for the duration of the block."""
    saved_path = list(sys.path)
    saved_modules = _purge(VENDORED_NAMES)
    sys.path.insert(0, root)
    try:
        yield
    finally:
        sys.path[:] = saved_path
        _purge(VENDORED_NAMES)
        sys.modules.update(saved_modules)
