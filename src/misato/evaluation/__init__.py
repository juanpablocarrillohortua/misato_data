"""Model performance evaluation.

Layer: computation. Requires the ``ml`` extra (scikit-learn), loaded on
first use. Charts live in :mod:`misato.plots.evaluation`.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["CVEvaluator", "cross_validation", "crossing"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        module = importlib.import_module("misato.evaluation.cross_validation")
        return module if name == "cross_validation" else getattr(module, name)
    raise AttributeError(f"module 'misato.evaluation' has no attribute {name!r}")
