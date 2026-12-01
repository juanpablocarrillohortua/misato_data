"""Statistical tests and association measures.

Layer: computation. Returns DataFrames or result dataclasses and never
imports a plotting library; charts for these results live in
:mod:`misato.plots` and :mod:`misato.interactive`.

Modules: :mod:`~misato.stats.normality` (``analyze``, ``run_test``),
:mod:`~misato.stats.association`, :mod:`~misato.stats.correlation`,
:mod:`~misato.stats.relevance` (extra ``ml``), :mod:`~misato.stats.intervals`,
:mod:`~misato.stats.probability`.
"""

from misato.stats import (
    association,
    correlation,
    intervals,
    normality,
    probability,
    relevance,
)

__all__ = [
    "association",
    "correlation",
    "intervals",
    "normality",
    "probability",
    "relevance",
]
