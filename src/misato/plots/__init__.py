"""Static charts built on matplotlib and seaborn.

Layer: rendering.

Calling contract for the column charts::

    func(df, x, hue=None, *, title=None, palette=None, ax=None, figsize=None) -> Axes

``None`` means "read it from config". Charts style their own artists and
return the Axes (or an array of Axes / a Figure for multi-panel charts).
The cross-validation charts live in :mod:`misato.plots.evaluation`
(extra ``ml``).
"""

from __future__ import annotations

import importlib
from typing import Any

from misato.plots import (
    categorical,
    comparison,
    correlation,
    diagnostics,
    distribution,
    intervals,
    missing,
)
from misato.plots.categorical import bars, segmented_bars
from misato.plots.comparison import boxplot
from misato.plots.correlation import corr_matrix, relevance, target_correlation
from misato.plots.diagnostics import (
    loadings_chart,
    ols_report,
    ppca_chart,
    residual_qq,
    residuals_vs_fitted,
    scree,
)
from misato.plots.distribution import faceted_hist, hist, normality_report
from misato.plots.intervals import credible_intervals
from misato.plots.missing import missing_matrix

__all__ = [
    "bars",
    "boxplot",
    "categorical",
    "comparison",
    "corr_matrix",
    "correlation",
    "credible_intervals",
    "diagnostics",
    "distribution",
    "faceted_hist",
    "hist",
    "intervals",
    "loadings_chart",
    "missing",
    "missing_matrix",
    "normality_report",
    "ols_report",
    "ppca_chart",
    "relevance",
    "residual_qq",
    "residuals_vs_fitted",
    "scree",
    "segmented_bars",
    "target_correlation",
]


def __getattr__(name: str) -> Any:
    if name == "evaluation":  # needs scikit-learn: loaded on first use
        return importlib.import_module("misato.plots.evaluation")
    raise AttributeError(f"module 'misato.plots' has no attribute {name!r}")
