"""Histogram binning shared by every chart that bins a numeric variable.

Layer: core. Pure numpy.
"""

from __future__ import annotations

import numpy as np

from misato.config.defaults import MAX_BINS, MIN_BINS


def default_bins(
    values: np.ndarray, min_bins: int = MIN_BINS, max_bins: int = MAX_BINS
) -> int:
    """Freedman-Diaconis bin count, clipped to ``[min_bins, max_bins]``.

    When the interquartile range or the full range is zero (near-constant
    columns) the rule is undefined and the square root of n is used.
    """
    q1, q3 = np.percentile(values, [25, 75])
    iqr, spread = q3 - q1, values.max() - values.min()
    if iqr <= 0 or spread <= 0:
        return int(np.clip(np.sqrt(values.size), min_bins, max_bins))
    width = 2.0 * iqr * values.size ** (-1 / 3)
    return int(np.clip(np.ceil(spread / width), min_bins, max_bins))


def bin_edges(values: np.ndarray, n_bins: int | None = None) -> np.ndarray:
    """Bin edges over ``values``; an explicit ``n_bins`` overrides the rule."""
    return np.histogram_bin_edges(values, bins=n_bins or default_bins(values))
