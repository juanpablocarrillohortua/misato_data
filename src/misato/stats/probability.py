"""Joint and conditional distributions of two variables.

Layer: computation. The 3D charts of :mod:`misato.interactive` draw these.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from misato._core.validation import require_columns
from misato.config.defaults import CONDITIONAL_QUANTILES


def joint_distribution(
    df: pd.DataFrame, x: Hashable, y: Hashable, weights: Hashable | None = None
) -> pd.DataFrame:
    """P(X, Y) of two discrete columns: a crosstab that sums to 1.

    With ``weights`` (e.g. an expansion factor) each row counts by its
    weight, giving population rather than sample proportions.
    """
    require_columns(df, x, y, *([weights] if weights is not None else []))
    if weights is None:
        return pd.crosstab(df[x], df[y], normalize=True)
    return pd.crosstab(
        df[x], df[y], values=df[weights], aggfunc="sum", normalize=True
    ).fillna(0)


@dataclass(frozen=True)
class JointDensity:
    """Kernel density of two continuous columns on a grid, with marginals."""

    x: np.ndarray
    y: np.ndarray
    density: np.ndarray  # shape (len(y), len(x))
    marginal_x: np.ndarray
    marginal_y: np.ndarray


def joint_density(
    df: pd.DataFrame, x: Hashable, y: Hashable, *, grid_size: int = 60
) -> JointDensity:
    """f(x, y) on a ``grid_size`` square grid over the data range.

    The marginals use the joint estimate's bandwidth factor, so the three
    curves are smoothed alike.
    """
    require_columns(df, x, y)
    data = df[[x, y]].dropna()
    xs = np.linspace(data[x].min(), data[x].max(), grid_size)
    ys = np.linspace(data[y].min(), data[y].max(), grid_size)
    grid_x, grid_y = np.meshgrid(xs, ys)
    kde = gaussian_kde(data.to_numpy().T)
    density = kde(np.vstack([grid_x.ravel(), grid_y.ravel()])).reshape(grid_x.shape)
    return JointDensity(
        xs,
        ys,
        density,
        gaussian_kde(data[x], bw_method=kde.factor)(xs),
        gaussian_kde(data[y], bw_method=kde.factor)(ys),
    )


@dataclass(frozen=True)
class ConditionalDensity:
    """Slices of f(x, y) at each given x, and the same slices over f_X(x)."""

    x: np.ndarray  # the given values
    y: np.ndarray
    joint: np.ndarray  # shape (len(y), len(x))
    given_density: np.ndarray  # f_X at each x
    conditional: np.ndarray  # joint / f_X: each column integrates to 1


def conditional_density(
    df: pd.DataFrame,
    given: Hashable,
    free: Hashable,
    *,
    grid_size: int = 60,
    n_steps: int = 25,
) -> ConditionalDensity:
    """f(free | given) at ``n_steps`` values of ``given``.

    The given values span ``CONDITIONAL_QUANTILES`` of ``given``; the
    ``free`` grid extends three bandwidths past the data.
    """
    require_columns(df, given, free)
    data = df[[given, free]].dropna()
    low, high = (float(q) for q in data[given].quantile(list(CONDITIONAL_QUANTILES)))
    xs = np.linspace(low, high, n_steps)
    kde = gaussian_kde(data.to_numpy().T)
    spill = 3 * kde.factor * data[free].std()
    ys = np.linspace(data[free].min() - spill, data[free].max() + spill, grid_size)
    grid_x, grid_y = np.meshgrid(xs, ys)
    joint = kde(np.vstack([grid_x.ravel(), grid_y.ravel()])).reshape(grid_x.shape)
    given_density = gaussian_kde(data[given], bw_method=kde.factor)(xs)
    return ConditionalDensity(xs, ys, joint, given_density, joint / given_density)
