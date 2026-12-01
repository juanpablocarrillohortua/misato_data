"""Multicollinearity among predictors: variance inflation factors and condition index.

Layer: computation.

The VIF of a predictor is ``1 / (1 - R²)`` of its regression on all the
others: about 1 means it carries its own information, 5-10 means unstable
coefficients, above ``VIF_HIGH`` (10) is the usual signal to drop one. The
target is excluded: VIF describes the predictors among themselves.

When columns are exact linear combinations of others the design matrix loses
rank and VIFs blow up to numerical noise (~1e14); a warning names it but the
table is still returned, since what to drop is the analyst's call. To reuse
a slow result, wrap with :func:`misato.cache.cached`.
"""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Iterable, Sequence

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.sm_exceptions import SingularMatrixWarning

from misato._core.i18n import t
from misato._core.validation import require_columns
from misato.config.defaults import CONDITION_HIGH, VIF_HIGH


def _numeric_features(
    df: pd.DataFrame, target: Hashable, features: Iterable[Hashable] | None
) -> list[Hashable]:
    require_columns(df, target)
    candidates: list[Hashable]
    if features is None:
        candidates = [c for c in df.columns if c != target]
    elif isinstance(features, str):
        candidates = [features]
    else:
        candidates = list(features)
    if features is not None:
        require_columns(df, *candidates)
        candidates = [c for c in candidates if c != target]
    columns: list[Hashable] = [c for c in candidates if is_numeric_dtype(df[c])]
    if len(columns) < 2:
        raise ValueError(
            f"at least two numeric columns besides {target!r} are needed; "
            f"found {len(columns)}"
        )
    return columns


def _design_matrix(x: pd.DataFrame) -> np.ndarray:
    """Predictors plus a trailing constant column.

    Dependencies such as "these fractions sum to 1" only show when the
    column of ones is part of the matrix.
    """
    return x.assign(const=1.0).to_numpy(dtype=float)


def condition_index(df: pd.DataFrame, features: Iterable[Hashable]) -> float:
    """Condition number of the standardised predictors.

    Standardising removes scale effects, so it measures only linear
    dependence; above ``CONDITION_HIGH`` (30) collinearity is a problem.
    """
    x = df[list(features)].astype(float)
    z = (x - x.mean()) / x.std(ddof=0)
    return float(np.linalg.cond(z.to_numpy(dtype=float)))


def _vif_values(x: pd.DataFrame) -> list[float]:
    """VIF of each column; the constant goes last so index i is column i."""
    design = _design_matrix(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SingularMatrixWarning)
        return [float(variance_inflation_factor(design, i)) for i in range(x.shape[1])]


def _warn(x: pd.DataFrame, constant: Sequence[Hashable], table: pd.DataFrame) -> None:
    if constant:
        names = ", ".join(map(str, constant))
        warnings.warn(
            f"{len(constant)} column(s) with zero variance have no VIF: {names}",
            stacklevel=3,
        )
    worst = ", ".join(map(str, table.dropna(subset=["vif"]).head(5)["variable"]))
    design = _design_matrix(x)
    rank, n_columns = np.linalg.matrix_rank(design), design.shape[1]
    if rank < n_columns:
        warnings.warn(
            f"the design matrix has rank {rank} of {n_columns}: "
            f"{n_columns - rank} column(s) are exact linear combinations of "
            f"others, so the huge VIFs are numerical noise; start with: {worst}",
            stacklevel=3,
        )
        return
    index = condition_index(x, x.columns)
    if index > CONDITION_HIGH:
        warnings.warn(
            f"condition index {index:.1e} is above {CONDITION_HIGH:g}: near-perfect "
            f"collinearity makes the highest VIFs unreliable; start with: {worst}",
            stacklevel=3,
        )


def vif(
    df: pd.DataFrame,
    target: Hashable,
    features: Iterable[Hashable] | None = None,
) -> pd.DataFrame:
    """Variance inflation factor of each numeric predictor, target excluded.

    ``features`` defaults to every other column; non-numeric ones are always
    skipped. Zero-variance columns get a NaN VIF and a ``dropped`` reason.

    Returns
    -------
    DataFrame
        ``variable``, ``vif``, ``dropped`` (reason or ``None``) and ``high``
        (``vif > VIF_HIGH``), sorted by descending VIF.
    """
    x = df[_numeric_features(df, target, features)].astype(float)
    constant = [c for c in x.columns if x[c].nunique(dropna=False) <= 1]  # noqa: PD101 - NaN counts
    usable = [c for c in x.columns if c not in constant]
    if len(usable) < 2:
        raise ValueError(
            f"fewer than two columns with variance remain after dropping {constant}"
        )
    table = pd.DataFrame({"variable": usable, "vif": _vif_values(x[usable])})
    table["dropped"] = None
    if constant:
        dropped = pd.DataFrame(
            {
                "variable": constant,
                "vif": np.nan,
                "dropped": t("multicollinearity.zero_variance"),
            }
        )
        table = pd.concat([table, dropped], ignore_index=True)
    table["high"] = table["vif"] > VIF_HIGH
    table = table.sort_values(by="vif", ascending=False, na_position="last")
    table = table.reset_index(drop=True)
    _warn(x[usable], constant, table)
    return table
