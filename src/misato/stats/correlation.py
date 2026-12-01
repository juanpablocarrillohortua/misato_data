"""Correlation and covariance: full matrices and against a target.

Layer: computation.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Literal, get_args

import pandas as pd

from misato._core.validation import require_choice, require_columns
from misato.config.defaults import KENDALL_MAX, KENDALL_SEED

Method = Literal["pearson", "spearman", "kendall", "cov"]
METHODS: tuple[str, ...] = get_args(Method)


def matrix(
    df: pd.DataFrame,
    cols: Iterable[Hashable] | None = None,
    method: Method = "pearson",
) -> pd.DataFrame:
    """Correlation (or covariance, ``method="cov"``) of the numeric columns.

    Kendall is O(n²): above ``KENDALL_MAX`` rows it runs on a seeded sample.
    """
    require_choice("method", method, METHODS)
    if cols is not None:
        cols = list(cols)
        require_columns(df, *cols)
    data = (df if cols is None else df[cols]).select_dtypes("number")
    if data.shape[1] < 2:
        raise ValueError("at least 2 numeric columns are needed")
    if method == "kendall" and len(data) > KENDALL_MAX:
        data = data.sample(KENDALL_MAX, random_state=KENDALL_SEED)
    return data.cov() if method == "cov" else data.corr(method=method)


def with_target(
    df: pd.DataFrame,
    target: Hashable,
    features: Iterable[Hashable] | None = None,
    *,
    method: Literal["pearson", "spearman", "kendall"] = "pearson",
    complete_cases: bool = False,
) -> pd.Series:
    """Signed correlation of each numeric feature with ``target``, in feature order.

    By default each pair uses the rows where both are present;
    ``complete_cases=True`` first drops every row missing any of the columns.
    ``features`` defaults to every other column.
    """
    require_columns(df, target)
    names = (
        [c for c in df.columns if c != target]
        if features is None
        else [c for c in features if c != target]
    )
    require_columns(df, *names)
    data = df[[*names, target]]
    if complete_cases:
        data = data.dropna()
    corr = data.corr(method=method, numeric_only=True)
    if target not in corr.columns:
        raise TypeError(f"target {target!r} is not numeric")
    return corr[target].drop(target).reindex(names).rename("correlation")
