"""Input validation shared by every public function.

Layer: core. Public functions check their inputs here, where data enters,
and trust them afterwards.
"""

from __future__ import annotations

from collections.abc import Collection, Hashable, Iterable
from difflib import get_close_matches

import numpy as np
import pandas as pd


def require_columns(df: pd.DataFrame, *columns: Hashable) -> None:
    """Raise ``KeyError`` naming any column ``df`` lacks, with suggestions."""
    known = [str(c) for c in df.columns]
    for column in columns:
        if column in df.columns:
            continue
        close = get_close_matches(str(column), known, n=3)
        hint = f"; did you mean {', '.join(map(repr, close))}?" if close else ""
        raise KeyError(f"column {column!r} is not in the DataFrame{hint}")


def require_choice(name: str, value: object, choices: Collection[object]) -> None:
    """Raise ``ValueError`` when ``value`` is not one of ``choices``."""
    if value not in choices:
        options = ", ".join(map(repr, choices))
        raise ValueError(f"{name} must be one of {options}, got {value!r}")


def require_positive_int(name: str, value: object) -> None:
    """Raise ``ValueError`` unless ``value`` is a positive ``int``."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def numeric_values(df: pd.DataFrame, column: Hashable) -> np.ndarray:
    """The finite values of a numeric column as floats, ready to bin.

    Raises ``TypeError`` for a non-numeric column and ``ValueError`` when no
    finite value is left.
    """
    require_columns(df, column)
    series = df[column]
    if not pd.api.types.is_numeric_dtype(series):
        raise TypeError(
            f"column {column!r} is not numeric (dtype {series.dtype}); "
            "use a categorical chart instead"
        )
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError(f"column {column!r} has no finite values")
    return values


def column_list(columns: Hashable | Iterable[Hashable]) -> list[Hashable]:
    """One column name or an iterable of names, as a list of names."""
    if isinstance(columns, str) or not isinstance(columns, Iterable):
        return [columns]
    return list(columns)
