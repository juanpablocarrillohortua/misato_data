"""Input validation shared by every public function.

Layer: core. Public functions check their inputs here, where data enters,
and trust them afterwards.
"""

from __future__ import annotations

from collections.abc import Collection, Hashable
from difflib import get_close_matches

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
