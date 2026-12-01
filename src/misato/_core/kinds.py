"""Variable-kind resolution: categorical, discrete or continuous.

Layer: core. Every test that chooses its method from the kind of a column
reads it from here.
"""

from __future__ import annotations

from typing import Literal, get_args

import numpy as np
import pandas as pd

Kind = Literal["categorical", "discrete", "continuous"]
KINDS: tuple[str, ...] = get_args(Kind)


def infer_kind(values: pd.Series, max_categories: int) -> Kind:
    """Classify a column, in order of precedence.

    Non-numeric or boolean -> ``categorical``; whole numbers with at most
    ``max_categories`` distinct values -> ``categorical`` (codes such as
    1-8 are labels, not quantities); other whole numbers -> ``discrete``;
    anything with decimals -> ``continuous``.
    """
    values = values.dropna()
    if (
        not pd.api.types.is_numeric_dtype(values)
        or pd.api.types.is_bool_dtype(values)
        or values.empty
    ):
        return "categorical"
    numbers = values.to_numpy(dtype=float)
    whole = np.all(np.isfinite(numbers)) and np.all(np.equal(np.mod(numbers, 1), 0))
    if whole:
        return "categorical" if values.nunique() <= max_categories else "discrete"
    return "continuous"
