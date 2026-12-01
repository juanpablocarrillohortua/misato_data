"""Log transformations of values that may contain zeros or negatives.

Layer: core. Pure numpy. Labels are mathematical notation, identical in
every locale, so they are written here rather than in the locale files.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np

from misato.config.defaults import MIN_N

#: How values ``<= 0`` are handled by :func:`log_transform`.
NegStrategy = Literal["shift", "signed", "drop"]
NEG_STRATEGIES: tuple[str, ...] = get_args(NegStrategy)


@dataclass(frozen=True)
class Transformed:
    """Transformed values, the formula applied, and how many rows were dropped."""

    data: np.ndarray
    label: str
    n_dropped: int


def log_transform(values: np.ndarray, strategy: NegStrategy) -> Transformed:
    """``log10`` of ``values``, applying ``strategy`` when any value is ``<= 0``.

    ``"shift"`` uses ``log10(x - min + 1)`` and keeps every row; ``"signed"``
    uses ``sign(x)·log10(1+|x|)``; ``"drop"`` discards every ``x <= 0``
    (zeros included). The strategy is chosen by name, never special-casing
    zeros, which would turn them into artificial outliers.
    """
    low = values.min()
    if low > 0:
        return Transformed(np.log10(values), "log(x)", 0)
    if strategy == "drop":
        positive = values[values > 0]
        if positive.size < MIN_N:
            raise ValueError(
                f"only {positive.size} positive values remain after 'drop' "
                f"(minimum {MIN_N})"
            )
        return Transformed(
            np.log10(positive), "log(x), x>0", int(values.size - positive.size)
        )
    if strategy == "signed":
        return Transformed(
            np.sign(values) * np.log10(1.0 + np.abs(values)), "sign(x)·log(1+|x|)", 0
        )
    label = "log(x + 1)" if low == 0 else f"log(x - min + 1)  [min={low:,.4g}]"
    return Transformed(np.log10(values - low + 1.0), label, 0)
