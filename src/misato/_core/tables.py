"""Frequency tables and the percentages charts draw from them.

Layer: core. Pure pandas: no plotting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from misato._core.types import Along


def shares(table: pd.DataFrame, along: Along) -> pd.DataFrame:
    """Each cell as a percentage of its row total, column total or grand total.

    A total of zero yields NaN for its cells; callers decide how to show it.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        if along == "rows":
            ratio = table.div(table.sum(axis=1), axis=0)
        elif along == "columns":
            ratio = table.div(table.sum(axis=0), axis=1)
        else:
            ratio = table.div(float(table.to_numpy().sum()))
    return ratio.mul(100)
