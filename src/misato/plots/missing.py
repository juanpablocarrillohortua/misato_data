"""Missing-data chart.

Layer: rendering. Drawn with ``missingno`` (a core dependency kept on
purpose for this chart).
"""

from __future__ import annotations

import missingno as msno
import pandas as pd
from matplotlib.axes import Axes

from misato._core.i18n import t
from misato.config.theme import THEME
from misato.plots._base import painted

P = THEME.missing


@painted
def missing_matrix(df: pd.DataFrame, *, title: str | None = None) -> Axes:
    """Missing-value pattern of every column, labelled with its missing share.

    Returns
    -------
    Axes of the matrix.
    """
    n_columns = len(df.columns)
    width = max(P.min_width, int(n_columns * P.width_per_column))
    fontsize = max(P.min_font, P.max_font - n_columns // 10)
    shares = df.isna().mean() * 100
    ax: Axes = msno.matrix(df, figsize=(width, P.height), fontsize=fontsize)
    ax.set_title(title or t("missing.title"))
    if len(ax.get_xticks()) == n_columns:
        ax.set_xticks(range(n_columns))
        ax.set_xticklabels(
            [f"{c} ({p:.1f}%)" for c, p in zip(df.columns, shares, strict=True)],
            rotation=45,
            ha="left",
            fontsize=fontsize,
        )
    return ax
