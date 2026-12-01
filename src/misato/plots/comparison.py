"""A numeric variable compared across the levels of a category.

Layer: rendering.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import Literal

import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes

from misato._core.formatting import pretty
from misato._core.i18n import t
from misato._core.sampling import seeded_global_rng
from misato._core.validation import require_choice, require_columns
from misato.config.theme import THEME
from misato.plots._base import Palette, axes_or_new, colors

Orient = Literal["v", "h"]


def boxplot(
    df: pd.DataFrame,
    x: Hashable,
    by: Hashable,
    *,
    orient: Orient = "v",
    points: bool = True,
    title: str | None = None,
    palette: Palette = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    rot: float = 45,
    random_state: int = 0,
) -> Axes:
    """One box of numeric ``x`` per level of ``by``, with the raw points on top.

    ``orient="h"`` lays the boxes horizontally. ``random_state`` seeds the
    jitter of the points so the chart is reproducible.

    Returns
    -------
    Axes
    """
    require_choice("orient", orient, ("v", "h"))
    require_columns(df, x, by)
    th = THEME
    vertical = orient == "v"
    default_size = th.box_figsize if vertical else th.box_figsize_horizontal
    ax, fig = axes_or_new(ax, figsize or default_size)
    horizontal_var, vertical_var = (by, x) if vertical else (x, by)

    sns.boxplot(
        data=df,
        x=horizontal_var,
        y=vertical_var,
        hue=by,
        palette=colors(df[by].nunique(), palette),
        legend=False,
        width=th.box_width,
        linewidth=th.box_linewidth,
        fliersize=0,
        boxprops={"alpha": th.box_alpha},
        ax=ax,
    )
    if points:
        with seeded_global_rng(random_state):
            sns.stripplot(
                data=df,
                x=horizontal_var,
                y=vertical_var,
                color=th.ink,
                alpha=th.point_alpha,
                size=th.point_size,
                jitter=th.jitter,
                ax=ax,
            )

    sns.despine(ax=ax, top=True, right=True, left=False, bottom=False)
    ax.set_title(
        title or t("common.distribution_by", what=pretty(x), by=pretty(by)),
        fontsize=th.box_title_size,
        fontweight="bold",
        pad=th.title_pad,
        loc="left",
        color=th.ink,
    )
    labelled = ((ax.set_xlabel, horizontal_var), (ax.set_ylabel, vertical_var))
    for set_label, var in labelled:
        set_label(
            pretty(var),
            fontsize=th.box_label_size,
            fontweight="bold",
            color=th.text,
            labelpad=th.box_label_pad,
        )
    value_axis = ax.yaxis if vertical else ax.xaxis
    value_axis.grid(True, linestyle="--", alpha=th.grid_alpha, color=th.grid)
    if rot:
        for tick in ax.get_xticklabels():
            tick.set(rotation=rot, ha="right", rotation_mode="anchor")
    ax.set_axisbelow(True)
    if fig is not None:
        fig.tight_layout()
    return ax
