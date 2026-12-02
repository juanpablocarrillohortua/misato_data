"""A numeric variable compared across the levels of a category.

Layer: rendering.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from typing import Any, Literal

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import cbook
from matplotlib.axes import Axes

from misato._core.formatting import pretty
from misato._core.i18n import t
from misato._core.validation import require_choice, require_columns
from misato.config.defaults import WHISKER_IQR
from misato.config.theme import THEME
from misato.plots._base import Palette, axes_or_new, colors, painted

Orient = Literal["v", "h"]


@painted
def boxplot(
    df: pd.DataFrame,
    x: Hashable,
    by: Hashable,
    *,
    orient: Orient = "v",
    outliers: bool = True,
    title: str | None = None,
    palette: Palette = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    rot: float | None = None,
    random_state: int = 0,
) -> Axes:
    """One box of numeric ``x`` per level of ``by``, with its outliers on top.

    Whiskers reach the furthest value within ``WHISKER_IQR`` interquartile
    ranges of the box; every value beyond them is drawn as a dot in its
    box's colour (``outliers=False`` hides them). ``orient="h"`` lays the
    boxes horizontally. ``rot`` turns the category labels only (default
    ``THEME.box_rotation`` when vertical, level when horizontal); the value
    axis is never rotated. ``random_state`` seeds the jitter of the dots so
    the chart is reproducible.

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

    box_colors = colors(df[by].nunique(), palette)
    sns.boxplot(
        data=df,
        x=horizontal_var,
        y=vertical_var,
        orient=orient,  # seaborn would guess "v" when both columns are numeric
        hue=by,
        palette=box_colors,
        legend=False,
        width=th.box_width,
        linewidth=th.box_linewidth,
        whis=WHISKER_IQR,
        dodge=False,  # one box per level: a categorical dtype must not shift it
        fliersize=0,
        boxprops={"alpha": th.box_alpha},
        ax=ax,
    )
    if outliers:
        _outliers(ax, df, x, by, box_colors, vertical, random_state)

    _style(
        ax,
        title or t("common.distribution_by", what=pretty(x), by=pretty(by)),
        (horizontal_var, vertical_var),
        vertical,
        (th.box_rotation if vertical else 0.0) if rot is None else rot,
    )
    if fig is not None:
        fig.tight_layout()
    return ax


def _outliers(
    ax: Axes,
    df: pd.DataFrame,
    x: Hashable,
    by: Hashable,
    box_colors: list[Any],
    vertical: bool,
    random_state: int,
) -> None:
    """Dots for the values beyond each box's whiskers, in that box's colour."""
    th = THEME
    ticks = ax.get_xticklabels() if vertical else ax.get_yticklabels()
    axis = 0 if vertical else 1
    order = {tick.get_text(): tick.get_position()[axis] for tick in ticks}
    rng = np.random.default_rng(random_state)
    values = pd.to_numeric(df[x], errors="coerce")
    for level, color in zip(order, box_colors, strict=True):
        group = values[df[by].astype(str) == level].dropna().to_numpy()
        fliers = cbook.boxplot_stats(group, whis=WHISKER_IQR)[0]["fliers"]
        if not len(fliers):
            continue
        spot = order[level] + rng.uniform(-th.jitter, th.jitter, len(fliers))
        across, along = (spot, fliers) if vertical else (fliers, spot)
        ax.scatter(
            across,
            along,
            s=th.outlier_size,
            color=color,
            alpha=th.outlier_alpha,
            edgecolors=th.ink,
            linewidths=th.outlier_edge_width,
            zorder=3,
        )


def _style(
    ax: Axes,
    title: str,
    axis_vars: tuple[Hashable, Hashable],
    vertical: bool,
    rot: float,
) -> None:
    """Title, bold axis labels, a grid along the value axis, turned categories."""
    th = THEME
    sns.despine(ax=ax, top=True, right=True, left=False, bottom=False)
    ax.set_title(
        title,
        fontsize=th.box_title_size,
        fontweight="bold",
        pad=th.title_pad,
        loc="left",
        color=th.ink,
    )
    _bold_label(ax.set_xlabel, axis_vars[0])
    _bold_label(ax.set_ylabel, axis_vars[1])
    value_axis = ax.yaxis if vertical else ax.xaxis
    value_axis.grid(True, linestyle="--", alpha=th.grid_alpha, color=th.grid)
    if rot:
        categories = ax.get_xticklabels() if vertical else ax.get_yticklabels()
        for tick in categories:
            tick.set(rotation=rot, ha="right", rotation_mode="anchor")
    ax.set_axisbelow(True)


def _bold_label(set_label: Callable[..., Any], var: Hashable) -> None:
    th = THEME
    set_label(
        pretty(var),
        fontsize=th.box_label_size,
        fontweight="bold",
        color=th.text,
        labelpad=th.box_label_pad,
    )
