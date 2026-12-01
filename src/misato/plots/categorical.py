"""Counts and proportions of categorical variables.

Layer: rendering. :func:`bars` draws one variable, or two as grouped bars
when ``hue`` is given; :func:`segmented_bars` draws one panel per level of
a segment variable, with each category keeping its position and colour in
every panel.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from math import ceil
from typing import Any, Literal, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from misato._core.formatting import pretty
from misato._core.i18n import t
from misato._core.tables import shares
from misato._core.types import LABELS, Along, Labels
from misato._core.validation import require_choice, require_columns
from misato.config.defaults import MAX_PANELS
from misato.config.theme import THEME
from misato.plots._annotate import bar_labels
from misato.plots._base import (
    Palette,
    axes_or_new,
    bar_row,
    colors,
    hue_legend,
    style_axes,
)

#: Percentage base of grouped bars: each ``x`` group, each ``hue`` level or
#: the grand total sums to 100%.
Norm = Literal["x", "hue", "all"]
#: Percentage base of segmented bars: each panel, each ``x`` category across
#: panels, or the grand total sums to 100%.
SegmentNorm = Literal["segment", "x", "all"]

_NORM_ALONG: dict[str, Along] = {"x": "rows", "hue": "columns", "all": "all"}
_SEGMENT_ALONG: dict[str, Along] = {"segment": "columns", "x": "rows", "all": "all"}


def _ylabel(pct: bool) -> str:
    return t("common.percent") if pct else t("common.count")


def _headroom(labels: Labels) -> float:
    return THEME.headroom_with_labels if labels != "none" else THEME.headroom


def bars(
    df: pd.DataFrame,
    x: Hashable,
    hue: Hashable | None = None,
    *,
    pct: bool = False,
    norm: Norm = "x",
    labels: Labels = "none",
    title: str | None = None,
    order: Sequence[Any] | None = None,
    hue_order: Sequence[Any] | None = None,
    palette: Palette = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    rot: float = 0,
    top: int | None = None,
) -> Axes:
    """Bar chart of a categorical variable, grouped by ``hue`` when given.

    Parameters
    ----------
    df : DataFrame
    x : column whose categories form the bars.
    hue : optional second column; one bar per level inside each ``x`` group.
    pct : percentages instead of counts.
    norm : percentage base with ``hue`` (see :data:`Norm`).
    labels : text on each bar: ``"none"``, ``"count"``, ``"pct"``, ``"both"``.
    order, hue_order : order (and selection) of categories; default largest first.
    top : keep only the first ``top`` categories of ``x``.

    Returns
    -------
    Axes
    """
    require_choice("labels", labels, LABELS)
    if hue is None:
        require_columns(df, x)
        return _single(df, x, pct, labels, title, order, palette, ax, figsize, rot, top)
    require_columns(df, x, hue)
    require_choice("norm", norm, _NORM_ALONG)
    return _grouped(
        df,
        x,
        hue,
        pct,
        norm,
        labels,
        title,
        order,
        hue_order,
        palette,
        ax,
        figsize,
        rot,
        top,
    )


def _single_counts(
    values: pd.Series, order: Sequence[Any] | None, top: int | None
) -> pd.Series:
    counts = values.value_counts(dropna=False)
    if order is not None:
        counts = counts.reindex(list(order)).fillna(0)
    return counts.head(top) if top else counts


def _single(
    df: pd.DataFrame,
    x: Hashable,
    pct: bool,
    labels: Labels,
    title: str | None,
    order: Sequence[Any] | None,
    palette: Palette,
    ax: Axes | None,
    figsize: tuple[float, float] | None,
    rot: float,
    top: int | None,
) -> Axes:
    counts = _single_counts(df[x], order, top)
    pcts = shares(counts.to_frame(), "all").iloc[:, 0]
    ax, fig = axes_or_new(ax, figsize or THEME.figsize)
    container = bar_row(
        ax,
        (pcts if pct else counts).to_numpy(),
        [str(c) for c in counts.index],
        colors(len(counts), palette),
        width=THEME.bar_width,
    )
    bar_labels(
        ax,
        container,
        counts.to_numpy(),
        pcts.to_numpy(),
        labels,
        fontsize=THEME.annotation_size,
    )
    style_axes(
        ax,
        title=title or t("common.distribution_of", what=pretty(x)),
        xlabel=pretty(x),
        ylabel=_ylabel(pct),
        pct=pct,
        rot=rot,
        headroom=_headroom(labels),
    )
    if fig is not None:
        fig.tight_layout()
    return ax


def _ordered_table(
    rows: pd.Series,
    columns: pd.Series,
    order: Sequence[Any] | None,
    column_order: Sequence[Any] | None,
    top: int | None,
) -> pd.DataFrame:
    """Crosstab with rows and columns ordered (largest first by default)."""
    table = pd.crosstab(rows, columns)
    row_order = (
        list(order)
        if order is not None
        else list(table.sum(axis=1).sort_values(ascending=False).index)
    )
    col_order = (
        list(column_order)
        if column_order is not None
        else list(table.sum(axis=0).sort_values(ascending=False).index)
    )
    if top:
        row_order = row_order[:top]
    return table.reindex(index=row_order, columns=col_order).fillna(0)


def _grouped(
    df: pd.DataFrame,
    x: Hashable,
    hue: Hashable,
    pct: bool,
    norm: Norm,
    labels: Labels,
    title: str | None,
    order: Sequence[Any] | None,
    hue_order: Sequence[Any] | None,
    palette: Palette,
    ax: Axes | None,
    figsize: tuple[float, float] | None,
    rot: float,
    top: int | None,
) -> Axes:
    table = _ordered_table(df[x], df[hue], order, hue_order, top)
    pcts = shares(table, _NORM_ALONG[norm])
    heights = pcts if pct else table
    ax, fig = axes_or_new(ax, figsize or THEME.grouped_figsize)

    group_width = THEME.grouped_bar_width
    width = group_width / len(table.columns)
    positions = np.arange(len(table.index))
    for j, (level, color) in enumerate(
        zip(table.columns, colors(len(table.columns), palette), strict=True)
    ):
        container = ax.bar(
            positions - group_width / 2 + j * width,
            heights[level].to_numpy(),
            width=width,
            align="edge",
            color=color,
            label=str(level),
        )
        bar_labels(
            ax,
            container,
            table[level].to_numpy(),
            pcts[level].to_numpy(),
            labels,
            fontsize=THEME.small_annotation_size,
        )
    ax.set_xticks(positions, [str(i) for i in table.index])

    style_axes(
        ax,
        title=title or t("common.distribution_by", what=pretty(hue), by=pretty(x)),
        xlabel=pretty(x),
        ylabel=_ylabel(pct),
        pct=pct,
        rot=rot,
        headroom=_headroom(labels),
    )
    hue_legend(ax, pretty(hue))
    if fig is not None:
        fig.tight_layout()
    return ax


def segmented_bars(
    df: pd.DataFrame,
    x: Hashable,
    segment: Hashable,
    *,
    pct: bool = True,
    norm: SegmentNorm = "segment",
    labels: Labels = "none",
    title: str | None = None,
    order: Sequence[Any] | None = None,
    segment_order: Sequence[Any] | None = None,
    palette: Palette = None,
    axes: Any = None,
    figsize: tuple[float, float] | None = None,
    rot: float = 0,
    ncols: int = 3,
    sharey: bool = True,
    top: int | None = None,
    dropna: bool = True,
) -> np.ndarray:
    """Small multiples: the distribution of ``x`` in one panel per ``segment`` level.

    Bar order and colours are fixed once on the overall counts, so a
    category keeps its place and colour in every panel. ``dropna=False``
    keeps missing values as their own category.

    Returns
    -------
    ndarray of Axes, one per panel; ``result[0].figure`` is the figure.
    """
    require_choice("labels", labels, LABELS)
    require_choice("norm", norm, _SEGMENT_ALONG)
    require_columns(df, x, segment)
    table = _segment_table(df, x, segment, order, segment_order, top, dropna)
    pcts = shares(table, _SEGMENT_ALONG[norm]).fillna(0.0)
    n = len(table.columns)
    panels, fig = _panel_grid(n, axes, ncols, figsize, sharey)
    per_row = min(ncols, n) if fig is not None else len(panels)
    style = _PanelStyle(x, segment, pct, labels, rot, per_row, n)
    bar_colors = colors(len(table.index), palette)
    for i, level in enumerate(table.columns):
        _segment_panel(panels[i], i, level, table, pcts, bar_colors, style)
    for ax in panels[n:]:
        ax.set_visible(False)
    if fig is not None:
        fig.suptitle(
            title or t("common.distribution_by", what=pretty(x), by=pretty(segment)),
            x=0.02,
            ha="left",
            fontsize=THEME.title_size,
            fontweight="bold",
            color=THEME.ink,
        )
        fig.tight_layout()
    return panels[:n]


def _segment_table(
    df: pd.DataFrame,
    x: Hashable,
    segment: Hashable,
    order: Sequence[Any] | None,
    segment_order: Sequence[Any] | None,
    top: int | None,
    dropna: bool,
) -> pd.DataFrame:
    """Counts of ``x`` (rows) per ``segment`` level (columns), checked for size."""
    if x == segment:
        raise ValueError(f"{x!r} cannot be both the bars and the segment")
    data = df[[x, segment]].reset_index(drop=True)
    data = data.dropna() if dropna else data.fillna(t("common.missing"))
    if data.empty:
        raise ValueError(f"no rows left with both {x!r} and {segment!r} present")
    table = _ordered_table(data[x], data[segment], order, segment_order, top)
    if len(table.columns) > MAX_PANELS:
        raise ValueError(
            f"{segment!r} has {len(table.columns)} levels, more than the "
            f"{MAX_PANELS} panels allowed; choose some with segment_order or "
            "group the variable"
        )
    return table


class _PanelStyle(NamedTuple):
    x: Hashable
    segment: Hashable
    pct: bool
    labels: Labels
    rot: float
    per_row: int
    n_panels: int


def _segment_panel(
    ax: Axes,
    i: int,
    level: Any,
    table: pd.DataFrame,
    pcts: pd.DataFrame,
    bar_colors: Sequence[Any],
    style: _PanelStyle,
) -> None:
    """One panel: the bars of one segment level, labelled only on the outer edge."""
    heights = pcts if style.pct else table
    container = bar_row(
        ax,
        heights[level].to_numpy(),
        [str(c) for c in table.index],
        bar_colors,
        width=THEME.bar_width,
    )
    bar_labels(
        ax,
        container,
        table[level].to_numpy(),
        pcts[level].to_numpy(),
        style.labels,
        fontsize=THEME.small_annotation_size,
    )
    last_row = i >= style.n_panels - style.per_row
    style_axes(
        ax,
        title=t(
            "categorical.panel_title",
            segment=pretty(style.segment),
            level=level,
            n=int(table[level].sum()),
        ),
        xlabel=pretty(style.x) if last_row else "",
        ylabel=_ylabel(style.pct) if i % style.per_row == 0 else "",
        pct=style.pct,
        rot=style.rot,
        headroom=_headroom(style.labels),
        panel=True,
    )


def _panel_grid(
    n: int, axes: Any, ncols: int, figsize: tuple[float, float] | None, sharey: bool
) -> tuple[np.ndarray, Figure | None]:
    """Flat array of at least ``n`` Axes, and the figure when one was made."""
    if axes is not None:
        flat = np.atleast_1d(np.asarray(axes)).ravel()
        if len(flat) < n:
            raise ValueError(f"{n} axes are needed, {len(flat)} were given")
        return flat, None
    ncols = max(1, min(ncols, n))
    nrows = ceil(n / ncols)
    width, height = THEME.panel_size
    fig, grid = plt.subplots(
        nrows,
        ncols,
        figsize=figsize or (width * ncols, height * nrows),
        sharey=sharey,
        squeeze=False,
    )
    return grid.ravel(), fig
