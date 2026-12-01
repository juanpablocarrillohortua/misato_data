"""Distribution of a numeric variable.

Layer: rendering. :func:`hist` draws a histogram, split by ``hue`` when
given (bins computed once on the whole column so groups compare);
:func:`faceted_hist` draws one panel per level of a segment variable;
:func:`normality_report` draws the three-panel normality diagnostic.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from misato._core.binning import bin_edges
from misato._core.formatting import pretty
from misato._core.i18n import t
from misato._core.tables import shares
from misato._core.transforms import NegStrategy
from misato._core.types import LABELS, Along, Labels
from misato._core.validation import (
    numeric_values,
    require_choice,
    require_columns,
    require_positive_int,
)
from misato.config import palettes
from misato.config.defaults import KDE_MAX_N, MAX_FLIERS, MAX_QQ_POINTS
from misato.config.theme import THEME
from misato.plots import _normality
from misato.plots._annotate import bar_labels
from misato.plots._base import Palette, axes_or_new, colors, hue_legend, style_axes
from misato.stats.normality import analyze

#: Percentage base with ``hue``: each bin, each ``hue`` level's histogram,
#: or the grand total sums to 100%.
Norm = Literal["x", "hue", "all"]

_NORM_ALONG: dict[str, Along] = {"x": "rows", "hue": "columns", "all": "all"}


def hist(
    df: pd.DataFrame,
    x: Hashable,
    hue: Hashable | None = None,
    *,
    pct: bool = False,
    norm: Norm = "x",
    labels: Labels = "none",
    title: str | None = None,
    hue_order: Sequence[Any] | None = None,
    palette: Palette = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    rot: float = 0,
    n_bins: int | None = None,
) -> Axes:
    """Histogram of a numeric column, split into side-by-side bars by ``hue``.

    Missing and infinite values are dropped before binning. ``n_bins``
    defaults to the Freedman-Diaconis rule; with ``hue`` the edges are
    computed once on the whole column.

    Returns
    -------
    Axes
    """
    require_choice("labels", labels, LABELS)
    if n_bins is not None:
        require_positive_int("n_bins", n_bins)
    values = numeric_values(df, x)
    edges = bin_edges(values, n_bins)
    if hue is None:
        return _single(values, edges, x, pct, labels, title, palette, ax, figsize, rot)
    require_columns(df, hue)
    require_choice("norm", norm, _NORM_ALONG)
    return _grouped(
        df,
        x,
        hue,
        edges,
        pct,
        norm,
        labels,
        title,
        hue_order,
        palette,
        ax,
        figsize,
        rot,
    )


def _single(
    values: np.ndarray,
    edges: np.ndarray,
    x: Hashable,
    pct: bool,
    labels: Labels,
    title: str | None,
    palette: Palette,
    ax: Axes | None,
    figsize: tuple[float, float] | None,
    rot: float,
) -> Axes:
    counts, _ = np.histogram(values, bins=edges)
    pcts = counts / counts.sum() * 100
    ax, fig = axes_or_new(ax, figsize or THEME.figsize)
    container = ax.bar(
        (edges[:-1] + edges[1:]) / 2,
        pcts if pct else counts,
        width=np.diff(edges) * THEME.hist_fill,
        color=colors(1, palette)[0],
        align="center",
    )
    bar_labels(ax, container, counts, pcts, labels, fontsize=THEME.annotation_size)
    title = title or t("common.distribution_of", what=pretty(x))
    _style(ax, title, x, pct, rot, labels)
    if fig is not None:
        fig.tight_layout()
    return ax


def _grouped(
    df: pd.DataFrame,
    x: Hashable,
    hue: Hashable,
    edges: np.ndarray,
    pct: bool,
    norm: Norm,
    labels: Labels,
    title: str | None,
    hue_order: Sequence[Any] | None,
    palette: Palette,
    ax: Axes | None,
    figsize: tuple[float, float] | None,
    rot: float,
) -> Axes:
    numbers = pd.to_numeric(df[x], errors="coerce")
    valid = pd.DataFrame({"x": numbers, "hue": df[hue]})
    valid = valid[np.isfinite(numbers.to_numpy(dtype=float))]
    levels = (
        list(hue_order)
        if hue_order is not None
        else list(valid["hue"].value_counts().index)
    )
    counts = pd.DataFrame(
        {
            i: np.histogram(valid.loc[valid["hue"] == level, "x"], bins=edges)[0]
            for i, level in enumerate(levels)
        }
    )
    pcts = shares(counts, _NORM_ALONG[norm]).fillna(0.0)
    heights = pcts if pct else counts

    centers = (edges[:-1] + edges[1:]) / 2
    width = np.diff(edges) * THEME.grouped_hist_fill / len(levels)
    offsets = np.arange(len(levels)) - (len(levels) - 1) / 2
    ax, fig = axes_or_new(ax, figsize or THEME.grouped_figsize)
    for i, (level, color) in enumerate(
        zip(levels, colors(len(levels), palette), strict=True)
    ):
        container = ax.bar(
            centers + offsets[i] * width,
            heights[i].to_numpy(),
            width=width,
            color=color,
            label=str(level),
            align="center",
        )
        bar_labels(
            ax,
            container,
            counts[i].to_numpy(),
            pcts[i].to_numpy(),
            labels,
            fontsize=THEME.small_annotation_size,
        )
    _style(
        ax,
        title or t("common.distribution_by", what=pretty(x), by=pretty(hue)),
        x,
        pct,
        rot,
        labels,
    )
    hue_legend(ax, pretty(hue))
    if fig is not None:
        fig.tight_layout()
    return ax


def _style(
    ax: Axes, title: str, x: Hashable, pct: bool, rot: float, labels: Labels
) -> None:
    style_axes(
        ax,
        title=title,
        xlabel=pretty(x),
        ylabel=t("common.percent") if pct else t("common.count"),
        pct=pct,
        rot=rot,
        headroom=THEME.headroom_with_labels if labels != "none" else THEME.headroom,
    )


def faceted_hist(
    df: pd.DataFrame,
    x: Hashable,
    segment: Hashable,
    *,
    kde: bool = True,
    col_wrap: int = 3,
    title: str | None = None,
    palette: Palette = None,
) -> np.ndarray:
    """One histogram (with optional KDE) of ``x`` per level of ``segment``.

    Each panel has its own y scale and seaborn's automatic bins.

    Returns
    -------
    ndarray of Axes, one per panel.
    """
    require_columns(df, x, segment)
    th = THEME
    grid = sns.FacetGrid(
        df,
        col=segment,
        hue=segment,
        palette=colors(df[segment].nunique(), palette),
        col_wrap=col_wrap,
        height=th.facet_height,
        aspect=th.facet_aspect,
        sharey=False,
    )
    grid.map_dataframe(
        sns.histplot, x=x, kde=kde, element="bars", alpha=th.facet_alpha, linewidth=0
    )
    grid.despine(top=True, right=True)
    grid.set_titles(col_template="{col_name}", size=th.facet_title_size, weight="bold")
    grid.set_axis_labels(pretty(x), t("common.frequency"), clear_inner=False)
    for ax in grid.axes.flat:
        ax.tick_params(labelbottom=True)
        ax.set_title(ax.get_title(), color=th.ink, pad=th.facet_title_pad)
        ax.xaxis.label.set_color(th.text)
        ax.yaxis.label.set_color(th.text)
        ax.yaxis.grid(True, linestyle="--", alpha=th.grid_alpha, color=th.grid)
        ax.set_axisbelow(True)
    grid.figure.subplots_adjust(top=th.facet_top)
    grid.figure.suptitle(
        title or t("common.distribution_by", what=pretty(x), by=pretty(segment)),
        fontsize=th.facet_suptitle_size,
        fontweight="bold",
        color=th.ink,
        x=0.05,
        ha="left",
    )
    return np.asarray(grid.axes).ravel()


def normality_report(
    df: pd.DataFrame,
    x: Hashable,
    *,
    log_scale: bool = False,
    log_transformation: bool = False,
    neg_strategy: NegStrategy = "shift",
    test: str = "auto",
    alpha: float | None = None,
    color: str | None = None,
    kde: bool = True,
    max_qq_points: int = MAX_QQ_POINTS,
    max_fliers: int = MAX_FLIERS,
    kde_max_n: int = KDE_MAX_N,
    figsize: tuple[float, float] | None = None,
    random_state: int = 0,
) -> Figure:
    """Three panels (histogram | boxplot | Q-Q) with the normality verdict.

    The statistics are those of :func:`misato.stats.normality.analyze`
    with the same arguments. Large columns are subsampled only for drawing
    (``max_qq_points``, ``max_fliers``, ``kde_max_n``); every row is tested.

    Returns
    -------
    Figure
    """
    report = analyze(
        df,
        x,
        log_scale=log_scale,
        log_transformation=log_transformation,
        neg_strategy=neg_strategy,
        test=test,
        alpha=alpha,
    )
    fig, _ = plt.subplots(1, 3, figsize=figsize or THEME.normality.figsize)
    _normality.draw(
        fig,
        report,
        color=color or palettes.CATEGORICAL[0],
        kde=kde,
        max_qq_points=max_qq_points,
        max_fliers=max_fliers,
        kde_max_n=kde_max_n,
        random_state=random_state,
    )
    return fig
