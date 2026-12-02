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
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.stats import gaussian_kde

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
from misato.config.defaults import KDE_GRID, KDE_MAX_N, MAX_FLIERS, MAX_QQ_POINTS
from misato.config.theme import THEME
from misato.plots import _normality
from misato.plots._annotate import bar_labels
from misato.plots._base import (
    BarOptions,
    Palette,
    axes_or_new,
    colors,
    hue_legend,
    painted,
    style_bars,
)
from misato.stats.normality import analyze

#: Percentage base with ``hue``: each bin, each ``hue`` level's histogram,
#: or the grand total sums to 100%.
Norm = Literal["x", "hue", "all"]

_NORM_ALONG: dict[str, Along] = {"x": "rows", "hue": "columns", "all": "all"}


@painted
def hist(
    df: pd.DataFrame,
    x: Hashable,
    hue: Hashable | None = None,
    *,
    pct: bool = False,
    norm: Norm = "x",
    labels: Labels = "none",
    kde: bool = False,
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
    computed once on the whole column. ``kde=True`` adds a density curve
    per histogram, scaled so its area matches the area of its bars.

    Returns
    -------
    Axes
    """
    require_choice("labels", labels, LABELS)
    if n_bins is not None:
        require_positive_int("n_bins", n_bins)
    values = numeric_values(df, x)
    edges = bin_edges(values, n_bins)
    opts = BarOptions(pct, labels, title, palette, ax, figsize, rot)
    if hue is None:
        return _single(values, edges, x, opts, kde)
    require_columns(df, hue)
    require_choice("norm", norm, _NORM_ALONG)
    return _grouped(df, x, hue, edges, norm, opts, hue_order, kde)


def _kde_line(
    ax: Axes,
    values: np.ndarray,
    edges: np.ndarray,
    area: float,
    color: Any,
    outline: str,
) -> None:
    """Density curve of ``values`` over the bins, scaled to enclose ``area``.

    ``outline`` rims the curve so it stays readable over its own bars.

    Skipped when the values have no spread: a density cannot be fitted.
    """
    if np.unique(values).size < 2:
        return
    if values.size > KDE_MAX_N:
        values = np.random.default_rng(0).choice(values, KDE_MAX_N, replace=False)
    grid = np.linspace(edges[0], edges[-1], KDE_GRID)
    ax.plot(
        grid,
        gaussian_kde(values)(grid) * area,
        color=color,
        linewidth=THEME.hist_kde_width,
        path_effects=[
            patheffects.withStroke(
                linewidth=THEME.hist_kde_width + THEME.hist_kde_halo,
                foreground=outline,
            )
        ],
        zorder=3,
    )


def _single(
    values: np.ndarray,
    edges: np.ndarray,
    x: Hashable,
    opts: BarOptions,
    kde: bool,
) -> Axes:
    counts, _ = np.histogram(values, bins=edges)
    pcts = counts / counts.sum() * 100
    heights = pcts if opts.pct else counts
    ax, fig = axes_or_new(opts.ax, opts.figsize or THEME.figsize)
    container = ax.bar(
        (edges[:-1] + edges[1:]) / 2,
        heights,
        width=np.diff(edges) * THEME.hist_fill,
        color=colors(1, opts.palette)[0],
        align="center",
    )
    bar_labels(ax, container, counts, pcts, opts.labels, fontsize=THEME.annotation_size)
    if kde:
        area = heights.sum() * (edges[1] - edges[0])
        _kde_line(ax, values, edges, area, THEME.ink, palettes.current().background)
    style_bars(
        ax,
        opts,
        title=opts.title or t("common.distribution_of", what=pretty(x)),
        xlabel=pretty(x),
    )
    if fig is not None:
        fig.tight_layout()
    return ax


def _hue_counts(
    df: pd.DataFrame,
    x: Hashable,
    hue: Hashable,
    edges: np.ndarray,
    hue_order: Sequence[Any] | None,
) -> tuple[list[Any], list[np.ndarray], pd.DataFrame]:
    """Hue levels (most frequent first), their values and counts per bin."""
    numbers = pd.to_numeric(df[x], errors="coerce")
    valid = pd.DataFrame({"x": numbers, "hue": df[hue]})
    valid = valid[np.isfinite(numbers.to_numpy(dtype=float))]
    levels = (
        list(hue_order)
        if hue_order is not None
        else list(valid["hue"].value_counts().index)
    )
    samples = [valid.loc[valid["hue"] == level, "x"].to_numpy() for level in levels]
    counts = pd.DataFrame(
        {i: np.histogram(sample, bins=edges)[0] for i, sample in enumerate(samples)}
    )
    return levels, samples, counts


def _grouped(
    df: pd.DataFrame,
    x: Hashable,
    hue: Hashable,
    edges: np.ndarray,
    norm: Norm,
    opts: BarOptions,
    hue_order: Sequence[Any] | None,
    kde: bool,
) -> Axes:
    levels, samples, counts = _hue_counts(df, x, hue, edges, hue_order)
    pcts = shares(counts, _NORM_ALONG[norm]).fillna(0.0)
    heights = pcts if opts.pct else counts
    centers = (edges[:-1] + edges[1:]) / 2
    width = np.diff(edges) * THEME.grouped_hist_fill / len(levels)
    offsets = np.arange(len(levels)) - (len(levels) - 1) / 2
    ax, fig = axes_or_new(opts.ax, opts.figsize or THEME.grouped_figsize)
    for i, (level, color) in enumerate(
        zip(levels, colors(len(levels), opts.palette), strict=True)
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
            opts.labels,
            fontsize=THEME.small_annotation_size,
        )
        if kde:
            area = heights[i].sum() * (edges[1] - edges[0])
            _kde_line(ax, samples[i], edges, area, color, THEME.ink)
    style_bars(
        ax,
        opts,
        title=opts.title or t("common.distribution_by", what=pretty(x), by=pretty(hue)),
        xlabel=pretty(x),
    )
    hue_legend(ax, pretty(hue))
    if fig is not None:
        fig.tight_layout()
    return ax


@painted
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


@painted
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
        color=color or palettes.current().categorical[0],
        kde=kde,
        max_qq_points=max_qq_points,
        max_fliers=max_fliers,
        kde_max_n=kde_max_n,
        random_state=random_state,
    )
    return fig
