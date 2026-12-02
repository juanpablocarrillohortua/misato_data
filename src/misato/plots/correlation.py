"""Correlation heatmaps and the relevance ranking.

Layer: rendering. Draws results of :mod:`misato.stats.correlation` and
:mod:`misato.stats.relevance`.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import Colormap

from misato._core.i18n import t
from misato.config import palettes
from misato.config.theme import THEME
from misato.plots._base import axes_or_new, diverging_cmap, painted
from misato.stats import correlation
from misato.stats.correlation import Method

P = THEME.correlation


def _cell_text(value: float, decimals: int) -> str:
    """Short enough to fit a heatmap cell: ``1.2k``, ``153``, ``0.42``."""
    if abs(value) >= 1000:
        return f"{value / 1000:.1f}k"
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.{decimals}f}"


def _fit_annotations(ax: Axes, n_columns: int, labels: np.ndarray) -> None:
    """Size cell numbers to the drawn cell width; drop them when unreadable."""
    cell_pt = ax.get_window_extent().width / ax.figure.dpi * 72 / n_columns
    size = min(P.max_annotation_size, 1.4 * cell_pt / max(map(len, labels.ravel())))
    for text in list(ax.texts):
        if size >= P.min_annotation_size:
            text.set_fontsize(size)
        else:
            text.remove()


@painted
def corr_matrix(
    df: pd.DataFrame,
    cols: Iterable[Hashable] | None = None,
    *,
    method: Method = "pearson",
    title: str | None = None,
    palette: str | Colormap | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    decimals: int = 2,
) -> Axes:
    """Lower triangle of the correlation (or covariance) matrix, annotated.

    Correlations drop the diagonal (always 1); covariances keep it (the
    variances). Cell numbers shrink to fit and disappear when too small.

    Returns
    -------
    Axes
    """
    m, mask, labels, limit = _triangle(
        correlation.matrix(df, cols, method), method, decimals
    )
    n = len(m.columns) + (method != "cov")  # numeric columns before the cut
    ax, fig = axes_or_new(ax, figsize or (max(6, 0.7 * n + 3), max(5, 0.6 * n + 2)))
    sns.heatmap(
        m,
        mask=mask,
        annot=labels,
        fmt="",
        annot_kws={"weight": "bold"},
        cmap=palette or diverging_cmap(),
        vmin=-limit,
        vmax=limit,
        center=0,
        square=True,
        linewidths=P.cell_line_width,
        linecolor=THEME.background,
        cbar_kws={
            "shrink": P.matrix_colorbar_shrink,
            "label": t(f"correlation.{method}"),
        },
        ax=ax,
    )
    _style_matrix(
        ax,
        title
        or t("correlation.cov_title" if method == "cov" else f"correlation.{method}"),
    )
    if fig is not None:
        fig.tight_layout()
    _fit_annotations(ax, m.shape[1], labels)
    return ax


def _triangle(
    m: pd.DataFrame, method: Method, decimals: int
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, float]:
    """Lower triangle to draw, its mask, the cell texts and the colour limit.

    Correlations drop the diagonal (the first row and last column end up
    empty); covariances keep it and scale the colours to their largest value.
    """
    if method != "cov":
        m = m.iloc[1:, :-1]
    mask = np.triu(np.ones(m.shape, dtype=bool), k=1)
    labels = np.where(mask, "", m.map(lambda v: _cell_text(v, decimals)).to_numpy())
    limit = 1.0 if method != "cov" else float(np.abs(m.to_numpy()[~mask]).max())
    return m, mask, labels, limit


def _style_matrix(ax: Axes, title: str) -> None:
    ax.set_title(
        title,
        loc="left",
        pad=THEME.title_pad,
        fontsize=THEME.title_size,
        fontweight="bold",
        color=THEME.ink,
    )
    ax.set(xlabel="", ylabel="")
    ax.tick_params(labelsize=THEME.tick_size, colors=THEME.text, length=0)
    for tick in ax.get_xticklabels():
        tick.set(rotation=45, ha="right", rotation_mode="anchor")
    for tick in ax.get_yticklabels():
        tick.set(rotation=0)


@painted
def target_correlation(
    df: pd.DataFrame,
    target: Hashable,
    features: Iterable[Hashable],
    *,
    title: str | None = None,
    subtitle: str | None = None,
    figsize: tuple[float, float] | None = None,
    dpi: int | None = None,
) -> Axes:
    """One-column heatmap of each numeric feature's Pearson correlation with ``target``.

    Rows are sorted from most positive to most negative.

    Returns
    -------
    Axes
    """
    numeric = [
        c for c in features if c != target and pd.api.types.is_numeric_dtype(df[c])
    ]
    values = correlation.with_target(df, target, numeric).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=figsize or P.target_figsize, dpi=dpi or P.target_dpi)
    sns.heatmap(
        values.to_frame(target),
        annot=True,
        fmt=".2f",
        cmap=diverging_cmap(),
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=P.cell_line_width,
        linecolor=THEME.background,
        cbar_kws={
            "shrink": P.target_colorbar_shrink,
            "label": t("correlation.pearson_coefficient"),
        },
        ax=ax,
        annot_kws={"size": THEME.tick_size, "weight": "bold"},
    )
    ax.text(
        -0.5,
        -0.8,
        title or t("correlation.with_target", target=target),
        fontsize=P.target_title_size,
        fontweight="bold",
        color=THEME.ink,
        ha="left",
    )
    ax.text(
        -0.5,
        -0.3,
        subtitle or t("correlation.with_target_subtitle"),
        fontsize=P.target_subtitle_size,
        color=palettes.current().subtle,
        ha="left",
    )
    ax.set_ylabel("")
    ax.set_xlabel("")
    ax.set_xticks([])
    for tick in ax.get_yticklabels():
        tick.set(
            rotation=0, fontsize=THEME.tick_size, color=palettes.current().value_text
        )
    fig.tight_layout()
    return ax


@painted
def relevance(
    score: pd.DataFrame,
    *,
    column: str = "score",
    title: str | None = None,
    subtitle: str | None = None,
    top_n: int | None = None,
    color: Any = None,
    figsize: tuple[float, float] | None = None,
) -> Axes:
    """Horizontal bars of a relevance table (:func:`misato.stats.relevance.score`).

    ``top_n`` keeps only the highest-scoring features.

    Returns
    -------
    Axes
    """
    data = score.sort_values(column)
    if top_n is not None:
        data = data.tail(top_n)
    fig, ax = plt.subplots(figsize=figsize or P.relevance_figsize)
    fig.text(
        0.1,
        0.95,
        title or t("correlation.relevance_title"),
        fontsize=P.relevance_title_size,
        fontweight="bold",
        color=THEME.ink,
    )
    fig.text(
        0.1,
        0.92,
        subtitle or t("correlation.relevance_subtitle"),
        fontsize=P.relevance_subtitle_size,
        color=palettes.current().subtle,
    )
    bars = ax.barh(
        data.index,
        data[column],
        color=color or palettes.current().score,
        edgecolor=THEME.background,
        height=P.relevance_bar_height,
    )
    for bar, value in zip(bars, data[column], strict=True):
        ax.text(
            value + P.relevance_value_offset,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            ha="left",
            fontsize=P.relevance_value_size,
            color=palettes.current().value_text,
        )
    ax.set_xlabel(t("correlation.relevance_axis"), fontsize=P.relevance_label_size)
    ax.set_xlim(0, P.relevance_xmax)
    ax.grid(axis="x", alpha=THEME.grid_alpha)
    sns.despine(left=True, ax=ax)
    top, left, right, bottom = P.relevance_margins
    fig.subplots_adjust(top=top, left=left, right=right, bottom=bottom)
    return ax
