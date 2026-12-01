"""Shared plumbing for every static chart.

Layer: rendering (private). Resolves palettes, creates or reuses axes,
draws bars and applies the theme to an Axes by styling its artists
directly, so no global matplotlib state is touched.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import Colormap
from matplotlib.container import BarContainer
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

from misato._core.i18n import t
from misato._core.types import Labels
from misato.config import palettes
from misato.config.theme import THEME

#: What a ``palette=`` argument may be: a seaborn palette name or colours.
Palette = str | Sequence[Any] | None


def colors(n: int, palette: Palette = None) -> list[Any]:
    """``n`` colours from a palette name, a colour list or the default palette.

    When a list has fewer than ``n`` colours, a generated palette with the
    default saturation and lightness is used instead.
    """
    if isinstance(palette, str):
        return list(sns.color_palette(palette, n))
    chosen = palette or palettes.CATEGORICAL
    if n <= len(chosen):
        return list(chosen[:n])
    return list(
        sns.husl_palette(
            n, s=palettes.OVERFLOW_SATURATION, l=palettes.OVERFLOW_LIGHTNESS
        )
    )


def axes_or_new(
    ax: Axes | None, figsize: tuple[float, float]
) -> tuple[Axes, Figure | None]:
    """The given Axes, or a new one; the figure is returned only when made here."""
    if ax is not None:
        return ax, None
    fig, new = plt.subplots(figsize=figsize)
    return new, fig


def bar_row(
    ax: Axes,
    heights: ArrayLike,
    labels: Sequence[str],
    color: Sequence[Any],
    *,
    width: float,
) -> BarContainer:
    """One bar per label at positions 0..n-1, labelled on the x axis."""
    positions = np.arange(len(labels))
    container = ax.bar(positions, heights, width=width, color=color)
    ax.set_xticks(positions, labels)
    return container


def count_formatter(pct: bool) -> mtick.Formatter:
    """Percent ticks, or counts abbreviated with ``k`` from a thousand."""
    if pct:
        return mtick.PercentFormatter(decimals=0)
    return mtick.FuncFormatter(
        lambda v, _: f"{v / 1000:.1f}k" if v >= 1000 else f"{v:.0f}"
    )


def style_axes(
    ax: Axes,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    pct: bool,
    rot: float,
    headroom: float,
    panel: bool = False,
) -> None:
    """Apply the theme to a bar-style Axes: title, labels, ticks and grid."""
    th = THEME
    ax.set_facecolor(th.background)
    ax.set_title(
        title,
        loc="left",
        pad=th.panel_title_pad if panel else th.title_pad,
        fontsize=th.panel_title_size if panel else th.title_size,
        fontweight="bold",
        color=th.ink,
    )
    ax.set_xlabel(xlabel, fontsize=th.label_size, color=th.text, labelpad=th.label_pad)
    ax.set_ylabel(ylabel, fontsize=th.label_size, color=th.text, labelpad=th.label_pad)
    ax.yaxis.set_major_formatter(count_formatter(pct))
    ax.tick_params(
        axis="x", rotation=rot, labelsize=th.tick_size, colors=th.text, length=0
    )
    ax.tick_params(axis="y", labelsize=th.tick_size, colors=th.text, length=0)
    if rot:
        for label in ax.get_xticklabels():
            label.set(ha="right", rotation_mode="anchor")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--", color=th.grid, linewidth=1.0)
    ax.xaxis.grid(False)
    ax.margins(y=headroom)
    sns.despine(ax=ax, left=True, bottom=True)


def hue_legend(ax: Axes, title: str) -> None:
    """Legend of the bars' labels, titled with the hue column."""
    legend = ax.legend(
        title=title,
        frameon=True,
        facecolor=THEME.background,
        edgecolor="none",
        fontsize=THEME.legend_size,
    )
    legend.get_title().set(fontweight="bold", color=THEME.ink)


def diverging_cmap() -> Colormap:
    """The package's diverging map for signed values centred on zero."""
    low, high = palettes.DIVERGING_HUES
    cmap = sns.diverging_palette(
        low,
        high,
        s=palettes.DIVERGING_SATURATION,
        l=palettes.DIVERGING_LIGHTNESS,
        as_cmap=True,
    )
    if not isinstance(cmap, Colormap):  # seaborn is untyped
        raise TypeError("seaborn did not return a colormap")
    return cmap


@dataclass(frozen=True)
class BarOptions:
    """Presentation options shared by every bar-style chart."""

    pct: bool = False
    labels: Labels = "none"
    title: str | None = None
    palette: Palette = None
    ax: Axes | None = None
    figsize: tuple[float, float] | None = None
    rot: float = 0

    @property
    def ylabel(self) -> str:
        """``Percent`` or ``Count``, in the active locale."""
        return t("common.percent") if self.pct else t("common.count")

    @property
    def headroom(self) -> float:
        """Extra space above the bars, larger when they carry labels."""
        return THEME.headroom_with_labels if self.labels != "none" else THEME.headroom


def style_bars(
    ax: Axes,
    opts: BarOptions,
    *,
    title: str,
    xlabel: str,
    ylabel: str | None = None,
    panel: bool = False,
) -> None:
    """:func:`style_axes` for a bar chart; ``ylabel`` defaults to ``opts.ylabel``."""
    style_axes(
        ax,
        title=title,
        xlabel=xlabel,
        ylabel=opts.ylabel if ylabel is None else ylabel,
        pct=opts.pct,
        rot=opts.rot,
        headroom=opts.headroom,
        panel=panel,
    )
