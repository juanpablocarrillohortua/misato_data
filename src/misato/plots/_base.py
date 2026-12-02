"""Shared plumbing for every static chart.

Layer: rendering (private). Resolves palettes, creates or reuses axes,
draws bars and applies the theme to an Axes by styling its artists
directly, so no global matplotlib state is touched.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ParamSpec, TypeVar

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, to_hex
from matplotlib.container import BarContainer
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.text import Text
from numpy.typing import ArrayLike

from misato._core.i18n import t
from misato._core.types import Labels
from misato.config import palettes
from misato.config.theme import THEME

_Params = ParamSpec("_Params")
_Result = TypeVar("_Result")

#: matplotlib's own surface and text colours: what a chart left unstyled.
_WHITE, _BLACK = to_hex("white"), to_hex("black")


def _is(colour: Any, default: str) -> bool:
    return bool(to_hex(colour, keep_alpha=False) == default)


def paint(figure: Figure) -> None:
    """Give the parts a chart left at matplotlib's defaults the palette's colours.

    White faces take the background, black spines and tick marks the frame,
    black text the palette's plain text. Anything a chart coloured itself is
    left alone, so painting twice changes nothing, and under ``rei`` (whose
    roles are matplotlib's defaults) nothing changes at all.
    """
    p = palettes.current()
    if _is(figure.get_facecolor(), _WHITE):
        figure.set_facecolor(p.background)
    for ax in figure.axes:
        _paint_axes(ax, p)
    _paint_text(figure, p)


def _paint_axes(ax: Axes, p: palettes.Palette) -> None:
    """Face, spines and ticks of one Axes."""
    if _is(ax.get_facecolor(), _WHITE):
        ax.set_facecolor(p.background)
    for spine in ax.spines.values():
        if _is(spine.get_edgecolor(), _BLACK):
            spine.set_edgecolor(p.frame)
    for axis in (ax.xaxis, ax.yaxis):
        labels = axis.get_ticklabels(which="both")
        if all(_is(label.get_color(), _BLACK) for label in labels):
            axis.set_tick_params(which="both", labelcolor=p.plain)
        axis.set_tick_params(which="both", color=p.frame)


def _paint_text(figure: Figure, p: palettes.Palette) -> None:
    """Legend frames and every text still in matplotlib's black."""
    for legend in figure.findobj(Legend):
        if _is(legend.get_frame().get_facecolor(), _WHITE):
            legend.get_frame().set_facecolor(p.background)
    for text in figure.findobj(Text):
        if _is(text.get_color(), _BLACK):
            text.set_color(p.plain)


def _figure_of(drawn: Any) -> Figure | None:
    """The figure a chart drew on, from whatever it returned."""
    if isinstance(drawn, Figure):
        return drawn
    if isinstance(drawn, Axes):
        figure = drawn.figure
        return figure if isinstance(figure, Figure) else None
    if isinstance(drawn, np.ndarray | list | tuple) and len(drawn):
        return _figure_of(np.ravel(np.asarray(drawn, dtype=object))[0])
    return None


def painted(chart: Callable[_Params, _Result]) -> Callable[_Params, _Result]:
    """Decorate a public chart so its figure takes the current palette."""

    @functools.wraps(chart)
    def draw(*args: _Params.args, **kwargs: _Params.kwargs) -> _Result:
        drawn = chart(*args, **kwargs)
        figure = _figure_of(drawn)
        if figure is not None:
            paint(figure)
        return drawn

    return draw


#: What a ``palette=`` argument may be: a misato palette name ("rei",
#: "misato", "asuka"), a seaborn palette name, or colours.
Palette = str | Sequence[Any] | None


def colors(n: int, palette: Palette = None) -> list[Any]:
    """``n`` colours for the levels of a variable.

    ``palette`` is a misato palette name (its group colours), a seaborn
    palette name, a colour list, or ``None`` for the current palette. When
    there are more levels than colours, a generated palette with the
    palette's overflow saturation and lightness is used instead.
    """
    if isinstance(palette, str) and palette not in palettes.PALETTES:
        return list(sns.color_palette(palette, n))
    source = (
        palettes.PALETTES[palette] if isinstance(palette, str) else palettes.current()
    )
    chosen = source.categorical if isinstance(palette, str) or not palette else palette
    if n <= len(chosen):
        return list(chosen[:n])
    return list(
        sns.husl_palette(n, s=source.overflow_saturation, l=source.overflow_lightness)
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
    p = palettes.current()
    low, high = p.diverging_hues
    cmap = sns.diverging_palette(
        low,
        high,
        s=p.diverging_saturation,
        l=p.diverging_lightness,
        center=p.diverging_center,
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
