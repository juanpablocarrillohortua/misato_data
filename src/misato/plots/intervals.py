"""Credible-interval chart: a density with each method's interval below it.

Layer: rendering. Draws the table of :func:`misato.stats.intervals.credible_intervals`.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from misato._core.i18n import t
from misato.config import palettes
from misato.config.defaults import INTERVAL_SEED, N_SIM
from misato.config.theme import THEME
from misato.plots._base import painted
from misato.stats import intervals

P = THEME.intervals


def _number(value: float) -> str:
    """A shape parameter with thousands separators, never in e-notation."""
    return f"{float(value):,.6g}"


def distribution_label(dist: Any) -> str:
    """A frozen distribution as its constructor reads, e.g. ``beta(2, 7)``."""
    name = getattr(getattr(dist, "dist", None), "name", t("intervals.distribution"))
    args = [_number(a) for a in getattr(dist, "args", ())]
    args += [f"{k}={_number(v)}" for k, v in getattr(dist, "kwds", {}).items()]
    return f"{name}({', '.join(args)})" if args else str(name)


def _density_panel(ax: Axes, dist: Any, low: float, high: float) -> float:
    grid = np.linspace(low, high, P.curve_points)
    density = np.asarray(dist.pdf(grid), dtype=float)
    ax.grid(axis="y", color=THEME.grid, linestyle="-", linewidth=1, zorder=0)
    ax.fill_between(grid, density, color=palettes.current().density_fill, zorder=2)
    ax.plot(grid, density, color=THEME.ink, linewidth=P.curve_width, zorder=3)
    mean = float(dist.mean())
    ax.axvline(
        mean,
        color=palettes.current().subtle,
        linestyle=":",
        linewidth=P.mean_width,
        zorder=4,
    )
    ax.set_ylabel(t("intervals.density"), fontsize=P.label_size)
    # labelbottom, not set_xticklabels: the x axis is shared with the bars.
    ax.tick_params(labelbottom=False)
    return mean


def _interval_bars(ax: Axes, table: pd.DataFrame, mean: float) -> None:
    rows = zip(
        table["source"].astype(str),
        table["kind"].astype(str),
        table["lower"].astype(float),
        table["upper"].astype(float),
        strict=True,
    )
    for offset, (source, kind, lower, upper) in enumerate(rows):
        y = -offset
        ax.plot(
            [lower, upper],
            [y, y],
            color=palettes.current().intervals[(source, kind)],
            linewidth=P.bar_width,
            solid_capstyle="butt",
            zorder=3,
        )
        ax.plot(
            [mean], [y], marker="o", color=THEME.ink, ms=P.mean_marker_size, zorder=4
        )
        for value, ha in ((lower, "right"), (upper, "left")):
            ax.text(
                value,
                y + P.value_offset,
                f"{value:,.4g}",
                fontsize=P.value_size,
                ha=ha,
                va="bottom",
                color=palettes.current().subtle,
            )
    ax.set_yticks(
        [-i for i in range(len(table))],
        [
            f"{t(f'intervals.{s}')} {t(f'intervals.{k}')}"
            for s, k in zip(table["source"], table["kind"], strict=True)
        ],
        fontsize=P.tick_size,
    )
    ax.set_ylim(-len(table) + 0.4, 0.8)


@painted
def credible_intervals(
    dist: Any,
    level: float = 0.95,
    *,
    n_sim: int = N_SIM,
    random_state: int = INTERVAL_SEED,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """The density of ``dist`` with the four credible intervals stacked below.

    Returns
    -------
    Figure
    """
    table = intervals.credible_intervals(
        dist, level, n_sim=n_sim, random_state=random_state
    )
    fig, (ax_density, ax_bars) = plt.subplots(
        2,
        1,
        figsize=figsize or P.figsize,
        gridspec_kw={"height_ratios": list(P.height_ratios)},
        sharex="col",
    )
    fig.text(
        0.02,
        0.965,
        title or t("intervals.title", level=level),
        fontsize=P.title_size,
        fontweight="bold",
        color=THEME.ink,
    )
    fig.text(
        0.02,
        0.912,
        distribution_label(dist),
        fontsize=P.subtitle_size,
        color=palettes.current().subtle,
    )
    low, high = float(dist.ppf(P.tail)), float(dist.ppf(1.0 - P.tail))
    mean = _density_panel(ax_density, dist, low, high)
    _interval_bars(ax_bars, table, mean)
    for ax in (ax_density, ax_bars):
        ax.set_xlim(low, high)
        sns.despine(ax=ax, left=True, bottom=True)
        ax.tick_params(colors=palettes.current().subtle, labelsize=P.tick_size)
    top, left, right, bottom, hspace = P.margins
    fig.subplots_adjust(top=top, left=left, right=right, bottom=bottom, hspace=hspace)
    return fig
