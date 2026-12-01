"""The visual theme: font sizes, spacing and which palette colour plays which role.

Layer: config. Colours are referenced from :mod:`misato.config.palettes`,
never written here.
"""

from __future__ import annotations

from dataclasses import dataclass

from misato.config import palettes


@dataclass(frozen=True)
class Theme:
    """Sizes and roles shared by every static chart."""

    ink: str = palettes.INK
    text: str = palettes.TEXT
    grid: str = palettes.GRID
    background: str = palettes.BACKGROUND

    title_size: float = 18.0
    title_pad: float = 20.0
    panel_title_size: float = 13.0
    panel_title_pad: float = 12.0
    label_size: float = 12.0
    label_pad: float = 12.0
    tick_size: float = 10.0
    annotation_size: float = 11.0
    small_annotation_size: float = 9.0
    legend_size: float = 10.0

    bar_width: float = 0.62
    #: Share of each bin a histogram bar fills (alone, and split by hue).
    hist_fill: float = 0.98
    grouped_hist_fill: float = 0.9
    grouped_bar_width: float = 0.7
    bar_label_padding: float = 4.0
    headroom: float = 0.05
    headroom_with_labels: float = 0.14

    figsize: tuple[float, float] = (9.0, 7.0)
    grouped_figsize: tuple[float, float] = (10.0, 6.0)
    panel_size: tuple[float, float] = (4.5, 4.0)
    facet_height: float = 3.5
    facet_aspect: float = 1.2
    facet_title_size: float = 11.0
    facet_title_pad: float = 10.0
    facet_suptitle_size: float = 14.0
    facet_top: float = 0.85
    facet_alpha: float = 0.6
    grid_alpha: float = 0.3

    box_title_size: float = 14.0
    box_label_size: float = 11.0
    box_label_pad: float = 10.0
    box_width: float = 0.45
    box_linewidth: float = 1.2
    box_alpha: float = 0.75
    point_alpha: float = 0.3
    point_size: float = 3.5
    jitter: float = 0.2
    box_figsize: tuple[float, float] = (10.0, 6.0)
    box_figsize_horizontal: tuple[float, float] = (10.0, 7.0)


THEME = Theme()
