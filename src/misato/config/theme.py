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
    grouped_bar_width: float = 0.7
    bar_label_padding: float = 4.0
    headroom: float = 0.05
    headroom_with_labels: float = 0.14

    figsize: tuple[float, float] = (9.0, 7.0)
    grouped_figsize: tuple[float, float] = (10.0, 6.0)
    panel_size: tuple[float, float] = (4.5, 4.0)


THEME = Theme()
