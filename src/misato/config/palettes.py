"""Every colour used by the package. The only file allowed to contain hex codes.

Layer: config. Pure data: resolving a ``palette=`` argument into concrete
colours needs seaborn, so that lives with the renderers in
:mod:`misato.plots._base`.
"""

from __future__ import annotations

from typing import Final

#: Titles, bar labels and other emphasised text.
INK: Final = "#1F2E3D"
#: Axis labels and tick labels.
TEXT: Final = "#4A4A4A"
#: Grid lines.
GRID: Final = "#E2E8F0"
#: Axes background.
BACKGROUND: Final = "white"

#: Secondary text (subtitles, tick labels on diagnostic panels).
SUBTLE: Final = "#7F8C8D"
#: Panel section titles.
HEADING: Final = "#34495E"
#: Highlighted statistic: the mean marker, a reference line, a rejection.
ACCENT: Final = "#E67E22"
#: De-emphasised marks: outliers, whiskers, an inconclusive verdict.
MUTED: Final = "#95A5A6"
#: Fill and edge of annotation boxes.
NOTE_FILL: Final = "#F8F9F9"
NOTE_EDGE: Final = "#DDDDDD"

#: Area under a density curve.
DENSITY_FILL: Final = "#D6EAF8"
#: One colour per credible-interval method, so a table row and its bar match.
INTERVALS: Final[dict[tuple[str, str], str]] = {
    ("exact", "equal_tail"): "#2B5C8F",
    ("exact", "hpdi"): "#2E8B57",
    ("mcmc", "equal_tail"): "#E06D53",
    ("mcmc", "hpdi"): "#B07AA1",
}

#: Diverging colour map of correlation matrices: seaborn
#: ``diverging_palette(low_hue, high_hue, s=, l=)``.
DIVERGING_HUES: Final = (15, 210)
DIVERGING_SATURATION: Final = 75
DIVERGING_LIGHTNESS: Final = 60
#: Bars of a single ranked score (relevance).
SCORE: Final = "#7B51D3"
#: Number text on light backgrounds.
VALUE_TEXT: Final = "#333333"

#: Threshold lines on diagnostic charts: the critical one and the others.
THRESHOLD: Final = "red"
REFERENCE: Final = "gray"

#: Default colours for the levels of a categorical variable, in order.
CATEGORICAL: Final[tuple[str, ...]] = (
    "#5BA7DE",
    "#E28585",
    "#7FC4A0",
    "#F0B26B",
    "#9B8FC7",
    "#96A5A5",
    "#6FC3D0",
    "#D98CB3",
)

#: Saturation and lightness of the generated palette used when a variable
#: has more levels than :data:`CATEGORICAL` has colours.
OVERFLOW_SATURATION: Final = 0.55
OVERFLOW_LIGHTNESS: Final = 0.68
