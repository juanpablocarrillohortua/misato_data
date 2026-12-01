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

#: Evaluation charts: text, the chosen hyper-parameter sets, and the ramp
#: from the most to the least chosen value.
EVAL_INK: Final = "#0B0B0B"
EVAL_TEXT: Final = "#52514E"
SETS: Final[tuple[str, ...]] = (
    "#2A78D6",
    "#EB6834",
    "#1BAF7A",
    "#EDA100",
    "#E87BA4",
)
VALUE_RAMP: Final[tuple[str, ...]] = (
    "#2A78D6",
    "#6DA7EC",
    "#9EC5F4",
    "#CDE2FB",
    "#E6F0FC",
)
#: Two series compared on one chart (train vs test, precision vs recall).
FIRST_SERIES: Final = "#1F77B4"
SECOND_SERIES: Final = "#FF7F0E"
#: Colour map of confusion matrices.
CONFUSION_CMAP: Final = "Blues"

#: Plotly colour scale of 3D surfaces and bars, and the points sampled from
#: it for curves (conditional slice, joint slice, marginals).
SURFACE_SCALE: Final = "Tealgrn"
SCALE_POINTS: Final = (0.95, 0.6, 0.9)
#: Plotly template of interactive figures.
PLOTLY_TEMPLATE: Final = "plotly_white"

#: folium marker colour names given to map labels, in order, and the one
#: for rows without a label.
MARKERS: Final[tuple[str, ...]] = (
    "blue",
    "red",
    "green",
    "purple",
    "orange",
    "darkred",
    "cadetblue",
    "darkgreen",
    "pink",
    "gray",
)
MARKER_MISSING: Final = "gray"
#: Hex value of each folium marker colour, for the map's layer legend.
MARKER_HEX: Final[dict[str, str]] = {
    "red": "#D63E2A",
    "darkred": "#A23336",
    "lightred": "#FF8E7F",
    "orange": "#F69730",
    "beige": "#FFCB92",
    "green": "#72B026",
    "darkgreen": "#728224",
    "lightgreen": "#BBF970",
    "blue": "#38AADD",
    "darkblue": "#00649F",
    "lightblue": "#8ADAFF",
    "purple": "#D252B9",
    "darkpurple": "#5B396B",
    "pink": "#FF91EA",
    "cadetblue": "#436978",
    "white": "#FBFBFB",
    "gray": "#575757",
    "lightgray": "#A3A3A3",
    "black": "#303030",
}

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
