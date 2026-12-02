"""Every colour used by the package. The only file allowed to contain hex codes.

Layer: config. Pure data: one :class:`Palette` per name in :data:`PALETTES`,
named after the Evangelion pilots. ``set_option("palette", name)`` picks the
one :func:`current` returns, and charts read their colours from it when they
draw. Resolving a ``palette=`` argument into concrete colours needs seaborn,
so that lives with the renderers in :mod:`misato.plots._base`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal


@dataclass(frozen=True)
class Palette:
    """Every colour role of a chart. A palette cannot leave one out."""

    #: Figure and axes background.
    background: str
    #: Titles, bar labels and other emphasised text.
    ink: str
    #: Axis labels and tick labels.
    text: str
    #: Spines and tick marks.
    frame: str
    #: Text a chart leaves at matplotlib's default (tick labels, legends).
    plain: str
    #: Grid lines.
    grid: str
    #: Secondary text (subtitles, tick labels on diagnostic panels).
    subtle: str
    #: Panel section titles.
    heading: str
    #: Highlighted statistic: the mean marker, a reference line, a rejection.
    accent: str
    #: De-emphasised marks: whiskers, an inconclusive verdict.
    muted: str
    #: Fill and edge of annotation boxes.
    note_fill: str
    note_edge: str
    #: Area under a density curve.
    density_fill: str
    #: Number text drawn on the background.
    value_text: str
    #: Threshold lines on diagnostic charts: the critical one and the others.
    threshold: str
    reference: str
    #: Colours for the levels of a categorical variable, in order.
    categorical: tuple[str, ...]
    #: Saturation and lightness of the generated palette used when a
    #: variable has more levels than :attr:`categorical` has colours.
    overflow_saturation: float
    overflow_lightness: float
    #: One colour per credible-interval method, so a table row and its bar match.
    intervals: Mapping[tuple[str, str], str]
    #: Diverging colour map of correlation matrices: seaborn
    #: ``diverging_palette(low_hue, high_hue, s=, l=, center=)``.
    diverging_hues: tuple[int, int]
    diverging_saturation: int
    diverging_lightness: int
    diverging_center: Literal["light", "dark"]
    #: Bars of a single ranked score (relevance).
    score: str
    #: Evaluation charts: text, the chosen hyper-parameter sets, and the
    #: ramp from the most to the least chosen value.
    eval_ink: str
    eval_text: str
    sets: tuple[str, ...]
    value_ramp: tuple[str, ...]
    #: Two series compared on one chart (train vs test, precision vs recall).
    first_series: str
    second_series: str
    #: Colour map of confusion matrices.
    confusion_cmap: str
    #: Plotly colour scale of 3D surfaces and bars, and the plotly template.
    surface_scale: str
    plotly_template: str


#: Rei: the original look, cool blues on white. The default.
REI: Final = Palette(
    background="white",
    ink="#1F2E3D",
    text="#4A4A4A",
    frame="black",
    plain="black",
    grid="#E2E8F0",
    subtle="#7F8C8D",
    heading="#34495E",
    accent="#E67E22",
    muted="#95A5A6",
    note_fill="#F8F9F9",
    note_edge="#DDDDDD",
    density_fill="#D6EAF8",
    value_text="#333333",
    threshold="red",
    reference="gray",
    categorical=(
        "#5BA7DE",
        "#E28585",
        "#7FC4A0",
        "#F0B26B",
        "#9B8FC7",
        "#96A5A5",
        "#6FC3D0",
        "#D98CB3",
    ),
    overflow_saturation=0.55,
    overflow_lightness=0.68,
    intervals={
        ("exact", "equal_tail"): "#2B5C8F",
        ("exact", "hpdi"): "#2E8B57",
        ("mcmc", "equal_tail"): "#E06D53",
        ("mcmc", "hpdi"): "#B07AA1",
    },
    diverging_hues=(15, 210),
    diverging_saturation=75,
    diverging_lightness=60,
    diverging_center="light",
    score="#7B51D3",
    eval_ink="#0B0B0B",
    eval_text="#52514E",
    sets=("#2A78D6", "#EB6834", "#1BAF7A", "#EDA100", "#E87BA4"),
    value_ramp=("#2A78D6", "#6DA7EC", "#9EC5F4", "#CDE2FB", "#E6F0FC"),
    first_series="#1F77B4",
    second_series="#FF7F0E",
    confusion_cmap="Blues",
    surface_scale="Tealgrn",
    plotly_template="plotly_white",
)

#: Misato: dark. Charcoal navy with her lavender and red.
MISATO: Final = Palette(
    background="#1B1F2A",
    ink="#ECEFF4",
    text="#C3C9D4",
    frame="#8A93A6",
    plain="#C3C9D4",
    grid="#2E3442",
    subtle="#8E97A8",
    heading="#D7DCE5",
    accent="#E0475B",
    muted="#6B7385",
    note_fill="#242938",
    note_edge="#3A4152",
    density_fill="#3B3354",
    value_text="#E6E9EF",
    threshold="#FF6B6B",
    reference="#9AA3B5",
    categorical=(
        "#B48EF0",
        "#F07178",
        "#7FD6B4",
        "#F6C177",
        "#82AAFF",
        "#F29CC5",
        "#89DDFF",
        "#A8B3C7",
    ),
    overflow_saturation=0.60,
    overflow_lightness=0.70,
    intervals={
        ("exact", "equal_tail"): "#7AA2F7",
        ("exact", "hpdi"): "#5FCB9A",
        ("mcmc", "equal_tail"): "#F28B6F",
        ("mcmc", "hpdi"): "#C49BEA",
    },
    diverging_hues=(10, 275),
    diverging_saturation=70,
    diverging_lightness=55,
    diverging_center="dark",
    score="#A78BFA",
    eval_ink="#F2F4F8",
    eval_text="#B8BFCC",
    sets=("#7AA2F7", "#F2895C", "#4FD1A5", "#F5C451", "#F38BB8"),
    value_ramp=("#9D7CF2", "#7E62C9", "#5F4A9C", "#43376F", "#2E2A47"),
    first_series="#7AA2F7",
    second_series="#F2895C",
    confusion_cmap="Purples",
    surface_scale="Purpor",
    plotly_template="plotly_dark",
)

#: Asuka: warm. Her plugsuit reds, oranges and ambers on cream.
ASUKA: Final = Palette(
    background="#FFF8F1",
    ink="#3B1F1A",
    text="#5C4037",
    frame="#5C4037",
    plain="#3B1F1A",
    grid="#F1E2D3",
    subtle="#8F6F60",
    heading="#6B2E22",
    accent="#D62828",
    muted="#B9A396",
    note_fill="#FFF1E4",
    note_edge="#EBCFB8",
    density_fill="#FCE0CC",
    value_text="#3B1F1A",
    threshold="#C0392B",
    reference="#9C7F70",
    categorical=(
        "#E4572E",
        "#F3A712",
        "#A8201A",
        "#E9B872",
        "#C97B63",
        "#8E5572",
        "#D98C5F",
        "#B5A48B",
    ),
    overflow_saturation=0.60,
    overflow_lightness=0.62,
    intervals={
        ("exact", "equal_tail"): "#B23A48",
        ("exact", "hpdi"): "#E07A2F",
        ("mcmc", "equal_tail"): "#D4A017",
        ("mcmc", "hpdi"): "#7D5A50",
    },
    diverging_hues=(10, 70),
    diverging_saturation=80,
    diverging_lightness=55,
    diverging_center="light",
    score="#C8553D",
    eval_ink="#2B1410",
    eval_text="#6B4F45",
    sets=("#D62828", "#F77F00", "#E9B44C", "#3D8A7A", "#8C4A6B"),
    value_ramp=("#C1121F", "#E0533D", "#F08A5D", "#F7B98B", "#FCE3CC"),
    first_series="#C1121F",
    second_series="#F4A261",
    confusion_cmap="Oranges",
    surface_scale="Oryel",
    plotly_template="plotly_white",
)

#: Every palette, by the name ``set_option("palette", ...)`` and a chart's
#: ``palette=`` argument accept.
PALETTES: Final[Mapping[str, Palette]] = {
    "rei": REI,
    "misato": MISATO,
    "asuka": ASUKA,
}


def current() -> Palette:
    """The palette chosen with ``set_option("palette", ...)`` ("rei" by default)."""
    # Imported here: options validates names against PALETTES, defined above.
    from misato.config.options import get_option

    palette: Palette = PALETTES[get_option("palette")]
    return palette


#: Points sampled from a plotly colour scale for curves (conditional slice,
#: joint slice, marginals). Positions, not colours: shared by every palette.
SCALE_POINTS: Final = (0.95, 0.6, 0.9)

#: folium marker colour names given to map labels, in order, and the one
#: for rows without a label. folium's own names, so shared by every palette.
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
