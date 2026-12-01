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
