"""Annotations drawn on top of charts.

Layer: rendering (private).
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.container import BarContainer
from numpy.typing import ArrayLike

from misato._core.types import Labels
from misato.config.theme import THEME

_TEMPLATES = {
    "count": "{c:,.0f}",
    "pct": "{p:.1f}%",
    "both": "{c:,.0f}\n({p:.1f}%)",
}


def bar_labels(
    ax: Axes,
    container: BarContainer,
    counts: ArrayLike,
    pcts: ArrayLike,
    labels: Labels,
    *,
    fontsize: float,
) -> None:
    """Write the count and/or percentage on each bar; empty bars stay blank."""
    if labels == "none":
        return
    template = _TEMPLATES[labels]
    texts = [
        "" if c == 0 else template.format(c=c, p=p)
        for c, p in zip(np.asarray(counts), np.asarray(pcts), strict=True)
    ]
    ax.bar_label(
        container,
        labels=texts,
        padding=THEME.bar_label_padding,
        fontsize=fontsize,
        fontweight="bold",
        color=THEME.ink,
    )
