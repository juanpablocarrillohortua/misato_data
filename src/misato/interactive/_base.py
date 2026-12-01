"""Shared plumbing for interactive charts.

Layer: rendering (private). Requires the ``interactive`` extra.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

from misato._core.optional import require


def plotly() -> tuple[ModuleType, ModuleType]:
    """``(plotly.graph_objects, plotly.subplots)``, or an install hint."""
    return require("plotly.graph_objects"), require("plotly.subplots")


def sample(scale: str, *points: float) -> list[Any]:
    """Colours at ``points`` (0-1) along a plotly colour scale."""
    colors: list[Any] = require("plotly.colors").sample_colorscale(scale, list(points))
    return colors
