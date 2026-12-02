"""3D joint distribution of two variables.

Layer: rendering. Requires the ``interactive`` extra (plotly). Draws
:func:`misato.stats.probability.joint_distribution` as bars and
:func:`misato.stats.probability.joint_density` as a surface.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import numpy as np
import pandas as pd

from misato._core.formatting import pretty
from misato._core.i18n import t
from misato.config import palettes
from misato.config.theme import THEME
from misato.interactive._base import plotly, sample
from misato.stats import probability

P = THEME.interactive

# Unit cube: its 8 corners and the 12 triangles that close it.
CUBE_X = np.array([0, 0, 1, 1, 0, 0, 1, 1])
CUBE_Y = np.array([0, 1, 1, 0, 0, 1, 1, 0])
CUBE_Z = np.array([0, 0, 0, 0, 1, 1, 1, 1])
CUBE_FACES = {
    "i": [7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2],
    "j": [3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
    "k": [0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
}


def discrete_joint(
    df: pd.DataFrame,
    x: Hashable,
    y: Hashable,
    weights: Hashable | None = None,
    *,
    title: str | None = None,
    colorscale: str | None = None,
) -> Any:
    """3D bars of P(X, Y) for two discrete columns, optionally weighted.

    Returns
    -------
    plotly Figure
    """
    go, _ = plotly()
    table = probability.joint_distribution(df, x, y, weights)
    n_x, n_y = table.shape
    n_max = max(n_x, n_y)
    x_label, y_label = pretty(x), pretty(y)
    width = P.bar_width
    default_title = t("interactive.joint_title", x=x_label, y=y_label)
    if weights is not None:
        default_title += t("interactive.weighted")
    cells = table.to_numpy(dtype=float)
    fig = go.Figure()
    for i, x_value in enumerate(table.index):
        for j, y_value in enumerate(table.columns):
            p = float(cells[i, j])
            fig.add_trace(
                go.Mesh3d(
                    x=i + CUBE_X * width,
                    y=j + CUBE_Y * width,
                    z=CUBE_Z * p,
                    **CUBE_FACES,
                    intensity=np.full(8, p),
                    coloraxis="coloraxis",
                    flatshading=True,
                    hovertemplate=(
                        f"{x_label}: {x_value}<br>{y_label}: {y_value}"
                        f"<br>P(X, Y): {p:.2%}<extra></extra>"
                    ),
                )
            )
    w, h = P.discrete_size
    fig.update_layout(
        title=title or default_title,
        template=palettes.current().plotly_template,
        width=w,
        height=h,
        margin={"l": 0, "r": 0, "t": 60, "b": 0},
        coloraxis={
            "colorscale": colorscale or palettes.current().surface_scale,
            "cmin": 0,
            "cmax": table.to_numpy().max(),
            "colorbar": {"title": "P(X, Y)", "tickformat": ".0%", "len": 0.6},
        },
        scene={
            "xaxis": {
                "title": x_label,
                "tickvals": np.arange(n_x) + width / 2,
                "ticktext": table.index,
                "tickfont": {"size": P.tick_size},
            },
            "yaxis": {
                "title": y_label,
                "tickvals": np.arange(n_y) + width / 2,
                "ticktext": table.columns,
                "tickfont": {"size": P.tick_size},
            },
            "zaxis": {"title": "P(X, Y)", "tickformat": ".0%"},
            "aspectmode": "manual",
            "aspectratio": {"x": n_x / n_max, "y": n_y / n_max, "z": 0.6},
            "camera": {
                "eye": {"x": 1.3, "y": 1.3, "z": 0.9},
                "center": {"x": 0, "y": 0, "z": -0.2},
            },
        },
    )
    return fig


def continuous_joint(
    df: pd.DataFrame,
    x: Hashable,
    y: Hashable,
    *,
    title: str | None = None,
    colorscale: str | None = None,
    grid_size: int = 60,
) -> Any:
    """3D surface of f(x, y) with each marginal density in its own panel.

    Returns
    -------
    plotly Figure
    """
    go, subplots = plotly()
    scale = colorscale or palettes.current().surface_scale
    density = probability.joint_density(df, x, y, grid_size=grid_size)
    x_label, y_label = pretty(x), pretty(y)
    fig = subplots.make_subplots(
        rows=2,
        cols=2,
        column_widths=[0.6, 0.4],
        specs=[
            [{"type": "scene", "rowspan": 2}, {"type": "xy"}],
            [None, {"type": "xy"}],
        ],
        subplot_titles=(
            t("interactive.joint_density"),
            t("interactive.marginal", name=x_label),
            t("interactive.marginal", name=y_label),
        ),
    )
    fig.add_trace(
        go.Surface(
            x=density.x,
            y=density.y,
            z=density.density,
            colorscale=scale,
            showscale=False,
            hovertemplate=(
                f"{x_label}: %{{x}}<br>{y_label}: %{{y}}"
                "<br>f(x, y): %{z:.3g}<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )
    line = {"color": sample(scale, palettes.SCALE_POINTS[2])[0]}
    for row, (grid, marginal) in enumerate(
        ((density.x, density.marginal_x), (density.y, density.marginal_y)), start=1
    ):
        fig.add_trace(
            go.Scatter(x=grid, y=marginal, fill="tozeroy", line=line), row=row, col=2
        )
    fig.update_xaxes(title_text=x_label, row=1, col=2)
    fig.update_yaxes(title_text="f(x)", exponentformat="e", row=1, col=2)
    fig.update_xaxes(title_text=y_label, row=2, col=2)
    fig.update_yaxes(title_text="f(y)", exponentformat="e", row=2, col=2)
    w, h = P.continuous_size
    fig.update_layout(
        title=title or t("interactive.joint_title", x=x_label, y=y_label),
        template=palettes.current().plotly_template,
        width=w,
        height=h,
        showlegend=False,
        margin={"l": 0, "r": 30, "t": 90, "b": 30},
        scene={
            "xaxis": {"title": x_label},
            "yaxis": {"title": y_label},
            "zaxis": {"title": "f(x, y)", "exponentformat": "e"},
            "camera": {
                "eye": {"x": 1.7, "y": 1.7, "z": 1.0},
                "center": {"x": 0, "y": 0, "z": -0.15},
            },
        },
    )
    return fig
