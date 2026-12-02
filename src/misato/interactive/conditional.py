"""Conditional density surface with a slider over the given variable.

Layer: rendering. Requires the ``interactive`` extra (plotly). Draws
:func:`misato.stats.probability.conditional_density`: on the left
f(y | x) with the slice at the chosen x, on the right the same slice of
the joint density, whose area is f_X(x).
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


def _wall(go: Any, x0: float, y: np.ndarray, height: np.ndarray, color: Any) -> Any:
    """Vertical sheet at x = x0 under the curve ``height`` over ``y``."""
    n = len(y)
    low = np.arange(n - 1)
    return go.Mesh3d(
        x=np.full(2 * n, x0),
        y=np.tile(y, 2),
        z=np.concatenate([np.zeros(n), height]),
        i=np.tile(low, 2),
        j=np.concatenate([low + 1, low + n + 1]),
        k=np.concatenate([low + n + 1, low + n]),
        color=color,
        opacity=P.wall_opacity,
        hoverinfo="skip",
    )


def _edge(go: Any, x0: float, y: np.ndarray, height: np.ndarray, color: Any) -> Any:
    """Top edge of the wall: the sliced curve itself."""
    return go.Scatter3d(
        x=np.full(len(y), x0),
        y=y,
        z=height,
        mode="lines",
        line={"color": color, "width": P.edge_width},
        hovertemplate="%{y:.4g}<br>%{z:.3g}<extra></extra>",
    )


def _number(value: float) -> str:
    """Slider text: plain digits for large values, never ``1.2e+06``."""
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"


def _scene(given: str, free: str, z_title: str, z_max: float) -> dict[str, Any]:
    return {
        "xaxis": {"title": given},
        "yaxis": {"title": free},
        "zaxis": {"title": z_title, "range": [0, 1.05 * z_max], "exponentformat": "e"},
        "aspectmode": "manual",
        "aspectratio": {"x": 1, "y": 1, "z": 0.8},
        "camera": {
            "eye": {"x": 1.3, "y": 1.3, "z": 0.8},
            "center": {"x": 0, "y": 0, "z": -0.2},
        },
    }


def conditional_surface(
    df: pd.DataFrame,
    given: Hashable,
    free: Hashable,
    *,
    title: str | None = None,
    colorscale: str | None = None,
    grid_size: int = 60,
    n_steps: int = 25,
) -> Any:
    """Interactive f(free | given): slide x₀ to move the slice.

    Returns
    -------
    plotly Figure
    """
    go, subplots = plotly()
    scale = colorscale or palettes.current().surface_scale
    result = probability.conditional_density(
        df, given, free, grid_size=grid_size, n_steps=n_steps
    )
    x, y, joint, cond = result.x, result.y, result.joint, result.conditional
    given_label, free_label = pretty(given), pretty(free)
    color_cond, color_joint = sample(scale, *palettes.SCALE_POINTS[:2])
    start = n_steps // 2
    fig = subplots.make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        horizontal_spacing=0.03,
        subplot_titles=(
            t("interactive.conditional_panel"),
            t("interactive.slice_panel"),
        ),
    )
    surface = {"colorscale": scale, "opacity": P.surface_opacity, "showscale": False}
    hover = f"{given_label}: %{{x:.4g}}<br>{free_label}: %{{y:.4g}}<br>"
    for col, z, label in ((1, cond, "f(y | x)"), (2, joint, "f(x, y)")):
        fig.add_trace(
            go.Surface(
                x=x,
                y=y,
                z=z,
                hovertemplate=hover + f"{label}: %{{z:.3g}}<extra></extra>",
                **surface,
            ),
            row=1,
            col=col,
        )
    for col, z, color in ((1, cond, color_cond), (2, joint, color_joint)):
        fig.add_trace(_wall(go, x[start], y, z[:, start], color), row=1, col=col)
        fig.add_trace(_edge(go, x[start], y, z[:, start], color), row=1, col=col)

    def status(k: int) -> str:
        return t(
            "interactive.status",
            given=given_label,
            value=_number(x[k]),
            density=result.given_density[k],
        )

    n = len(y)
    steps = [
        {
            "method": "update",
            "label": _number(x[k]),
            "args": [
                {
                    "x": [np.full(2 * n, x[k]), np.full(n, x[k])] * 2,
                    "z": [
                        np.concatenate([np.zeros(n), cond[:, k]]),
                        cond[:, k],
                        np.concatenate([np.zeros(n), joint[:, k]]),
                        joint[:, k],
                    ],
                },
                {"annotations[3].text": status(k)},
                [2, 3, 4, 5],
            ],
        }
        for k in range(n_steps)
    ]
    fig.add_annotation(
        text="<b>f<sub>Y|X</sub>(y|x) = f<sub>X,Y</sub>(x,y) / f<sub>X</sub>(x)</b>",
        x=0.5,
        y=1.13,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": P.formula_size},
    )
    fig.add_annotation(
        text=status(start),
        x=0.5,
        y=-0.04,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": P.status_size},
    )
    w, h = P.conditional_size
    fig.update_layout(
        title=title
        or t("interactive.conditional_title", free=free_label, given=given_label),
        template=palettes.current().plotly_template,
        width=w,
        height=h,
        showlegend=False,
        margin={"l": 0, "r": 0, "t": 150, "b": 190},
        scene=_scene(given_label, free_label, "f(y | x)", cond.max()),
        scene2=_scene(given_label, free_label, "f(x, y)", joint.max()),
        sliders=[
            {
                "active": start,
                "steps": steps,
                "x": 0.1,
                "len": 0.8,
                "y": -0.08,
                "pad": {"t": 30},
                "currentvalue": {
                    "prefix": t("interactive.slider_prefix", given=given_label),
                    "font": {"size": P.slider_size},
                },
            }
        ],
    )
    return fig
