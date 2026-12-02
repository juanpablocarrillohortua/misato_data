"""Interactive influence chart: leverage against studentized residual.

Layer: rendering. Requires the ``interactive`` extra (plotly).
"""

from __future__ import annotations

from typing import Any

from misato._core.i18n import t
from misato._core.optional import require
from misato.config import palettes
from misato.config.defaults import STUDENTIZED_LIMIT
from misato.config.theme import THEME
from misato.diagnostics.regression import InfluenceCheck


def influence_plot(check: InfluenceCheck) -> Any:
    """Points sized by Cook's distance and coloured by whether to review them.

    Takes :meth:`misato.diagnostics.regression.OLSDiagnostics.influence_table`.

    Returns
    -------
    plotly Figure
    """
    px = require("plotly.express")
    table = check.table
    label = table.index.name or t("regression.index")
    cook = table["cooks_distance"]
    fig = px.scatter(
        table,
        x="leverage",
        y="studentized_residual",
        size=cook + cook.max() * 0.05,  # keeps zero-influence points visible
        color="review",
        hover_name=[f"{label}: {i}" for i in table.index],
        hover_data={
            "leverage": ":.4f",
            "studentized_residual": ":.3f",
            "cooks_distance": ":.4f",
        },
        labels={
            "leverage": t("regression.leverage"),
            "studentized_residual": t("regression.studentized"),
            "cooks_distance": t("regression.cook"),
            "review": t("regression.review"),
        },
        title=t("regression.influence_title"),
        opacity=THEME.influence_opacity,
    )
    fig.add_vline(
        x=check.leverage_limit,
        line_dash="dash",
        line_color=palettes.current().threshold,
        annotation_text=f"h = {check.leverage_limit:.3f}",
    )
    for y in (STUDENTIZED_LIMIT, -STUDENTIZED_LIMIT):
        fig.add_hline(y=y, line_dash="dash", line_color=palettes.current().reference)
    return fig
