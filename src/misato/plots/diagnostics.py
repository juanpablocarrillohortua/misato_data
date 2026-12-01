"""Charts for model and data diagnostics.

Layer: rendering.
"""

from __future__ import annotations

from typing import Any

import statsmodels.api as sm
from matplotlib.axes import Axes

from misato._core.i18n import t
from misato.config.theme import THEME
from misato.plots._base import axes_or_new


def residuals_vs_fitted(model: Any, *, ax: Axes | None = None) -> Axes:
    """Residuals of a fitted OLS model against its fitted values, with y = 0.

    Returns
    -------
    Axes
    """
    ax, _ = axes_or_new(ax, THEME.diagnostics_figsize)
    ax.scatter(model.fittedvalues, model.resid, alpha=THEME.diagnostics_alpha)
    ax.axhline(0, linestyle="--")
    ax.set_xlabel(t("regression.fitted"))
    ax.set_ylabel(t("regression.residuals"))
    ax.set_title(t("regression.residuals_title"))
    return ax


def residual_qq(model: Any, *, ax: Axes | None = None) -> Axes:
    """Q-Q plot of a fitted model's residuals against the normal, 45° line.

    Returns
    -------
    Axes
    """
    if ax is None:
        figure = sm.qqplot(model.resid, line="45", fit=True)
        ax = figure.axes[0]
    else:
        sm.qqplot(model.resid, line="45", fit=True, ax=ax)
    ax.set_title(t("regression.qq_title"))
    return ax
