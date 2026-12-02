"""Charts for model and data diagnostics.

Layer: rendering.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import statsmodels.api as sm
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from misato._core.formatting import unit_label
from misato._core.i18n import t
from misato.config import palettes
from misato.config.defaults import SCREE_THRESHOLD
from misato.config.theme import THEME
from misato.diagnostics import pca
from misato.plots._base import axes_or_new, colors, diverging_cmap, painted

P = THEME.pca


@painted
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


@painted
def residual_qq(model: Any, *, ax: Axes | None = None) -> Axes:
    """Q-Q plot of a fitted model's residuals against the normal, 45° line.

    Returns
    -------
    Axes
    """
    figure = sm.qqplot(model.resid, line="45", fit=True, ax=ax)
    ax = figure.axes[0] if ax is None else ax
    ax.set_title(t("regression.qq_title"))
    return ax


@painted
def ols_report(model: Any, *, figsize: tuple[float, float] | None = None) -> np.ndarray:
    """Residuals against fitted values and their Q-Q plot, side by side.

    The charts of :meth:`misato.diagnostics.regression.OLSDiagnostics.report`;
    its influence chart is :func:`misato.interactive.influence.influence_plot`.

    Returns
    -------
    ndarray of the two Axes.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize or THEME.ols_report_figsize)
    residuals_vs_fitted(model, ax=axes[0])
    residual_qq(model, ax=axes[1])
    fig.tight_layout()
    return np.asarray(axes)


# --------------------------------------------------------------------- PCA
def _panel_title(ax: Axes, text: str) -> None:
    ax.set_title(
        text,
        fontsize=P.title_size,
        fontweight="bold",
        loc="left",
        color=THEME.ink,
        pad=P.title_pad,
    )


def _suptitle(fig: Figure, text: str) -> None:
    fig.suptitle(
        text,
        fontsize=P.suptitle_size,
        fontweight="bold",
        color=THEME.ink,
        x=0.02,
        ha="left",
    )


def _value_label(ax: Axes, text: str) -> None:
    ax.set_ylabel(
        text,
        fontsize=P.label_size,
        fontweight="bold",
        color=THEME.text,
        labelpad=P.label_pad,
    )


@painted
def scree(
    model: Any,
    labels: Sequence[str] | None = None,
    *,
    threshold: float | None = None,
    figsize: tuple[float, float] | None = None,
) -> np.ndarray:
    """Explained and cumulative variance per component of a fitted PCA.

    The cumulative panel marks ``threshold`` (default ``SCREE_THRESHOLD``)
    and 95 %. See
    :func:`misato.diagnostics.pca.kaiser_count` for the Kaiser rule.

    Returns
    -------
    ndarray of the two Axes.
    """
    threshold = SCREE_THRESHOLD if threshold is None else threshold
    table = pca.explained_variance(model)
    names = list(labels) if labels is not None else list(table.index)
    fig, axes = plt.subplots(1, 2, figsize=figsize or P.scree_figsize, dpi=P.dpi)
    _suptitle(fig, t("pca.scree_title"))
    panels = (
        (axes[0], table["variance_pct"], "pca.variance_axis", "pca.variance_title"),
        (
            axes[1],
            table["cumulative_pct"],
            "pca.cumulative_axis",
            "pca.cumulative_title",
        ),
    )
    for (ax, values, axis_key, title_key), color in zip(panels, colors(2), strict=True):
        ax.bar(names, values, color=color, alpha=P.bar_alpha, linewidth=0)
        ax.plot(
            names,
            values,
            "o-",
            color=THEME.ink,
            linewidth=P.line_width,
            markersize=P.marker_size,
            markeredgecolor=THEME.background,
        )
        for i, v in enumerate(values):
            ax.annotate(
                f"{v:.1f}%",
                (i, v),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=P.value_size,
                fontweight="bold",
                color=THEME.ink,
            )
        _value_label(ax, t(axis_key))
        _panel_title(ax, t(title_key))
        ax.tick_params(axis="x", labelsize=P.tick_size)
        ax.margins(y=P.headroom)
        ax.yaxis.grid(True, linestyle="--", alpha=THEME.grid_alpha, color=THEME.grid)
        ax.set_axisbelow(True)
    for value, color in (
        (threshold, THEME.grid),
        (P.strict_threshold, palettes.current().accent),
    ):
        axes[1].axhline(
            y=value,
            color=color,
            linestyle="--",
            lw=P.threshold_width,
            label=t("pca.threshold", value=value),
        )
    axes[1].legend(fontsize=P.tick_size, frameon=False, loc="lower right")
    sns.despine(fig=fig, top=True, right=True)
    fig.tight_layout()
    return np.asarray(axes)


@painted
def loadings_chart(
    model: Any,
    feature_names: Sequence[Hashable],
    *,
    pc_x: str = "PC1",
    pc_y: str = "PC2",
    figsize: tuple[float, float] | None = None,
) -> np.ndarray:
    """Heatmap of every loading, and ``pc_x`` against ``pc_y`` as paired bars.

    Returns
    -------
    ndarray of the two Axes.
    """
    table = pca.loadings(model, feature_names)
    for component in (pc_x, pc_y):
        if component not in table.columns:
            raise KeyError(f"component {component!r} is not in {list(table.columns)}")
    fig, axes = plt.subplots(1, 2, figsize=figsize or P.loadings_figsize, dpi=P.dpi)
    _suptitle(fig, t("pca.loadings_title"))
    sns.heatmap(
        table,
        annot=True,
        fmt=".3f",
        cmap=diverging_cmap(),
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=1.5,
        linecolor=THEME.background,
        cbar=True,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": P.loadings_annotation_size, "weight": "bold"},
        ax=axes[0],
    )
    _panel_title(axes[0], t("pca.all_components"))
    axes[0].tick_params(axis="x", rotation=0, labelsize=P.tick_size)

    x = np.arange(len(feature_names))
    width = P.pair_width
    for component, offset, color in zip(
        (pc_x, pc_y), (-width / 2, width / 2), colors(2), strict=True
    ):
        axes[1].bar(
            x + offset,
            table[component],
            width,
            label=component,
            color=color,
            alpha=P.pair_alpha,
            linewidth=0,
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(
        [unit_label(v) for v in feature_names],
        fontsize=P.tick_size,
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    axes[1].axhline(0, color=THEME.text, lw=P.zero_line_width)
    _value_label(axes[1], t("pca.loading"))
    _panel_title(axes[1], t("pca.compare", x=pc_x, y=pc_y))
    axes[1].legend(frameon=False)
    axes[1].yaxis.grid(True, linestyle="--", alpha=THEME.grid_alpha, color=THEME.grid)
    axes[1].set_axisbelow(True)
    sns.despine(ax=axes[1], top=True, right=True)
    fig.tight_layout()
    return np.asarray(axes)


@painted
def ppca_chart(
    w: Any,
    covariance: Any,
    feature_names: Sequence[Hashable],
    *,
    figsize: tuple[float, float] | None = None,
) -> np.ndarray:
    """Heatmaps of probabilistic PCA loadings ``W`` and model covariance ``C``.

    Returns
    -------
    ndarray of the two Axes.
    """
    loadings_w, model_c = pca.ppca_matrices(w, covariance, feature_names)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=figsize or P.ppca_figsize,
        dpi=P.dpi,
        gridspec_kw={"width_ratios": [loadings_w.shape[1] + 2, len(model_c) + 2]},
    )
    _suptitle(fig, t("pca.ppca_title"))
    for ax, matrix, title in (
        (axes[0], loadings_w, t("pca.ppca_w")),
        (axes[1], model_c, t("pca.ppca_c")),
    ):
        limit = float(np.abs(matrix.to_numpy()).max())
        sns.heatmap(
            matrix,
            annot=True,
            fmt=".2f",
            cmap=diverging_cmap(),
            center=0,
            vmin=-limit,
            vmax=limit,
            linewidths=1.5,
            linecolor=THEME.background,
            cbar=True,
            cbar_kws={"shrink": 0.8},
            annot_kws={"size": P.ppca_annotation_size, "weight": "bold"},
            ax=ax,
        )
        _panel_title(ax, title)
        ax.tick_params(axis="both", labelsize=P.tick_size)
    axes[0].tick_params(axis="x", rotation=0)
    for tick in axes[1].get_xticklabels():
        tick.set(rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    return np.asarray(axes)
