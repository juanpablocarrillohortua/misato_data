"""Charts of an evaluated :class:`~misato.evaluation.cross_validation.CVEvaluator`.

Layer: rendering. Requires the ``ml`` extra.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from misato._core.i18n import t
from misato._core.optional import require
from misato.config import palettes
from misato.config.theme import THEME
from misato.evaluation.cross_validation import CVEvaluator, crossing
from misato.plots._base import painted

P = THEME.evaluation

#: Long hyper-parameter names shortened on axis labels.
ABBREVIATIONS = {"n_features_to_select": "n_features", "sampling_strategy": "sampling"}


def _tight(ax: Axes) -> None:
    fig = ax.get_figure()
    if isinstance(fig, Figure):
        fig.tight_layout()


def _axes(ax: Axes | None, figsize: tuple[float, float]) -> Axes:
    if ax is not None:
        return ax
    _, new = plt.subplots(figsize=figsize)
    return new


def param_label(name: str) -> str:
    """Two-line label: the step, then the (abbreviated) parameter name.

    ``"select_vars__n_features_to_select"`` becomes ``select_vars`` over
    ``n_features``.
    """
    step, _, rest = name.partition("__")
    if not rest:
        return name
    rest = rest.replace("estimator__", "estimator ")
    return f"{step}\n{ABBREVIATIONS.get(rest, rest)}"


def value_text(value: Any) -> str:
    """Short text of a hyper-parameter value; NaN means it did not apply."""
    if isinstance(value, float | np.floating):
        return t("evaluation.not_applicable") if np.isnan(value) else f"{value:.3g}"
    return str(value)


@painted
def sets_chart(evaluator: CVEvaluator, ax: Axes | None = None) -> Axes:
    """Fold × hyper-parameter mosaic of the values the grid search chose.

    Each row is coloured by the full set its fold chose (set 1, the most
    chosen, first), so equal colours chose the same combination.
    """
    tables = evaluator.stability()
    labels, sets = tables["labels"], tables["sets"]
    params = list(labels.columns)
    n_folds, n_params = labels.shape
    set_of = {fold: n for n, folds in enumerate(sets["folds"]) for fold in folds}
    ax = _axes(ax, (1.5 * n_params + 2.5, 0.55 * n_folds + 2))
    for row, fold in enumerate(labels.index):
        color = palettes.current().sets[set_of[fold] % len(palettes.current().sets)]
        for col, param in enumerate(params):
            ax.add_patch(
                Rectangle(
                    (col - 0.5, row - 0.5),
                    1,
                    1,
                    facecolor=to_rgba(color, P.cell_alpha),
                    edgecolor=THEME.background,
                    linewidth=2,
                )
            )
            ax.text(
                col,
                row,
                value_text(labels.at[fold, param]),
                ha="center",
                va="center",
                fontsize=P.small_size,
                color=palettes.current().eval_ink,
            )
    ax.set_xlim(-0.5, n_params - 0.5)
    ax.set_ylim(n_folds - 0.5, -0.5)
    ax.set_xticks(
        range(n_params), labels=[param_label(p) for p in params], fontsize=P.small_size
    )
    ax.set_yticks(
        range(n_folds),
        labels=[
            t("evaluation.fold_set", fold=fold + 1, set=set_of[fold] + 1)
            for fold in labels.index
        ],
        fontsize=P.small_size,
    )
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    first = sets.iloc[0]
    ax.set_title(
        t(
            "evaluation.sets_title",
            count=int(first["count"]),
            folds=n_folds,
            pct=first["pct"],
            n_sets=len(sets),
        )
    )
    return ax


@painted
def params_chart(evaluator: CVEvaluator, ax: Axes | None = None) -> Axes:
    """One 100 % bar per hyper-parameter, one segment per value chosen.

    A segment's width is the share of outer folds that chose that value;
    the stability (the modal value's share) is noted on the right.
    """
    tables = evaluator.stability()
    values, parameters = tables["values"], tables["parameters"]
    params = list(parameters.index)
    stability = dict(zip(params, parameters["stability"].astype(float), strict=True))
    ax = _axes(ax, (P.params_width, 0.7 * len(params) + 1.5))
    ramp = palettes.current().value_ramp
    for row, param in enumerate(params):
        data = values[values["parameter"] == param]
        left = 0.0
        for rank, (value, pct) in enumerate(
            zip(data["value"], data["pct"], strict=True)
        ):
            ax.barh(
                row,
                pct,
                left=left,
                height=0.6,
                color=ramp[min(rank, len(ramp) - 1)],
                edgecolor=THEME.background,
                linewidth=2,
            )
            if pct >= P.min_labelled_pct:
                ax.text(
                    left + pct / 2,
                    row,
                    value_text(value),
                    ha="center",
                    va="center",
                    fontsize=P.small_size,
                    color="white" if rank == 0 else palettes.current().eval_ink,
                )
            left += pct
        ax.text(
            101.5,
            row,
            f"{stability[param]:.0f} %",
            va="center",
            fontsize=P.small_size,
            color=palettes.current().eval_text,
        )
    ax.set_xlim(0, 100)
    ax.set_ylim(len(params) - 0.5, -0.5)
    ax.set_yticks(
        range(len(params)),
        labels=[param_label(p) for p in params],
        fontsize=P.small_size,
    )
    ax.set_xlabel(t("evaluation.pct_folds"))
    ax.set_title(t("evaluation.params_title"))
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    return ax


@painted
def pr_curves(
    evaluator: CVEvaluator,
    thresholds: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
    ax: Axes | None = None,
) -> Axes:
    """Precision-recall curve of each fold with the thresholds ``k`` marked."""
    metrics = require("sklearn.metrics")
    evaluator._require_cv()
    assert evaluator.probas is not None
    ax = _axes(ax, P.pr_figsize)
    for fold, (y_te, proba) in enumerate(evaluator.probas):
        precision, recall, cuts = metrics.precision_recall_curve(y_te, proba)
        ap = metrics.average_precision_score(y_te, proba)
        (line,) = ax.plot(
            recall,
            precision,
            alpha=0.5,
            label=t("evaluation.fold_ap", fold=fold + 1, ap=ap),
        )
        for k in thresholds:
            i = np.argmin(np.abs(cuts - k))
            ax.scatter(recall[i], precision[i], color=line.get_color(), s=40, zorder=5)
            if fold == 0:
                ax.annotate(
                    f"k={k}",
                    (recall[i], precision[i]),
                    textcoords="offset points",
                    xytext=(5, 5),
                    fontsize=P.small_size,
                    alpha=0.8,
                )
    ax.set_xlabel(t("evaluation.recall"))
    ax.set_ylabel(t("evaluation.precision"))
    ax.set_title(t("evaluation.pr_title"))
    ax.legend(loc="best")
    ax.grid(True, linestyle="--", alpha=0.6)
    return ax


def _band(
    ax: Axes, ks: np.ndarray, mean: np.ndarray, std: np.ndarray, label: str, color: str
) -> None:
    ax.plot(ks, mean, label=label, color=color, lw=2)
    ax.fill_between(
        ks,
        np.clip(mean - std, 0, 1),
        np.clip(mean + std, 0, 1),
        color=color,
        alpha=0.15,
    )


@painted
def threshold_curve(
    evaluator: CVEvaluator,
    thresholds: Sequence[float] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Mean precision and recall across folds against the threshold ``k``.

    The point where the two curves cross is marked.
    """
    table = evaluator.threshold_tradeoff(thresholds)
    ks = table.index.to_numpy()
    precision = table["precision_mean"].to_numpy()
    recall = table["recall_mean"].to_numpy()
    ax = _axes(ax, P.curve_figsize)
    _band(
        ax,
        ks,
        precision,
        table["precision_std"].to_numpy(),
        t("evaluation.mean_precision"),
        palettes.current().first_series,
    )
    _band(
        ax,
        ks,
        recall,
        table["recall_std"].to_numpy(),
        t("evaluation.mean_recall"),
        palettes.current().second_series,
    )
    k, value = crossing(table)
    ax.axvline(x=k, color=palettes.current().reference, linestyle="--", alpha=0.7)
    ax.scatter([k], [value], color=palettes.current().threshold, zorder=5)
    ax.annotate(
        t("evaluation.crossing", k=k),
        (k, value),
        xytext=(15, -15),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": THEME.ink, "lw": 0.8},
    )
    ax.set_xlabel(t("evaluation.threshold_axis"))
    ax.set_ylabel(t("evaluation.score"))
    ax.set_title(t("evaluation.tradeoff_title"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="best")
    ax.grid(True, linestyle="--", alpha=0.5)
    _tight(ax)
    return ax


@painted
def train_test_chart(evaluator: CVEvaluator, ax: Axes | None = None) -> Axes:
    """Grouped bars of each metric's mean ± std on train and test rows."""
    table = evaluator.train_test()
    metrics = list(table.index)
    ax = _axes(ax, P.curve_figsize)
    x = np.arange(len(metrics))
    width = P.pair_width
    for shift, split, color in (
        (-width / 2, "train", palettes.current().first_series),
        (width / 2, "test", palettes.current().second_series),
    ):
        bars = ax.bar(
            x + shift,
            table[f"{split}_mean"],
            width,
            yerr=table[f"{split}_std"],
            capsize=4,
            color=color,
            alpha=0.85,
            label=t("evaluation.split_label", split=t(f"evaluation.{split}")),
        )
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=P.small_size)
    low = (
        table[["train_mean", "test_mean"]].to_numpy()
        - table[["train_std", "test_std"]].to_numpy()
    ).min()
    ax.axhline(0, color=palettes.current().reference, lw=0.8)
    ax.set_xticks(x, metrics)
    ax.set_xlabel(t("evaluation.metric"))
    ax.set_ylabel(t("evaluation.score"))
    ax.set_title(t("evaluation.train_test_title"))
    ax.set_ylim(min(0, low - 0.05), 1.05)  # kappa can be negative
    ax.legend(loc="best")
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    _tight(ax)
    return ax


@painted
def confusion_chart(evaluator: CVEvaluator, ax: Axes | None = None) -> Axes:
    """Confusion matrix of the pooled out-of-fold predictions."""
    metrics = require("sklearn.metrics")
    display = metrics.ConfusionMatrixDisplay(confusion_matrix=evaluator.confusion())
    display.plot(cmap=palettes.current().confusion_cmap, ax=ax)
    result: Axes = display.ax_
    return result


__all__ = [
    "confusion_chart",
    "param_label",
    "params_chart",
    "pr_curves",
    "sets_chart",
    "threshold_curve",
    "train_test_chart",
    "value_text",
]
