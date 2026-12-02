"""Drawing of the three-panel normality report (histogram | boxplot | Q-Q).

Layer: rendering (private). Draws a :class:`~misato.stats.normality.NormalityReport`;
every statistic comes from it, nothing is tested here.
"""

from __future__ import annotations

import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy import stats

from misato._core.binning import default_bins
from misato._core.i18n import t
from misato.config import palettes
from misato.config.defaults import (
    LILLIEFORS_P_FLOOR,
    NORMALITY_MAX_BINS,
    NORMALITY_MIN_BINS,
    WHISKER_IQR,
)
from misato.config.theme import THEME
from misato.stats.normality import NormalityReport, TestResult

P = THEME.normality


def _unit(report: NormalityReport) -> str:
    column = str(report.column)
    if report.mode == "log_transformation":
        return f"{column} [{report.transform}]"
    if report.mode == "log_scale":
        return t("normality.unit_log_axis", column=column)
    return column


def _subtitle(report: NormalityReport) -> str:
    scale = {
        "log_transformation": t("normality.scale_log"),
        "log_scale": t("normality.scale_log_axis"),
        "identity": t("normality.scale_original"),
    }[report.mode]
    parts = [scale, f"n = {report.n:,}"]
    if report.n_dropped:
        parts.append(t("normality.dropped_missing", n=report.n_dropped))
    if report.n_dropped_nonpositive:
        parts.append(t("normality.dropped_nonpositive", n=report.n_dropped_nonpositive))
    if report.mode == "log_transformation":
        parts.append(t("normality.transformation", transform=report.transform))
    return " · ".join(parts)


def _panel_title(ax: Axes, text: str) -> None:
    ax.set_title(
        text,
        loc="left",
        fontsize=P.panel_title_size,
        fontweight="bold",
        pad=P.panel_title_pad,
        color=palettes.current().heading,
    )


def _density(xs: np.ndarray, log_bins: bool) -> tuple[np.ndarray, np.ndarray]:
    """Density histogram, binned on log10(x) under a log axis (edges in x units)."""
    base = np.log10(xs) if log_bins else xs
    bins = default_bins(base, NORMALITY_MIN_BINS, NORMALITY_MAX_BINS)
    counts, edges = np.histogram(base, bins=bins)
    density = counts / (counts.sum() * np.diff(edges))
    return density, (10**edges if log_bins else edges)


def _hist_panel(
    ax: Axes,
    report: NormalityReport,
    color: str,
    kde: bool,
    kde_max_n: int,
    random_state: int,
) -> None:
    xs, log_axis = report.values, report.mode == "log_scale"
    ax.grid(axis="y", color=THEME.grid, linestyle="-", linewidth=1, zorder=0)
    density, edges = _density(xs, log_axis)
    ax.stairs(
        density,
        edges,
        fill=True,
        facecolor=color,
        edgecolor="none",
        alpha=P.fill_alpha,
        zorder=2,
    )
    if kde and not report.degenerate:
        sample = xs
        if xs.size > kde_max_n:
            sample = np.random.default_rng(random_state).choice(
                xs, kde_max_n, replace=False
            )
        sns.kdeplot(
            x=sample,
            ax=ax,
            log_scale=log_axis,
            color=THEME.ink,
            linewidth=P.kde_width,
            zorder=3,
        )
    if log_axis:
        ax.set_xscale("log")
    ax.axvline(
        report.median,
        color=THEME.ink,
        ls="--",
        lw=P.median_width,
        zorder=4,
        label=t("normality.median", value=report.median),
    )
    ax.axvline(
        report.mean,
        color=palettes.current().accent,
        ls=":",
        lw=P.mean_width,
        zorder=4,
        label=t("normality.mean", value=report.mean),
    )
    ax.legend(frameon=False, fontsize=P.legend_size, loc="upper right")
    _panel_title(ax, t("normality.hist_title"))
    ax.set_xlabel(_unit(report), fontsize=P.label_size, fontweight="medium")
    ax.set_ylabel(t("normality.density"), fontsize=P.label_size, fontweight="medium")


def _box_panel(
    ax: Axes,
    report: NormalityReport,
    color: str,
    max_fliers: int,
    random_state: int,
) -> None:
    xs, n = report.values, report.n
    ax.grid(axis="x", color=THEME.grid, linestyle="-", linewidth=1, zorder=0)
    # Tukey fences in the original space; xs is sorted, so binary search.
    reach = WHISKER_IQR * report.iqr
    low, high = report.q1 - reach, report.q3 + reach
    i_low = int(np.searchsorted(xs, low, side="left"))
    i_high = int(np.searchsorted(xs, high, side="right"))
    outliers = np.concatenate([xs[:i_low], xs[i_high:]])
    ax.bxp(
        [
            {
                "label": "",
                "med": report.median,
                "q1": report.q1,
                "q3": report.q3,
                "whislo": xs[i_low] if i_low < n else xs[0],
                "whishi": xs[i_high - 1] if i_high > 0 else xs[-1],
                "fliers": [],
            }
        ],
        positions=[0],
        orientation="horizontal",
        widths=P.box_width,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": color, "edgecolor": "none", "alpha": P.fill_alpha},
        medianprops={"color": THEME.ink, "linewidth": P.median_line_width},
        whiskerprops={"color": palettes.current().muted, "linewidth": P.whisker_width},
        capprops={"color": palettes.current().muted, "linewidth": P.whisker_width},
        zorder=2,
    )
    ax.set_ylim(-P.box_half_height, P.box_half_height)
    if report.mode == "log_scale":
        ax.set_xscale("log")
    if outliers.size:
        drawn = outliers
        if outliers.size > max_fliers:
            drawn = np.random.default_rng(random_state).choice(
                outliers, max_fliers, replace=False
            )
        jitter = np.random.default_rng(random_state).uniform(
            -P.flier_jitter, P.flier_jitter, drawn.size
        )
        ax.scatter(
            drawn,
            jitter,
            s=P.flier_size,
            color=palettes.current().muted,
            alpha=P.flier_alpha,
            edgecolors="none",
            zorder=3,
        )
    ax.scatter(
        [report.mean],
        [0],
        marker="D",
        s=P.mean_marker_size,
        color=palettes.current().accent,
        zorder=5,
    )
    _panel_title(ax, t("normality.box_title"))
    ax.set_xlabel(_unit(report), fontsize=P.label_size, fontweight="medium")
    ax.set_yticks([])
    _note(
        ax,
        t(
            "normality.box_summary",
            iqr=report.iqr,
            n=outliers.size,
            share=outliers.size / n,
        ),
        (0.02, 0.04),
        "left",
        palettes.current().note_edge,
        linespacing=1.5,
    )


def _qq_panel(ax: Axes, report: NormalityReport, color: str, max_points: int) -> None:
    xs, n, log_axis = report.values, report.n, report.mode == "log_scale"
    ax.grid(color=THEME.grid, linestyle="-", linewidth=1, zorder=0)
    # Quantile subsampling keeps the exact shape of the tails.
    index = (
        np.unique(np.linspace(0, n - 1, max_points).astype(np.int64))
        if n > max_points
        else np.arange(n)
    )
    theoretical = stats.norm.ppf((index + 0.5) / n)  # Hazen plotting positions
    ax.scatter(
        theoretical,
        xs[index],
        s=P.qq_point_size,
        color=color,
        alpha=P.qq_alpha,
        edgecolors="none",
        zorder=2,
    )
    if log_axis:
        ax.set_yscale("log")
    # Reference line through the quartiles; on a log axis it is fitted on
    # log10(x), so it then checks lognormality.
    tq1, tq3 = stats.norm.ppf([0.25, 0.75])
    if report.iqr > 0:
        ref_x = np.array([theoretical[0], theoretical[-1]])
        if log_axis:
            lq1, lq3 = np.percentile(np.log10(xs), [25, 75])
            ref_y = 10 ** (lq1 + (lq3 - lq1) / (tq3 - tq1) * (ref_x - tq1))
            label = t("normality.reference_log")
        else:
            ref_y = report.q1 + report.iqr / (tq3 - tq1) * (ref_x - tq1)
            label = t("normality.reference")
        ax.plot(
            ref_x,
            ref_y,
            color=palettes.current().accent,
            linewidth=P.reference_width,
            zorder=3,
            label=label,
        )
        ax.legend(frameon=False, fontsize=P.legend_size, loc="upper left")
    _panel_title(ax, t("normality.qq_title_log" if log_axis else "normality.qq_title"))
    ax.set_xlabel(
        t("normality.theoretical"), fontsize=P.label_size, fontweight="medium"
    )
    ax.set_ylabel(
        t("normality.observed", unit=_unit(report)),
        fontsize=P.label_size,
        fontweight="medium",
    )


def _p_text(name: str, p: float) -> str:
    if name.startswith("Lilliefors") and p <= LILLIEFORS_P_FLOOR:
        return f"< {LILLIEFORS_P_FLOOR:g}"  # floor of the statsmodels table
    if p <= 0.0:
        return "< 1e-300"  # an exact zero is underflow
    return f"= {p:.4f}" if p >= 1e-4 else f"= {p:.2e}"


def test_block(result: TestResult, hypothesis: str, alpha: float) -> str:
    """The text describing one test: hypothesis, test, statistic, decision."""
    head = f"{hypothesis}\n{result.name} · n = {result.n:,}"
    na = t("normality.not_available")
    statistic = f"{result.statistic:,.5g}" if np.isfinite(result.statistic) else na
    if not np.isfinite(result.p_value):
        line = t("normality.statistic", statistic=statistic, p=f"= {na}")
        return f"{head}\n{line}\n{t('normality.inconclusive')}"
    p_text = _p_text(result.name, result.p_value)
    line = t("normality.statistic", statistic=statistic, p=p_text)
    verdict = t("normality.not_rejected" if result.is_normal else "normality.rejected")
    return f"{head}\n{line}\n{t('normality.decision', alpha=alpha, verdict=verdict)}"


def _verdict(ax: Axes, report: NormalityReport, color: str) -> None:
    if report.degenerate:
        blocks = [t("normality.constant")]
    else:
        hypothesis = (
            t("normality.h0_transform", transform=report.transform)
            if report.mode == "log_transformation"
            else t("normality.h0_data")
        )
        blocks = [test_block(report.test, hypothesis, report.alpha)]
        if report.raw_test is not None:
            raw = test_block(report.raw_test, t("normality.h0_raw"), report.alpha)
            blocks.append(raw)
        if report.mode == "log_scale":
            blocks.append(t("normality.caveat"))
    verdict = report.test.is_normal
    edge = (
        palettes.current().muted
        if verdict is None
        else (color if verdict else palettes.current().accent)
    )
    _note(
        ax,
        "\n\n".join(blocks),
        (0.97, 0.05),
        "right",
        edge,
        linespacing=1.25,
        size=P.note_size,
        edge_width=P.note_edge_width,
    )


def _note(
    ax: Axes,
    text: str,
    at: tuple[float, float],
    ha: str,
    edge: str,
    *,
    linespacing: float,
    size: float = P.legend_size,
    edge_width: float = 1.0,
) -> None:
    ax.text(
        *at,
        text,
        transform=ax.transAxes,
        fontsize=size,
        va="bottom",
        ha=ha,
        color=palettes.current().heading,
        linespacing=linespacing,
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": palettes.current().note_fill,
            "edgecolor": edge,
            "linewidth": edge_width,
        },
    )


def draw(
    fig: Figure,
    report: NormalityReport,
    *,
    color: str,
    kde: bool,
    max_qq_points: int,
    max_fliers: int,
    kde_max_n: int,
    random_state: int,
) -> None:
    """Draw the report on a figure that already holds three Axes in a row."""
    ax_hist, ax_box, ax_qq = fig.axes
    fig.text(
        0.06,
        0.955,
        t("normality.title", column=report.column),
        fontsize=P.title_size,
        fontweight="bold",
        color=THEME.ink,
    )
    fig.text(
        0.06,
        0.905,
        _subtitle(report),
        fontsize=P.subtitle_size,
        color=palettes.current().subtle,
    )
    _hist_panel(ax_hist, report, color, kde, kde_max_n, random_state)
    _box_panel(ax_box, report, color, max_fliers, random_state)
    _qq_panel(ax_qq, report, color, max_qq_points)
    _verdict(ax_qq, report, color)
    for ax in fig.axes:
        sns.despine(ax=ax, left=True, bottom=True)
        ax.tick_params(colors=palettes.current().subtle, labelsize=P.tick_size)
    top, left, right, bottom, wspace = P.margins
    fig.subplots_adjust(top=top, left=left, right=right, bottom=bottom, wspace=wspace)
