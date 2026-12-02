"""The visual theme: font sizes, spacing and which palette colour plays which role.

Layer: config. Colours are referenced from :mod:`misato.config.palettes`,
never written here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from misato.config import palettes


@dataclass(frozen=True)
class NormalityPanel:
    """Sizes of the three-panel normality report."""

    figsize: tuple[float, float] = (17.0, 5.6)
    title_size: float = 20.0
    subtitle_size: float = 12.5
    panel_title_size: float = 14.0
    panel_title_pad: float = 15.0
    label_size: float = 11.0
    legend_size: float = 9.5
    tick_size: float = 9.5
    note_size: float = 8.5
    fill_alpha: float = 0.85
    kde_width: float = 1.6
    median_width: float = 1.4
    mean_width: float = 1.8
    box_width: float = 0.45
    box_half_height: float = 0.6
    median_line_width: float = 2.0
    whisker_width: float = 1.3
    flier_size: float = 12.0
    flier_alpha: float = 0.45
    flier_jitter: float = 0.06
    mean_marker_size: float = 45.0
    qq_point_size: float = 11.0
    qq_alpha: float = 0.6
    reference_width: float = 1.8
    note_edge_width: float = 1.4
    margins: tuple[float, float, float, float, float] = (0.78, 0.06, 0.97, 0.13, 0.25)
    """``subplots_adjust`` top, left, right, bottom, wspace."""


@dataclass(frozen=True)
class IntervalPanel:
    """Sizes of the credible-interval figure."""

    figsize: tuple[float, float] = (11.0, 6.0)
    height_ratios: tuple[float, float] = (2.0, 1.4)
    title_size: float = 18.0
    subtitle_size: float = 11.5
    label_size: float = 10.5
    tick_size: float = 9.5
    value_size: float = 8.5
    curve_points: int = 600
    curve_width: float = 1.6
    mean_width: float = 1.4
    bar_width: float = 5.0
    mean_marker_size: float = 4.0
    value_offset: float = 0.28
    #: Tail mass left outside the density curve.
    tail: float = 0.001
    margins: tuple[float, float, float, float, float] = (0.84, 0.10, 0.97, 0.10, 0.12)
    """``subplots_adjust`` top, left, right, bottom, hspace."""


@dataclass(frozen=True)
class CorrelationPanel:
    """Sizes of correlation heatmaps and the relevance chart."""

    cell_line_width: float = 1.5
    matrix_colorbar_shrink: float = 0.8
    max_annotation_size: float = 12.0
    min_annotation_size: float = 6.0
    target_figsize: tuple[float, float] = (6.0, 10.0)
    target_dpi: int = 150
    target_colorbar_shrink: float = 0.7
    target_title_size: float = 15.0
    target_subtitle_size: float = 9.0
    relevance_figsize: tuple[float, float] = (10.0, 8.0)
    relevance_title_size: float = 22.0
    relevance_subtitle_size: float = 13.0
    relevance_bar_height: float = 0.6
    relevance_value_size: float = 9.0
    relevance_label_size: float = 11.0
    relevance_value_offset: float = 0.008
    relevance_xmax: float = 1.12
    relevance_margins: tuple[float, float, float, float] = (0.90, 0.18, 0.95, 0.10)
    """``subplots_adjust`` top, left, right, bottom."""


@dataclass(frozen=True)
class PCAPanel:
    """Sizes of the PCA charts."""

    scree_figsize: tuple[float, float] = (13.0, 5.0)
    loadings_figsize: tuple[float, float] = (14.0, 5.0)
    ppca_figsize: tuple[float, float] = (16.0, 6.5)
    dpi: int = 120
    suptitle_size: float = 14.0
    title_size: float = 12.0
    title_pad: float = 12.0
    label_size: float = 11.0
    label_pad: float = 10.0
    tick_size: float = 9.0
    value_size: float = 9.0
    bar_alpha: float = 0.75
    pair_alpha: float = 0.85
    pair_width: float = 0.35
    line_width: float = 2.0
    marker_size: float = 7.0
    threshold_width: float = 1.5
    zero_line_width: float = 0.8
    headroom: float = 0.08
    loadings_annotation_size: float = 7.0
    ppca_annotation_size: float = 8.0
    #: Second, stricter variance threshold drawn on the cumulative panel.
    strict_threshold: int = 95


@dataclass(frozen=True)
class EvaluationPanel:
    """Sizes of the cross-validation charts."""

    pr_figsize: tuple[float, float] = (9.0, 6.0)
    curve_figsize: tuple[float, float] = (9.0, 5.0)
    params_width: float = 9.0
    small_size: float = 8.0
    cell_alpha: float = 0.35
    pair_width: float = 0.38
    #: Value segments narrower than this share (%) are left unlabelled.
    min_labelled_pct: float = 20.0


@dataclass(frozen=True)
class InteractivePanel:
    """Sizes of the plotly figures."""

    discrete_size: tuple[int, int] = (900, 650)
    continuous_size: tuple[int, int] = (1100, 600)
    conditional_size: tuple[int, int] = (1300, 780)
    bar_width: float = 0.6
    tick_size: int = 11
    wall_opacity: float = 0.75
    edge_width: int = 7
    surface_opacity: float = 0.4
    formula_size: int = 17
    status_size: int = 13
    slider_size: int = 15


@dataclass(frozen=True)
class MissingPanel:
    """Size of the missing-data matrix, which grows with the column count."""

    min_width: int = 10
    width_per_column: float = 0.35
    height: int = 5
    max_font: int = 10
    min_font: int = 6


@dataclass(frozen=True)
class Theme:
    """Sizes and roles shared by every static chart.

    The four surface colours are read from the current palette each time,
    so ``set_option("palette", ...)`` takes effect on the next chart.
    """

    @property
    def ink(self) -> str:
        """Titles, bar labels and other emphasised text."""
        return palettes.current().ink

    @property
    def text(self) -> str:
        """Axis labels and tick labels."""
        return palettes.current().text

    @property
    def grid(self) -> str:
        """Grid lines."""
        return palettes.current().grid

    @property
    def background(self) -> str:
        """Figure and axes background."""
        return palettes.current().background

    title_size: float = 18.0
    title_pad: float = 20.0
    panel_title_size: float = 13.0
    panel_title_pad: float = 12.0
    label_size: float = 12.0
    label_pad: float = 12.0
    tick_size: float = 10.0
    annotation_size: float = 11.0
    small_annotation_size: float = 9.0
    legend_size: float = 10.0

    bar_width: float = 0.62
    #: Share of each bin a histogram bar fills (alone, and split by hue).
    hist_fill: float = 0.98
    grouped_hist_fill: float = 0.9
    hist_kde_width: float = 2.0
    hist_kde_halo: float = 1.6
    grouped_bar_width: float = 0.7
    bar_label_padding: float = 4.0
    headroom: float = 0.05
    headroom_with_labels: float = 0.14

    figsize: tuple[float, float] = (9.0, 7.0)
    grouped_figsize: tuple[float, float] = (10.0, 6.0)
    panel_size: tuple[float, float] = (4.5, 4.0)
    facet_height: float = 3.5
    facet_aspect: float = 1.2
    facet_title_size: float = 11.0
    facet_title_pad: float = 10.0
    facet_suptitle_size: float = 14.0
    facet_top: float = 0.85
    facet_alpha: float = 0.6
    grid_alpha: float = 0.3

    box_title_size: float = 14.0
    box_label_size: float = 11.0
    box_label_pad: float = 10.0
    box_width: float = 0.45
    box_linewidth: float = 1.2
    box_alpha: float = 0.75
    box_rotation: float = 45.0
    outlier_size: float = 34.0
    outlier_alpha: float = 0.9
    outlier_edge_width: float = 0.9
    jitter: float = 0.08
    box_figsize: tuple[float, float] = (10.0, 6.0)
    box_figsize_horizontal: tuple[float, float] = (10.0, 7.0)

    diagnostics_figsize: tuple[float, float] = (8.0, 5.0)
    ols_report_figsize: tuple[float, float] = (14.0, 5.0)
    diagnostics_alpha: float = 0.65
    influence_opacity: float = 0.7

    normality: NormalityPanel = field(default_factory=NormalityPanel)
    intervals: IntervalPanel = field(default_factory=IntervalPanel)
    correlation: CorrelationPanel = field(default_factory=CorrelationPanel)
    pca: PCAPanel = field(default_factory=PCAPanel)
    evaluation: EvaluationPanel = field(default_factory=EvaluationPanel)
    interactive: InteractivePanel = field(default_factory=InteractivePanel)
    missing: MissingPanel = field(default_factory=MissingPanel)


THEME = Theme()
