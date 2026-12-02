# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-12-02

### Changed

- **Breaking:** `plots.boxplot` draws only the outliers (values beyond
  1.5 IQR, the whisker reach) as dots in their box's colour, instead of
  every value in grey. Its `points=` argument is now `outliers=`.

### Added

- `plots.hist(..., kde=True)` draws a density curve over each histogram,
  scaled to the area of its bars (one curve per `hue` level).
- Three palettes named after the Evangelion pilots: `rei` (the original
  look, still the default), `misato` (dark) and `asuka` (warm). Switch with
  `set_option("palette", "misato")` or `option_context(palette=...)`; a
  chart's `palette=` argument also accepts the names for its group colours.

### Fixed

- `plots.boxplot(..., orient="h")` with a numeric `by` drew one vertical box
  per value of `x` (seaborn guessed the orientation); it now draws one
  horizontal box per level. Boxes of a `category`-dtype `by` are no longer
  shifted off their labels.
- `plots.boxplot` rotates only the category labels: a horizontal boxplot
  no longer turns its value-axis numbers by 45°.

## [0.1.1] - 2026-12-01

### Fixed

- The `geo` extra no longer installs IPython. `ipython>=8` upgraded
  Colab's pinned `ipython==7.34.0` and broke the runtime; `show_map` uses
  the notebook's own IPython, and a missing one now asks for
  `pip install "ipython"`.
- CI also tests on Google Colab's preinstalled versions
  (`tests/constraints-colab.txt`), where `misato[all]` must install
  without upgrading anything.

## [0.1.0] - 2026-12-01

### Added

- Ported every notebook helper into the package, each checked against the
  original output (same data and same text) by `tests/parity/`:
  - `plots`: `bars`, `segmented_bars`, `hist`, `faceted_hist`,
    `normality_report`, `boxplot`, `corr_matrix`, `target_correlation`,
    `relevance`, `credible_intervals`, `missing_matrix`, `scree`,
    `loadings_chart`, `ppca_chart`, `residuals_vs_fitted`, `residual_qq`,
    `ols_report`,
    and the cross-validation charts in `plots.evaluation`.
  - `stats`: `normality`, `association`, `correlation`, `relevance`,
    `intervals`, `probability`.
  - `diagnostics`: `vif` (flags VIF > 5), `condition_index`,
    `OLSDiagnostics` and `PCADiagnostics`, whose `report(plot=True)` gives
    every table, value and chart in one call (`OLSReport`: summary text
    equal to the original printout, residual, Q-Q and influence charts;
    `PCAReport`: variance, Kaiser count, loadings, scree and loadings
    charts).
  - `evaluation`: `CVEvaluator` (grouped stratified CV, nested grid search,
    cluster bootstrap).
  - `interactive`: 3D joint and conditional density charts, influence chart.
  - `geo`: bounding-box checks, landmark distances, folium maps.
  - `cache`: content-hashed disk cache.
- Options registry (`locale`, `cache_dir`), Spanish and English figure text.
- Architecture tests: layering (computation reaches rendering only through
  lazy imports inside drawing methods), no hex colours outside
  `config/palettes.py`, no global style changes, locale completeness,
  optional-extra hints.

### Fixed

- `geo.checks.point_inside` counts the box edges as inside, like the masks.

## [0.0.1]

### Added

- Package skeleton: `src/misato/` with the `config`, `_core`, `stats`,
  `diagnostics`, `evaluation`, `plots`, `interactive` and `geo` subpackages,
  packaging in `pyproject.toml`, and an import smoke test.
