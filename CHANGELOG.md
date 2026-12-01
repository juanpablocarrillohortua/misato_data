# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `OLSDiagnostics.report(df=None, *, alpha=None, hc3=False)` returns an
  `OLSReport` with every OLS diagnostic at once; `str(report)` is the
  summary text (same as the original full report's printout).
- `plots.diagnostics.ols_report(model)`: residuals-vs-fitted and Q-Q plot
  side by side.

## [0.1.0] - 2026-12-01

### Added

- Ported every notebook helper into the package, each checked against the
  original output (same data and same text) by `tests/parity/`:
  - `plots`: `bars`, `segmented_bars`, `hist`, `faceted_hist`,
    `normality_report`, `boxplot`, `corr_matrix`, `target_correlation`,
    `relevance`, `credible_intervals`, `missing_matrix`, `scree`,
    `loadings_chart`, `ppca_chart`, `residuals_vs_fitted`, `residual_qq`,
    and the cross-validation charts in `plots.evaluation`.
  - `stats`: `normality`, `association`, `correlation`, `relevance`,
    `intervals`, `probability`.
  - `diagnostics`: `vif`, `condition_index`, `OLSDiagnostics`, PCA tables.
  - `evaluation`: `CVEvaluator` (grouped stratified CV, nested grid search,
    cluster bootstrap).
  - `interactive`: 3D joint and conditional density charts, influence chart.
  - `geo`: bounding-box checks, landmark distances, folium maps.
  - `cache`: content-hashed disk cache.
- Options registry (`locale`, `cache_dir`), Spanish and English figure text.
- Architecture tests: layering, no hex colours outside `config/palettes.py`,
  no global style changes, locale completeness, optional-extra hints.

### Fixed

- `geo.checks.point_inside` counts the box edges as inside, like the masks.

## [0.0.1]

### Added

- Package skeleton: `src/misato/` with the `config`, `_core`, `stats`,
  `diagnostics`, `evaluation`, `plots`, `interactive` and `geo` subpackages,
  packaging in `pyproject.toml`, and an import smoke test.
