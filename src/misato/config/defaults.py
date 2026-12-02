"""Numeric thresholds, limits and sampling caps.

Layer: config. Each value is a decision made once here and read everywhere
else.
"""

from __future__ import annotations

from typing import Final

#: More small-multiple panels than this almost always means a continuous
#: variable was passed as the segment.
MAX_PANELS: Final = 20

#: Range the automatically computed number of histogram bins is clipped to.
MIN_BINS: Final = 5
MAX_BINS: Final = 60
#: Boxplot whiskers reach this many interquartile ranges past the box
#: (Tukey's fences); values beyond them are the outliers.
WHISKER_IQR: Final = 1.5
#: Points at which a histogram's density curve is evaluated.
KDE_GRID: Final = 200

# --- Normality --------------------------------------------------------
#: Significance level used when a test is called with ``alpha=None``.
ALPHA: Final = 0.05
#: Above this n the Shapiro-Wilk p-value approximation stops being
#: reliable, so ``test="auto"`` switches to D'Agostino-Pearson K².
SHAPIRO_MAX_N: Final = 5_000
#: statsmodels floors the Lilliefors p-value here: below it is a bound,
#: not a measurement.
LILLIEFORS_P_FLOOR: Final = 1e-3
#: Unique-value ratio below which a sample counts as heavily tied, which
#: voids tests that assume a continuous distribution.
TIES_UNIQUE_RATIO: Final = 0.8
#: Fewest observations a normality analysis accepts.
MIN_N: Final = 8
#: Bin-count range of the normality panel's density histogram.
NORMALITY_MIN_BINS: Final = 10
NORMALITY_MAX_BINS: Final = 120
#: Drawing caps for large columns: every row is still tested.
MAX_QQ_POINTS: Final = 5_000
MAX_FLIERS: Final = 2_000
KDE_MAX_N: Final = 20_000

# --- Credible intervals -----------------------------------------------
#: Simulated draws used by the sampled (MCMC) interval methods.
N_SIM: Final = 100_000
#: Seed of the sampled interval methods.
INTERVAL_SEED: Final = 42

# --- Correlation and relevance ----------------------------------------
#: Kendall's tau is O(n²); above this many rows it runs on a sample.
KENDALL_MAX: Final = 20_000
KENDALL_SEED: Final = 0
#: Seed of the mutual-information estimator.
RELEVANCE_SEED: Final = 42

# --- Association tests ------------------------------------------------
#: Smallest group (or table margin) a dependence test keeps.
N_MIN: Final = 3
#: Whole-number columns with at most this many values count as categorical.
MAX_CATEGORIES: Final = 10
#: Group normality uses Shapiro-Wilk below this n, D'Agostino-Pearson above.
GROUP_SHAPIRO_MAX_N: Final = 50
#: Expected cell count below which chi-square is doubtful (Fisher on 2x2).
MIN_EXPECTED: Final = 5
#: Cochran: at most this share (%) of cells may expect fewer than MIN_EXPECTED.
COCHRAN_MAX_PCT: Final = 20
#: Standardised residual above which a cell is reported as notable.
RESIDUAL_MIN: Final = 2.0
#: Most cells listed in a residual post-hoc.
MAX_POSTHOC_CELLS: Final = 6

# --- Multicollinearity --------------------------------------------------
#: Usual rule of thumb: a VIF above this flags a predictor.
VIF_HIGH: Final = 5.0
#: Classic condition-index threshold for near collinearity.
CONDITION_HIGH: Final = 30.0

# --- Regression diagnostics -------------------------------------------
#: |studentized residual| above this marks an outlier in y.
STUDENTIZED_LIMIT: Final = 2.0
#: Leverage above LEVERAGE_FACTOR * k / n marks an outlier in x.
LEVERAGE_FACTOR: Final = 2.0
#: Cook's distance above COOK_FACTOR / n marks an influential point.
COOK_FACTOR: Final = 4.0

# --- PCA ----------------------------------------------------------------
#: Cumulative explained variance (%) the scree chart marks as enough.
SCREE_THRESHOLD: Final = 80

# --- Cross-validated evaluation ---------------------------------------
#: Outer (and inner, with a grid) stratified group folds.
CV_FOLDS: Final = 5
#: Seed of the outer splitter; the inner one uses CV_SEED + 1.
CV_SEED: Final = 42
#: Bootstrap replicates of the confidence intervals.
N_BOOT: Final = 1_000

# --- Joint and conditional densities -----------------------------------
#: Range of the given variable sliced by a conditional density.
CONDITIONAL_QUANTILES: Final = (0.02, 0.98)

# --- Geography ----------------------------------------------------------
#: Mean Earth radius used by haversine distances.
EARTH_RADIUS_KM: Final = 6371.0
#: Initial zoom of point maps.
MAP_ZOOM: Final = 11
