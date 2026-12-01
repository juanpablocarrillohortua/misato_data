"""Normality tests: Shapiro-Wilk, D'Agostino-Pearson K-squared, Lilliefors.

Layer: computation.

Will run a registered test (``test="auto"`` picks by sample size), return
the statistic, p-value, verdict and the n actually tested, describe the
distribution (mean, median, std, skew, kurtosis), and warn on heavily tied
data.

Absorbs: the test logic of triple_plot (``normality_report`` keeps only its
chart in :mod:`misato.plots.distribution`).
"""
