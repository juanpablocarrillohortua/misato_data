"""Numeric thresholds, limits and sampling caps.

Layer: config.

Will define statistical and rendering defaults in one place: ``ALPHA``,
``SHAPIRO_MAX_N``, ``LILLIEFORS_P_FLOOR``, ``TIES_UNIQUE_RATIO``, ``MIN_N``,
``MIN_EXPECTED`` (chi-squared cell count), ``RESIDUAL_MIN``, ``VIF_HIGH``,
``CONDITION_HIGH``, ``KENDALL_MAX``, ``MAX_PANELS``, ``MIN_BINS`` /
``MAX_BINS``, ``MAX_QQ_POINTS``, ``MAX_FLIERS``, ``KDE_MAX_N``.

Absorbs the module-level constants of triple_plot, target_against_features,
vif_resume, fancy_corr_matrix, fancy_hist and segmented_bars.
"""
