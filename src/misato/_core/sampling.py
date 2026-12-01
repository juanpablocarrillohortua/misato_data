"""Draw-time subsampling for large columns.

Layer: core.

Will cap what is *drawn* (Q-Q points, boxplot outliers, KDE rows,
correlation rows for Kendall) while statistics still use every row, using a
reproducible ``random_state``.

Absorbs: the ``max_qq_points`` / ``max_fliers`` / ``kde_max_n`` handling of
triple_plot and the Kendall subsampling of fancy_corr_matrix.
"""
