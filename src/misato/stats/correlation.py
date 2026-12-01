"""Correlation matrices and correlation against a target.

Layer: computation.

Will compute Pearson, Spearman and Kendall (subsampled above a size limit)
as a full matrix or as one vector against a target.

Absorbs: the computation parts of fancy_corr_matrix, corr_vector and
``calcular_correlacion`` (mutual_inf_plot).
"""
