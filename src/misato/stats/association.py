"""Dependence between variables: categorical-categorical and numeric-categorical.

Layer: computation.

Will provide chi-squared / Fisher with Cramer's V and standardised
residuals, ANOVA / Kruskal-Wallis with effect sizes, and a single
target-versus-features summary that dispatches on variable kind.

Absorbs: ``hub_pruebas_cat_cat`` (cat_cat_dep), ``hub_pruebas_num_cat``
(cat_num_dep) and ``test_features_against_target``
(target_against_features).
"""
