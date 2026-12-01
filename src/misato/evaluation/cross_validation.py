"""Cross-validated evaluation of binary classifiers.

Layer: computation. Requires the ``ml`` extra.

Will provide ``CVEvaluator``: grouped / stratified folds, optional nested
grid search, threshold metrics and probability metrics, with results cached
through :mod:`misato.cache`.

Absorbs: ``EvaluadorCV`` (evaluador_cv), with its abbreviation table moved
to the locale files and its colours to :mod:`misato.config.palettes`.
"""
