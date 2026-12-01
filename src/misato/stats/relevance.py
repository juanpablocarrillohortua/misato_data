"""Feature relevance: mutual information and a combined relevance score.

Layer: computation. Requires the ``ml`` extra (scikit-learn).

Will compute mutual information against a target and a weighted score that
combines normalised correlation and mutual information.

Absorbs: ``calcular_informacion_mutua`` and ``calcular_score_relevancia``
(mutual_inf_plot).
"""
