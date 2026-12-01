"""Shared type aliases and result base types.

Layer: core.

Will define the ``Literal`` aliases used across the API (``Kind``,
``Labels``, ``Norm``, ``Method``, ``NegStrategy``, ``TestName``) and the base
dataclass that computation results inherit from (``to_frame()``,
``to_dict()``).

Absorbs: the ``Labels`` / ``Norm`` / ``Method`` literals duplicated in
fancy_barplot, fancy_hist, segmented_bars and fancy_corr_matrix.
"""
