"""Value transformations and the metadata that keeps axis labels honest.

Layer: core.

Will implement the log10 / shift / signed / drop strategies for non-positive
values and return what was applied (and how many rows were changed or
dropped) alongside the data.

Absorbs: the ``neg_strategy`` and ``log_scale`` / ``log_transformation``
logic of triple_plot.
"""
