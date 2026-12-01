"""Every colour used by the package. The only file allowed to contain hex codes.

Layer: config.

Will define named palettes (categorical, binary, sequential, diverging,
semantic positive/negative, dataset split colours, map marker colours) and
the resolver that turns ``palette=None | str | list | dict`` plus a number of
levels into concrete colours, extending with a generated palette when there
are more levels than colours.

Absorbs: ``PALETTE`` (fancy_barplot, fancy_hist, segmented_bars, map_graph),
``_colors()`` (fancy_barplot, fancy_hist, segmented_bars),
``PALETA_CONJUNTOS`` and ``RAMPA_VALORES`` (evaluador_cv), ``MARKER_HEX``
(map_graph), ``ROW_COLORS`` (cred_intervals), the hard-coded ``"mako"`` and
``"Tealgrn"`` defaults and ``color="#7b51d3"`` (mutual_inf_plot).
"""
