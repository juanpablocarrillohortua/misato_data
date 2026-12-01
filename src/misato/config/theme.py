"""The visual theme: fonts, sizes, text and grid colours, layout.

Layer: config.

Will define a frozen ``Theme`` dataclass that renders to a matplotlib
``rcParams`` mapping (applied only inside ``matplotlib.rc_context``), builds
the sequential and diverging colormaps from :mod:`misato.config.palettes`,
and is the source for the plotly template in :mod:`misato.interactive`.

Absorbs: ``INK/TXT/GRID`` (fancy_barplot, fancy_hist, segmented_bars),
``C_DARK/C_MID/C_SOFT/C_GRID/C_BOX`` (triple_plot, cred_intervals) and the
font sizes and figure sizes repeated as function defaults.
"""
