"""Variable-kind resolution: numeric, discrete, categorical, binary, datetime.

Layer: core.

Will decide how a column should be treated, with an explicit override
(``treat_as``), so every plot and test agrees on it.

Absorbs: ``TIPOS`` and the type inference of target_against_features, and
the ad-hoc dtype checks spread across the plotting modules.
"""
