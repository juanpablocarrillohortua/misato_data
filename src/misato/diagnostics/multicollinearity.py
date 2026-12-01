"""Multicollinearity: variance inflation factors and condition index.

Layer: computation.

Will return a VIF table with flags against ``VIF_HIGH`` and the condition
index against ``CONDITION_HIGH``, cached through :mod:`misato.cache`.

Absorbs: ``vif_table`` (vif_resume).
"""
