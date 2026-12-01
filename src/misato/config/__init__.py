"""Settings: the only place configurable values live.

Layer: config (bottom layer, imports nothing from misato).

Will expose ``get_option``, ``set_option``, ``reset_option`` and the
``option_context`` context manager.

Rule: no other module defines a colour, size, font, threshold or
user-facing sentence. They read it from here.
"""
