"""Settings: the only place configurable values live.

Layer: config (bottom layer, imports nothing from the rest of misato).

No other module defines a colour, size, threshold or user-facing sentence;
they read it from here.
"""

from misato.config.options import get_option, option_context, reset_option, set_option

__all__ = ["get_option", "option_context", "reset_option", "set_option"]
