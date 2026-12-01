"""Runtime options registry, in the style of pandas options.

Layer: config.

Will hold the registered options (``locale``, ``theme``, ``palette``,
``cache_dir``, ``random_state``, ...), their defaults and validators, and the
scoped ``option_context`` used to change them temporarily.
"""
