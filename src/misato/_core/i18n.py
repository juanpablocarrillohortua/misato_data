"""Translation of user-facing text.

Layer: core.

Will load ``config/locales/<locale>.toml`` (via ``tomllib``) for the active
``locale`` option and expose ``t(key, **kwargs)``, falling back to English
when a key is missing. Spanish is the default locale.

Absorbs: hard-coded Spanish strings such as ``"Conteo"``, ``"Porcentaje"``,
``SUBTITULO`` (mutual_inf_plot) and ``NO_LABEL`` (map_graph).
"""
