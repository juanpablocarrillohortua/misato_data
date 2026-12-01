"""Static charts built on matplotlib and seaborn.

Layer: rendering.

Calling contract for every public function::

    func(df, x, hue=None, *, title=None, palette=None, ax=None, figsize=None) -> Axes

``None`` means "read it from config". Every function draws inside the
active theme's ``rc_context`` and returns the Axes (or an array of Axes /
a Figure for multi-panel charts).
"""
