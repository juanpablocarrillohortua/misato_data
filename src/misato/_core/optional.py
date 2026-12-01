"""Lazy import of optional dependencies.

Layer: core.

Will import an extra (plotly, folium, scikit-learn, IPython) only when a
function that needs it is called, and raise an ``ImportError`` naming the
extra to install, for example ``pip install "misato[geo]"``.
"""
