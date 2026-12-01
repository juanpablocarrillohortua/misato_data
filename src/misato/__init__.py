"""misato: exploratory data analysis, statistical tests and model diagnostics.

Public entry points are the subpackages:

- :mod:`misato.config`      settings: options, theme, palettes, thresholds, locales
- :mod:`misato.stats`       statistical tests and association measures
- :mod:`misato.diagnostics` data and model assumption checks
- :mod:`misato.evaluation`  model performance (extra: ``ml``)
- :mod:`misato.plots`       static charts (matplotlib / seaborn)
- :mod:`misato.interactive` interactive charts (extra: ``interactive``)
- :mod:`misato.geo`         coordinate checks and maps (extra: ``geo``)
- :mod:`misato.cache`       disk cache for slow computations

Planned: subpackages exposed lazily through a module-level ``__getattr__``
(PEP 562) so ``import misato`` stays light, and ``get_option`` /
``set_option`` / ``option_context`` re-exported from :mod:`misato.config`.
Importing misato must never change global matplotlib state.
"""

__version__ = "0.0.1"
