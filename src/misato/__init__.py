"""misato: exploratory data analysis, statistical tests and model diagnostics.

Subpackages load on first use, so ``import misato`` stays light:

- :mod:`misato.plots`        static charts (matplotlib / seaborn)
- :mod:`misato.stats`        statistical tests and association measures
- :mod:`misato.diagnostics`  multicollinearity, OLS diagnostics, PCA
- :mod:`misato.evaluation`   cross-validated classifier evaluation (extra ``ml``)
- :mod:`misato.interactive`  interactive charts (extra ``interactive``)
- :mod:`misato.geo`          coordinate checks, distances and maps (extra ``geo``)
- :mod:`misato.cache`        disk cache for slow computations
- :mod:`misato.config`       options, theme, palettes, thresholds, locales

Examples
--------
>>> import misato as ms
>>> ms.set_option("locale", "en")  # figure text in English (default "es")
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from misato.config import get_option, option_context, reset_option, set_option

__version__ = "0.2.0"

_SUBPACKAGES = frozenset(
    {
        "cache",
        "config",
        "diagnostics",
        "evaluation",
        "geo",
        "interactive",
        "plots",
        "stats",
    }
)

__all__ = [
    "__version__",
    "cache",
    "config",
    "diagnostics",
    "evaluation",
    "geo",
    "get_option",
    "interactive",
    "option_context",
    "plots",
    "reset_option",
    "set_option",
    "stats",
]


def __getattr__(name: str) -> Any:
    if name in _SUBPACKAGES:
        return importlib.import_module(f"misato.{name}")
    raise AttributeError(f"module 'misato' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


if TYPE_CHECKING:
    from misato import (
        cache,
        config,
        diagnostics,
        evaluation,
        geo,
        interactive,
        plots,
        stats,
    )
