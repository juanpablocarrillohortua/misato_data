"""Lazy import of optional dependencies.

Layer: core. A function needing an extra calls :func:`require` when it runs,
so ``import misato`` works without the extra and a missing one fails with
the command that installs it.
"""

from __future__ import annotations

import importlib
from types import ModuleType

#: The extra that provides each optional top-level module.
EXTRAS: dict[str, str] = {
    "sklearn": "ml",
    "plotly": "interactive",
    "folium": "geo",
    "IPython": "geo",
}


def require(module: str) -> ModuleType:
    """Import ``module`` or raise ``ImportError`` naming the extra to install."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        extra = EXTRAS.get(module.split(".")[0], "all")
        raise ImportError(
            f"{module!r} is needed for this function; install it with "
            f'pip install "misato[{extra}]"'
        ) from exc
