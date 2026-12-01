"""Lazy import of optional dependencies.

Layer: core. A function needing an extra calls :func:`require` when it runs,
so ``import misato`` works without the extra and a missing one fails with
the command that installs it. IPython is never a misato dependency: it is
present in every notebook, and pinning it breaks hosted runtimes (Colab).
"""

from __future__ import annotations

import importlib
from types import ModuleType

#: What to ``pip install`` for each optional top-level module.
INSTALL: dict[str, str] = {
    "sklearn": "misato[ml]",
    "plotly": "misato[interactive]",
    "folium": "misato[geo]",
    "IPython": "ipython",
}


def require(module: str) -> ModuleType:
    """Import ``module`` or raise ``ImportError`` naming the extra to install."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        target = INSTALL.get(module.split(".")[0], "misato[all]")
        raise ImportError(
            f"{module!r} is needed for this function; install it with "
            f'pip install "{target}"'
        ) from exc
