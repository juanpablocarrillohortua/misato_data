"""Text formatting for labels, ticks and annotations.

Layer: core.
"""

from __future__ import annotations

from collections.abc import Hashable


def pretty(name: Hashable) -> str:
    """A column name as a readable label: ``"property_type"`` -> ``"Property Type"``."""
    return str(name).replace("_", " ").title()
