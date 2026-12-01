"""Text formatting for labels, ticks and annotations.

Layer: core.
"""

from __future__ import annotations

from collections.abc import Hashable


def pretty(name: Hashable) -> str:
    """A column name as a readable label: ``"property_type"`` -> ``"Property Type"``."""
    return str(name).replace("_", " ").title()


#: Unit suffixes written on their own line in axis labels:
#: ``"bill_mm"`` -> ``"bill"`` and ``"(mm)"`` on the next line.
UNIT_SUFFIXES = {"_mm": "\n(mm)", "_g": "\n(g)"}


def unit_label(name: Hashable) -> str:
    """A column name with a known unit suffix moved to its own line."""
    text = str(name)
    for suffix, label in UNIT_SUFFIXES.items():
        text = text.replace(suffix, label)
    return text
