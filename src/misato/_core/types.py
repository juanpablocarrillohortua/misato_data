"""Shared type aliases.

Layer: core. Each ``Literal`` has a matching tuple of its values, so
validation and typing read the same decision.
"""

from __future__ import annotations

from typing import Literal, get_args

#: What to write on top of each bar.
Labels = Literal["none", "count", "pct", "both"]
LABELS: tuple[str, ...] = get_args(Labels)

#: Which total a percentage is taken over in a two-way table.
Along = Literal["rows", "columns", "all"]
