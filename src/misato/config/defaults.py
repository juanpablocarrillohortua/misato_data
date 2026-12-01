"""Numeric thresholds, limits and sampling caps.

Layer: config. Each value is a decision made once here and read everywhere
else.
"""

from __future__ import annotations

from typing import Final

#: More small-multiple panels than this almost always means a continuous
#: variable was passed as the segment.
MAX_PANELS: Final = 20

#: Range the automatically computed number of histogram bins is clipped to.
MIN_BINS: Final = 5
MAX_BINS: Final = 60
