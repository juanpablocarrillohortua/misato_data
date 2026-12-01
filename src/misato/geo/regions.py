"""Bounding boxes and region presets.

Layer: computation (data only).
"""

from __future__ import annotations

from typing import NamedTuple


class BBox(NamedTuple):
    """Axis-aligned latitude/longitude box, decimal degrees (WGS84)."""

    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float


#: The whole Cundinamarca department, rounded outward. Deliberately generous:
#: it catches impossible coordinates, it does not decide which municipality a
#: point belongs to (Soacha, Chía and Zipaquirá are inside, and so are slices
#: of neighbouring departments).
CUNDINAMARCA = BBox(
    lat_min=3.65,  # Cabrera, southern tip
    lat_max=5.85,  # northern border with Boyacá
    lon_min=-75.00,  # Magdalena river, western border
    lon_max=-73.00,  # Medina, eastern border with Meta / Casanare
)
