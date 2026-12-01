"""Coordinate sanity checks against a bounding box.

Layer: computation. A missing coordinate is evidence of nothing: it is
neither inside nor outside, and is counted on its own.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from misato.geo.regions import CUNDINAMARCA, BBox


def inside_bbox_mask(
    lat: pd.Series, lon: pd.Series, bbox: BBox = CUNDINAMARCA
) -> pd.Series:
    """``True`` where the point lies inside ``bbox``, edges included.

    A missing coordinate gives ``False``.
    """
    return lat.between(bbox.lat_min, bbox.lat_max) & lon.between(
        bbox.lon_min, bbox.lon_max
    )


def point_inside(lat: float, lon: float, bbox: BBox) -> bool:
    """Whether one point lies inside ``bbox``, edges included."""
    return bbox.lat_min <= lat <= bbox.lat_max and bbox.lon_min <= lon <= bbox.lon_max


def outside_bbox_mask(
    lat: pd.Series, lon: pd.Series, bbox: BBox = CUNDINAMARCA
) -> pd.Series:
    """``True`` where a known point lies outside ``bbox``.

    Not ``~inside_bbox_mask(...)``: that would report every missing
    coordinate as outside.
    """
    known = lat.notna() & lon.notna()
    return ~inside_bbox_mask(lat, lon, bbox) & known


def count_outside(
    lat: pd.Series, lon: pd.Series, bbox: BBox = CUNDINAMARCA
) -> dict[str, Any]:
    """How many points are inside, outside and missing.

    Returns ``total``, ``inside``, ``outside``, ``missing``, ``pct_outside``
    (share of ``total``, 2 dp) and the ``bbox`` used;
    ``inside + outside + missing == total`` always.
    """
    total = len(lat)
    missing = int((lat.isna() | lon.isna()).sum())
    outside = int(outside_bbox_mask(lat, lon, bbox).sum())
    return {
        "total": total,
        "inside": total - outside - missing,
        "outside": outside,
        "missing": missing,
        "pct_outside": round(100 * outside / total, 2) if total else 0.0,
        "bbox": bbox,
    }
