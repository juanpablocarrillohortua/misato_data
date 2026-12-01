"""Distances from points to landmarks.

Layer: computation.
"""

from __future__ import annotations

from collections.abc import Hashable

import numpy as np
import pandas as pd

from misato._core.validation import require_columns
from misato.config.defaults import EARTH_RADIUS_KM


def nearest_km(points: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Haversine km from each ``(lat, lon)`` point to its nearest landmark."""
    lat1, lon1 = np.radians(points[:, 0]), np.radians(points[:, 1])
    lat2, lon2 = np.radians(landmarks[:, 0]), np.radians(landmarks[:, 1])
    dlat = lat1[:, np.newaxis] - lat2
    dlon = lon1[:, np.newaxis] - lon2
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1)[:, np.newaxis] * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    )
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    result: np.ndarray = np.min(EARTH_RADIUS_KM * c, axis=1)
    return result


def landmark_distances(
    df: pd.DataFrame,
    landmarks: pd.DataFrame,
    lat_col: Hashable = "latitude",
    lon_col: Hashable = "longitude",
) -> pd.DataFrame:
    """A copy of ``df`` with the distance (km) to the nearest landmark of each label.

    ``landmarks`` has the same coordinate columns and a ``label`` column with
    ``"positive"`` or ``"negative"``; adds ``dist_nearest_positive_km`` and
    ``dist_nearest_negative_km``.
    """
    require_columns(df, lat_col, lon_col)
    require_columns(landmarks, lat_col, lon_col, "label")
    houses = df[[lat_col, lon_col]].to_numpy()
    result = df.copy()
    for label in ("positive", "negative"):
        points = landmarks.loc[
            landmarks["label"] == label, [lat_col, lon_col]
        ].to_numpy()
        result[f"dist_nearest_{label}_km"] = nearest_km(houses, points)
    return result


__all__ = ["EARTH_RADIUS_KM", "landmark_distances", "nearest_km"]
