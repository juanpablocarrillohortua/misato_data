"""Geographic helpers: coordinate checks, distances and maps.

``regions``, ``checks`` and ``distances`` need only the core dependencies;
``maps`` needs the ``geo`` extra (folium) when a map is drawn.
"""

from misato.geo import checks, distances, maps, regions
from misato.geo.checks import (
    count_outside,
    inside_bbox_mask,
    outside_bbox_mask,
    point_inside,
)
from misato.geo.distances import landmark_distances, nearest_km
from misato.geo.maps import create_map, show_map
from misato.geo.regions import CUNDINAMARCA, BBox

__all__ = [
    "CUNDINAMARCA",
    "BBox",
    "checks",
    "count_outside",
    "create_map",
    "distances",
    "inside_bbox_mask",
    "landmark_distances",
    "maps",
    "nearest_km",
    "outside_bbox_mask",
    "point_inside",
    "regions",
    "show_map",
]
