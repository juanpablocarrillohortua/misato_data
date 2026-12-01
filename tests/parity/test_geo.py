"""Parity: misato.geo against geo and map_graph."""

import pytest

from misato.geo import checks, distances, maps, regions
from tests.fixtures import datasets
from tests.parity.cases import df
from tests.parity.check import assert_parity, case_names

UNIT = "geo"


def lat() -> object:
    return df()["latitude"]


def lon() -> object:
    return df()["longitude"]


CALLS = {
    "inside_mask": lambda: checks.inside_bbox_mask(lat(), lon()),
    "outside_mask": lambda: checks.outside_bbox_mask(lat(), lon()),
    "count": lambda: checks.count_outside(lat(), lon()),
    "count_custom_box": lambda: checks.count_outside(
        lat(), lon(), regions.BBox(4.6, 4.7, -74.12, -74.04)
    ),
    "single_inside": lambda: [
        checks.point_inside(4.65, -74.08, regions.CUNDINAMARCA),
        checks.point_inside(30.0, -74.08, regions.CUNDINAMARCA),
    ],
    "landmark_distances": lambda: distances.landmark_distances(
        df().dropna(subset=["latitude", "longitude"]).head(40), datasets.landmarks()
    ),
    "map_default": lambda: maps.create_map(df().head(30)),
    "map_labels": lambda: maps.create_map(
        df().head(30), name="property_type", label="stratum", cluster=False
    ),
}


def test_every_case_is_covered() -> None:
    assert set(CALLS) == case_names(UNIT)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_parity(name: str) -> None:
    assert_parity(UNIT, name, CALLS[name])


def test_map_goldens_hold_markers() -> None:
    """Guard: the map comparison is meaningful only if markers were captured."""
    from tests.parity.check import golden

    assert len(golden(UNIT, "map_labels")["result"]["folium_markers"]) > 0
