"""Behaviour of the coordinate checks, distances and maps."""

import numpy as np
import pandas as pd
import pytest

from misato.geo import checks, distances, maps
from misato.geo.regions import BBox

BOX = BBox(lat_min=0.0, lat_max=1.0, lon_min=0.0, lon_max=1.0)


@pytest.fixture
def points() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "lat": [0.5, 1.0, 2.0, np.nan, 0.2],
            "lon": [0.5, 0.0, 0.5, 0.5, np.nan],
            "kind": ["a", "b", None, "a", "b"],
        }
    )


def test_edges_count_as_inside_for_masks_and_single_points(
    points: pd.DataFrame,
) -> None:
    assert checks.inside_bbox_mask(points["lat"], points["lon"], BOX).tolist() == [
        True,
        True,
        False,
        False,
        False,
    ]
    assert checks.point_inside(1.0, 0.0, BOX)
    assert not checks.point_inside(2.0, 0.5, BOX)


def test_missing_coordinates_are_neither_inside_nor_outside(
    points: pd.DataFrame,
) -> None:
    outside = checks.outside_bbox_mask(points["lat"], points["lon"], BOX)
    assert outside.tolist() == [False, False, True, False, False]


def test_counts_always_add_up(points: pd.DataFrame) -> None:
    summary = checks.count_outside(points["lat"], points["lon"], BOX)
    assert (summary["inside"], summary["outside"], summary["missing"]) == (2, 1, 2)
    assert (
        summary["inside"] + summary["outside"] + summary["missing"] == summary["total"]
    )
    assert summary["pct_outside"] == 20.0


def test_landmark_distances_use_the_nearest_landmark_of_each_label() -> None:
    houses = pd.DataFrame({"latitude": [0.0], "longitude": [0.0]})
    landmarks = pd.DataFrame(
        {
            "label": ["positive", "positive", "negative"],
            "latitude": [0.0, 1.0, 0.0],
            "longitude": [1.0, 0.0, 2.0],
        }
    )
    result = distances.landmark_distances(houses, landmarks)
    one_degree_km = 2 * np.pi * distances.EARTH_RADIUS_KM / 360
    assert np.isclose(result.loc[0, "dist_nearest_positive_km"], one_degree_km)
    assert np.isclose(result.loc[0, "dist_nearest_negative_km"], 2 * one_degree_km)


def test_create_map_draws_one_marker_per_located_row(points: pd.DataFrame) -> None:
    m = maps.create_map(points, "lat", "lon", label="kind", cluster=False)
    rendered = m.get_root().render()
    assert rendered.count("L.marker(") == 3


def test_create_map_refuses_when_no_row_has_coordinates() -> None:
    empty = pd.DataFrame({"latitude": [np.nan], "longitude": [1.0]})
    with pytest.raises(ValueError, match="latitude and longitude"):
        maps.create_map(empty)


def test_create_map_rejects_unknown_marker_colours(points: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="folium"):
        maps.create_map(points, "lat", "lon", label="kind", colors={"a": "#123456"})


@pytest.mark.parametrize(
    ("lat", "lon"),
    [(0.0, 0.5), (1.0, 0.5), (0.5, 0.0), (0.5, 1.0), (0.0, 0.0), (1.0, 1.0)],
)
def test_every_edge_and_corner_of_the_box_is_inside(lat: float, lon: float) -> None:
    assert checks.point_inside(lat, lon, BOX)
    mask = checks.inside_bbox_mask(pd.Series([lat]), pd.Series([lon]), BOX)
    assert mask.tolist() == [True]


@pytest.mark.parametrize(
    ("lat", "lon"), [(-0.01, 0.5), (1.01, 0.5), (0.5, -0.01), (0.5, 1.01)]
)
def test_just_past_each_edge_is_outside(lat: float, lon: float) -> None:
    assert not checks.point_inside(lat, lon, BOX)


def test_counting_no_points_reports_zero_percent_outside() -> None:
    empty = pd.Series([], dtype=float)
    summary = checks.count_outside(empty, empty, BOX)
    assert summary["total"] == 0 and summary["pct_outside"] == 0.0


def test_show_map_embeds_the_page_as_a_data_uri(points: pd.DataFrame) -> None:
    import base64

    display = pytest.importorskip("IPython.display")  # a notebook's own IPython

    m = maps.create_map(points, "lat", "lon")
    frame = maps.show_map(m, height=300)
    assert isinstance(frame, display.IFrame) and frame.height == 300
    prefix = "data:text/html;charset=utf-8;base64,"
    assert frame.src.startswith(prefix)
    page = base64.b64decode(frame.src[len(prefix) :]).decode("utf-8")
    assert "leaflet" in page.lower()
    assert isinstance(maps.show_map(m, inline=True), display.HTML)
