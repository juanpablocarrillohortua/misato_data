"""Interactive maps of point data.

Layer: rendering. Requires the ``geo`` extra (folium); :func:`show_map`
also needs IPython, which every notebook already has.
"""

from __future__ import annotations

import base64
import html
from collections.abc import Hashable, Mapping
from typing import Any

import pandas as pd

from misato._core.i18n import t
from misato._core.optional import require
from misato._core.validation import require_columns
from misato.config import palettes
from misato.config.defaults import MAP_ZOOM


def _palette(
    groups: Mapping[Any, pd.DataFrame], no_label: str, colors: Mapping[Any, str] | None
) -> dict[Any, str]:
    """A folium colour per label, in sorted label order; rows without a label grey."""
    folium = require("folium")
    labelled = (k for k in groups if k != no_label)
    palette = {
        label: palettes.MARKERS[i % len(palettes.MARKERS)]
        for i, label in enumerate(labelled)
    }
    palette[no_label] = palettes.MARKER_MISSING
    palette.update(colors or {})
    unknown = {
        label: color
        for label, color in palette.items()
        if label in groups and color not in folium.Icon.color_options
    }
    if unknown:
        raise ValueError(
            f"not folium.Icon colours: {unknown}; "
            f"use one of {sorted(folium.Icon.color_options)}"
        )
    return palette


def create_map(
    df: pd.DataFrame,
    lat: Hashable = "latitude",
    lon: Hashable = "longitude",
    *,
    name: Hashable | None = None,
    label: Hashable | None = None,
    colors: Mapping[Any, str] | None = None,
    cluster: bool = True,
) -> Any:
    """A folium map with one marker per row that has both coordinates.

    ``name`` labels each marker on hover and in its popup. ``label`` colours
    the markers and makes each label a layer the legend can toggle (missing
    labels are grouped). ``colors`` overrides the palette with
    ``folium.Icon`` colour names. ``cluster`` groups nearby markers, which
    hides label colours: turn it off for a few hundred points. The map
    centres on the mean coordinate, so remove impossible coordinates first
    (:func:`misato.geo.checks.outside_bbox_mask`).

    Returns
    -------
    folium.Map
    """
    folium = require("folium")
    cluster_class = require("folium.plugins").MarkerCluster
    require_columns(df, lat, lon, *[c for c in (name, label) if c is not None])
    clean = df.dropna(subset=[lat, lon])
    if clean.empty:
        raise ValueError("no rows left after dropping missing latitude and longitude")
    m = folium.Map(
        location=[clean[lat].mean(), clean[lon].mean()],
        zoom_start=MAP_ZOOM,
        tiles="OpenStreetMap",
    )
    groups, palette = _groups(clean, label, colors)
    for key, rows in groups.items():
        layer = _layer(m, key, palette[key])
        target = cluster_class().add_to(layer) if cluster else layer
        _add_markers(target, rows, lat, lon, name, palette[key])
    if label is not None:
        folium.LayerControl(collapsed=False).add_to(m)
    return m


def _groups(
    clean: pd.DataFrame, label: Hashable | None, colors: Mapping[Any, str] | None
) -> tuple[dict[Any, pd.DataFrame], dict[Any, Any]]:
    """Rows per label (one group keyed ``None`` without a label) and their colour."""
    if label is None:
        return {None: clean}, {None: None}
    no_label = t("geo.no_label")
    labels = clean[label].astype(object).fillna(no_label)
    groups = dict(tuple(clean.groupby(labels, sort=True)))
    return groups, _palette(groups, no_label, colors)


def _layer(m: Any, key: Any, color: str | None) -> Any:
    """The map itself, or a toggleable layer named with its colour dot and label."""
    if key is None:
        return m
    folium = require("folium")
    dot = palettes.MARKER_HEX[str(color)]
    return folium.FeatureGroup(
        name=f'<span style="color:{dot}">&#9679;</span> {html.escape(str(key))}'
    ).add_to(m)


def _add_markers(
    target: Any,
    rows: pd.DataFrame,
    lat: Hashable,
    lon: Hashable,
    name: Hashable | None,
    color: str | None,
) -> None:
    """One marker per row; ``name`` becomes the tooltip and the popup heading."""
    folium = require("folium")
    names = rows[name].tolist() if name is not None else [None] * len(rows)
    for point_lat, point_lon, point_name in zip(
        rows[lat].tolist(), rows[lon].tolist(), names, strict=True
    ):
        popup = f"Lat: {point_lat}, Lon: {point_lon}"
        tooltip = None
        if name is not None:
            tooltip = html.escape(str(point_name))
            popup = f"<b>{tooltip}</b><br>{popup}"
        folium.Marker(
            location=[point_lat, point_lon],
            popup=popup,
            tooltip=tooltip,
            icon=None if color is None else folium.Icon(color=color),
        ).add_to(target)


def show_map(m: Any, height: int = 500, inline: bool = False) -> Any:
    """Display a folium map in a notebook cell, VS Code included.

    folium's own display uses an ``<iframe srcdoc=...>`` that VS Code leaves
    blank; this passes the page as a base64 ``data:`` URI. ``inline=True``
    embeds the page without an iframe, for viewers that block ``data:``.
    Uses the notebook's own IPython (any version); misato never installs it.

    Returns
    -------
    IPython.display.IFrame or IPython.display.HTML
    """
    display = require("IPython.display")
    page = m.get_root().render()
    if inline:
        return display.HTML(f'<div style="height:{height}px;">{page}</div>')
    encoded = base64.b64encode(page.encode("utf-8")).decode("ascii")
    return display.IFrame(
        src=f"data:text/html;charset=utf-8;base64,{encoded}",
        width="100%",
        height=height,
    )
