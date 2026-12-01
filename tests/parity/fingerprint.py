"""Turn any output into a colour-free structure that can be compared exactly.

A *run* of a function is captured as ``{"result": ..., "figures": [...]}``:

- ``result`` is the returned value with every matplotlib object replaced by a
  placeholder, so tables, dicts and numbers stay comparable.
- ``figures`` fingerprints every matplotlib figure left open by the call, in
  creation order: the data drawn and the text shown, never colours or fonts.

Plotly and folium objects inside ``result`` are fingerprinted the same way.
"""

from __future__ import annotations

import base64
import contextlib
import io
import math
import re
from collections.abc import Callable
from typing import Any
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import Collection
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.patches import Patch, Rectangle

RTOL = 1e-9
ATOL = 1e-12


# ---------------------------------------------------------------- matplotlib
def _texts(texts: Any) -> list[str]:
    return [t.get_text() for t in texts if t.get_visible() and t.get_text()]


def _array(values: Any) -> list[Any]:
    arr = np.ma.filled(np.asarray(values, dtype=object), np.nan)
    return np.asarray(arr).tolist()


def _draws(values: Any) -> bool:
    """False for all-NaN data (e.g. seaborn's empty error bars): nothing is drawn."""
    arr = np.asarray(values, dtype=float) if len(values) else np.zeros(0)
    return bool(arr.size) and not np.isnan(arr).all()


def _visible_patch(p: Patch) -> bool:
    """False for hidden or zero-size rectangles (seaborn's legend handles)."""
    if not p.get_visible():
        return False
    if isinstance(p, Rectangle):
        return bool(p.get_width() or p.get_height())
    return True


def _patch(p: Patch) -> dict[str, Any]:
    if isinstance(p, Rectangle):
        return {
            "rect": [p.get_x(), p.get_y(), p.get_width(), p.get_height()],
        }
    path = p.get_path().transformed(p.get_patch_transform())
    return {"path": _array(path.vertices)}


def _collection(c: Collection) -> dict[str, Any]:
    out: dict[str, Any] = {"type": type(c).__name__}
    offsets = c.get_offsets()
    if len(offsets):
        out["offsets"] = _array(offsets)
    array = c.get_array()
    if array is not None:
        out["array"] = _array(array)
    if not len(offsets):
        out["paths"] = [_array(p.vertices) for p in c.get_paths()]
    return out


def _axes(ax: Axes) -> dict[str, Any]:
    legend = ax.get_legend()
    return {
        "title": [ax.get_title(loc) for loc in ("left", "center", "right")],
        "xlabel": ax.get_xlabel(),
        "ylabel": ax.get_ylabel(),
        "xticklabels": _texts(ax.get_xticklabels()),
        "yticklabels": _texts(ax.get_yticklabels()),
        "texts": _texts(ax.texts),
        "lines": [
            [_array(line.get_xdata()), _array(line.get_ydata())]
            for line in ax.get_lines()
            if line.get_visible() and _draws(line.get_ydata())
        ],
        "patches": [_patch(p) for p in ax.patches if _visible_patch(p)],
        "collections": [_collection(c) for c in ax.collections if c.get_visible()],
        "images": [_array(im.get_array()) for im in ax.get_images()]
        if any(isinstance(im, AxesImage) for im in ax.get_images())
        else [],
        "legend": (
            [legend.get_title().get_text(), *_texts(legend.get_texts())]
            if legend is not None and legend.get_visible()
            else None
        ),
    }


def figure_fingerprint(fig: Figure) -> dict[str, Any]:
    """Data and text drawn on a figure, after layout so tick labels exist."""
    fig.canvas.draw()
    suptitle = fig._suptitle.get_text() if fig._suptitle is not None else ""
    return {
        "suptitle": suptitle,
        "texts": _texts(fig.texts),
        "axes": [_axes(ax) for ax in fig.axes if ax.get_visible()],
    }


# ------------------------------------------------------------ other renderers
_COLOUR_KEYS = {"color", "colors", "colorscale", "colorbar", "fillcolor", "line"}


def _plotly(fig: Any) -> dict[str, Any]:
    def strip(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: strip(v) for k, v in obj.items() if k not in _COLOUR_KEYS}
        if isinstance(obj, list | tuple):
            return [strip(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return _array(obj)
        return obj

    data = fig.to_dict()
    layout = data.get("layout", {})
    return {
        "plotly": strip(data["data"]),
        "title": (layout.get("title") or {}).get("text"),
    }


def _folium(m: Any) -> dict[str, Any]:
    markers: list[Any] = []

    def walk(node: Any) -> None:
        for child in node._children.values():
            if type(child).__name__ in {"Marker", "CircleMarker"}:
                tip = getattr(child, "tooltip", None) or next(
                    (
                        c
                        for c in child._children.values()
                        if type(c).__name__ == "Tooltip"
                    ),
                    None,
                )
                popup = next(
                    (
                        c
                        for c in child._children.values()
                        if type(c).__name__ == "Popup"
                    ),
                    None,
                )
                markers.append(
                    {
                        "location": list(child.location),
                        "tooltip": getattr(tip, "text", None),
                        "popup": _popup_text(popup),
                    }
                )
            walk(child)

    walk(m)
    return {"folium_markers": markers, "location": list(m.location)}


def _popup_text(popup: Any) -> str | None:
    if popup is None:
        return None
    html = next(iter(popup.html._children.values()), None)
    return getattr(html, "data", None)


# -------------------------------------------------------------------- results
def _is_mpl(obj: Any) -> bool:
    return isinstance(obj, Figure | Axes)


def _estimator(obj: Any) -> Any:
    """A fitted scikit-learn estimator as class, params and learned attributes."""
    if hasattr(obj, "steps"):
        return [(name, _estimator(step)) for name, step in obj.steps]
    fitted = {
        k: result_fingerprint(v)
        for k, v in sorted(vars(obj).items())
        if k.endswith("_") and not k.startswith("_")
    }
    return {"class": type(obj).__name__, "params": repr(obj), "fitted": fitted}


def result_fingerprint(obj: Any) -> Any:
    """Returned value with renderer objects replaced by comparable structures."""
    module = type(obj).__module__
    if module.startswith("sklearn") and hasattr(obj, "get_params"):
        return _estimator(obj)
    if isinstance(obj, pd.DataFrame) and obj.attrs:
        # assert_frame_equal ignores attrs; a figure stored there must compare.
        frame = obj.copy()
        frame.attrs = {}
        return {"frame": frame, "attrs": result_fingerprint(dict(obj.attrs))}
    if isinstance(obj, Figure):
        # A returned figure may already be closed (and so missing from the
        # open-figure list): fingerprint it in place.
        return {"figure": figure_fingerprint(obj)}
    if _is_mpl(obj):
        return "<matplotlib>"
    if (
        isinstance(obj, np.ndarray)
        and obj.dtype == object
        and all(_is_mpl(o) for o in obj.ravel())
    ):
        return "<matplotlib>"
    if module.startswith("plotly"):
        return _plotly(obj)
    if module.startswith("folium"):
        return _folium(obj)
    if isinstance(obj, dict):
        return {k: result_fingerprint(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [result_fingerprint(v) for v in obj]
    if isinstance(obj, tuple):  # namedtuples compare as plain tuples
        return tuple(result_fingerprint(v) for v in obj)
    return obj


def run(call: Callable[[], Any]) -> dict[str, Any]:
    """Call once and capture everything a user would see.

    ``result`` the returned value, ``figures`` every matplotlib figure left
    open, ``shown`` every plotly figure passed to ``show()`` (recorded, not
    opened), ``stdout`` printed text and ``error`` the exception, if any.
    """
    shown: list[Any] = []
    stdout = io.StringIO()
    plt.close("all")
    with contextlib.ExitStack() as stack:
        stack.enter_context(contextlib.redirect_stdout(stdout))
        try:
            from plotly.basedatatypes import BaseFigure
        except ImportError:  # pragma: no cover - plotly is a dev dependency
            pass
        else:
            stack.enter_context(
                mock.patch.object(
                    BaseFigure, "show", lambda self, *a, **k: shown.append(self)
                )
            )
        try:
            result, error = call(), None
        except Exception as exc:  # noqa: BLE001 - errors are part of the output
            result, error = None, f"{type(exc).__name__}: {exc}"
    figures = [figure_fingerprint(plt.figure(n)) for n in plt.get_fignums()]
    plt.close("all")
    return {
        "result": result_fingerprint(result),
        "figures": figures,
        "shown": [_plotly(f) for f in shown],
        "stdout": stdout.getvalue(),
        "error": error,
    }


# ----------------------------------------------------------------- comparison
def _close(a: float, b: float, rtol: float = RTOL) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    return math.isclose(a, b, rel_tol=rtol, abs_tol=ATOL)


#: A rounded value printed as negative zero ("-0.00") is float noise around 0.
_NEGATIVE_ZERO = re.compile(r"(?<![\d.])-(?=0(?:\.0+)?(?![\d.]))")


def _text(value: str) -> str:
    return _NEGATIVE_ZERO.sub("", value)


def _typed_array(obj: Any) -> np.ndarray | None:
    """Plotly's binary array (``{"dtype", "bdata"[, "shape"]}``) as numbers.

    Compared by value, not by its base64 bytes: the last bit of a float may
    differ between platforms, and plotly < 6 writes the same data as a list.
    """
    if not (isinstance(obj, dict) and {"dtype", "bdata"} <= set(obj)):
        return None
    values = np.frombuffer(base64.b64decode(obj["bdata"]), dtype=obj["dtype"])
    shape = obj.get("shape")
    if shape:
        values = values.reshape([int(n) for n in str(shape).split(",")])
    return values.astype(float)


def assert_same(
    actual: Any, expected: Any, path: str = "$", *, rtol: float = RTOL
) -> None:
    """Recursive equality with float tolerance; the message names the path.

    Floats compare within ``rtol`` (relative) and ``ATOL`` (absolute), plotly
    binary arrays by value, and text with ``-0.00`` read as ``0.00``.
    """
    if isinstance(expected, pd.DataFrame | pd.Series):
        assert isinstance(actual, type(expected)), f"{path}: type {type(actual)}"
        if isinstance(expected, pd.DataFrame):
            pd.testing.assert_frame_equal(
                actual, expected, rtol=rtol, atol=ATOL, check_dtype=False
            )
        else:
            pd.testing.assert_series_equal(
                actual, expected, rtol=rtol, atol=ATOL, check_dtype=False
            )
        return
    expected_array = _typed_array(expected)
    if expected_array is not None:
        actual_array = _typed_array(actual)
        if actual_array is None:  # plotly < 6 writes a plain list
            actual_array = np.asarray(actual, dtype=float)
        assert actual_array.shape == expected_array.shape, (
            f"{path}: shape {actual_array.shape} != {expected_array.shape}"
        )
        assert np.allclose(
            actual_array, expected_array, rtol=rtol, atol=ATOL, equal_nan=True
        ), f"{path}: binary array values differ"
        return
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected dict, got {type(actual)}"
        assert list(actual) == list(expected), (
            f"{path}: keys {list(actual)} != {list(expected)}"
        )
        for k in expected:
            assert_same(actual[k], expected[k], f"{path}.{k}", rtol=rtol)
        return
    if isinstance(expected, list | tuple | np.ndarray):
        actual_seq = (
            list(np.asarray(actual, dtype=object).tolist())
            if isinstance(actual, np.ndarray)
            else list(actual)
        )
        expected_seq = (
            list(np.asarray(expected, dtype=object).tolist())
            if isinstance(expected, np.ndarray)
            else list(expected)
        )
        assert len(actual_seq) == len(expected_seq), (
            f"{path}: length {len(actual_seq)} != {len(expected_seq)}"
        )
        for i, (a, e) in enumerate(zip(actual_seq, expected_seq, strict=True)):
            assert_same(a, e, f"{path}[{i}]", rtol=rtol)
        return
    if isinstance(expected, float | np.floating) and isinstance(
        actual, int | float | np.integer | np.floating
    ):
        assert _close(float(actual), float(expected), rtol), (
            f"{path}: {actual} != {expected}"
        )
        return
    if isinstance(expected, str) and isinstance(actual, str):
        assert _text(actual) == _text(expected), f"{path}: {actual!r} != {expected!r}"
        return
    assert actual == expected, f"{path}: {actual!r} != {expected!r}"
