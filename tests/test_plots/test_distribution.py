"""Behaviour of the histograms, as a user would call them."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from misato import config
from misato.config import palettes
from misato.config.theme import THEME
from misato.plots import distribution as dist


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "value": np.r_[rng.normal(10, 2, 200), [np.nan, np.inf]],
            "group": ["a"] * 150 + ["b"] * 52,
            "label": ["x"] * 202,
        }
    )


def heights(ax: plt.Axes) -> np.ndarray:
    return np.array([p.get_height() for p in ax.patches])


def test_hist_counts_every_finite_value_once(frame: pd.DataFrame) -> None:
    ax = dist.hist(frame, "value")
    assert heights(ax).sum() == 200


def test_hist_uses_the_requested_number_of_bins(frame: pd.DataFrame) -> None:
    assert len(dist.hist(frame, "value", n_bins=7).patches) == 7


def test_hist_pct_sums_to_100(frame: pd.DataFrame) -> None:
    assert np.isclose(heights(dist.hist(frame, "value", pct=True)).sum(), 100)


def test_hist_by_hue_shares_bins_and_normalises_each_level(frame: pd.DataFrame) -> None:
    ax = dist.hist(frame, "value", "group", pct=True, norm="hue", n_bins=5)
    h = heights(ax)
    assert len(h) == 10
    assert np.isclose(h[:5].sum(), 100) and np.isclose(h[5:].sum(), 100)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["a", "b"]


def curve_area(line: object) -> float:
    xs, ys = line.get_data()  # type: ignore[attr-defined]
    return float(np.trapezoid(ys, xs))


def bar_area(ax: plt.Axes, bars: slice = slice(None)) -> float:
    patches = ax.patches[bars]
    step = patches[1].get_x() - patches[0].get_x()  # the bin width
    return float(sum(p.get_height() for p in patches) * step)


def test_hist_draws_no_curve_by_default(frame: pd.DataFrame) -> None:
    assert not dist.hist(frame, "value").lines


@pytest.mark.parametrize(
    ("pct", "near_zero"), [(False, False), (True, False), (False, True)]
)
def test_hist_kde_curve_has_the_area_of_the_bars(
    frame: pd.DataFrame, pct: bool, near_zero: bool
) -> None:
    # Starting just above zero, the first edges are no longer of one magnitude.
    lowest = frame["value"].min() - 0.25
    shifted = frame.assign(value=frame["value"] - lowest) if near_zero else frame
    ax = dist.hist(shifted, "value", kde=True, pct=pct, n_bins=12)
    (line,) = ax.lines
    assert np.isclose(curve_area(line), bar_area(ax), rtol=0.05)


def test_hist_kde_by_hue_draws_one_curve_per_level_in_its_colour(
    frame: pd.DataFrame,
) -> None:
    ax = dist.hist(
        frame,
        "value",
        "group",
        kde=True,
        pct=True,
        norm="hue",
        n_bins=8,
        palette=["#112233", "#445566"],
    )
    first, second = ax.lines
    assert np.isclose(curve_area(first), bar_area(ax, slice(0, 8)), rtol=0.05)
    assert np.isclose(curve_area(second), bar_area(ax, slice(8, 16)), rtol=0.1)
    assert [line.get_color() for line in ax.lines] == ["#112233", "#445566"]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["a", "b"]


def test_hist_kde_skips_a_level_with_a_single_value(frame: pd.DataFrame) -> None:
    flat = frame.assign(value=np.where(frame["group"] == "b", 5.0, frame["value"]))
    ax = dist.hist(flat.dropna(), "value", "group", kde=True)
    assert len(ax.lines) == 1


def test_hist_rejects_a_categorical_column(frame: pd.DataFrame) -> None:
    with pytest.raises(TypeError, match="label"):
        dist.hist(frame, "label")


def test_hist_rejects_a_column_with_no_finite_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        dist.hist(pd.DataFrame({"v": [np.nan, np.inf]}), "v")


@pytest.mark.parametrize("bad", [0, -3, 2.5])
def test_hist_rejects_a_bad_bin_count(frame: pd.DataFrame, bad: object) -> None:
    with pytest.raises(ValueError, match="n_bins"):
        dist.hist(frame, "value", n_bins=bad)  # type: ignore[arg-type]


def test_hist_title_follows_the_locale(frame: pd.DataFrame) -> None:
    with config.option_context(locale="en"):
        ax = dist.hist(frame, "value", "group")
    assert ax.get_title(loc="left") == "Distribution of Value by Group"


def test_faceted_hist_gives_one_panel_per_level(frame: pd.DataFrame) -> None:
    axes = dist.faceted_hist(frame, "value", "group", kde=False)
    assert [ax.get_title() for ax in axes] == ["a", "b"]
    assert sum(heights(ax).sum() for ax in axes) == 200


def test_hist_kde_by_hue_curves_peak_at_their_own_level() -> None:
    rng = np.random.default_rng(2)
    data = pd.DataFrame(
        {
            "value": np.r_[rng.normal(0, 1, 150), rng.normal(10, 1, 50)],
            "group": ["low"] * 150 + ["high"] * 50,
        }
    )
    ax = dist.hist(data, "value", "group", kde=True)
    peaks = [line.get_xdata()[np.argmax(line.get_ydata())] for line in ax.lines]
    assert abs(peaks[0] - 0) < 1.5 and abs(peaks[1] - 10) < 1.5


def test_hist_kde_fits_a_level_with_just_two_values() -> None:
    data = pd.DataFrame({"value": [1.0, 2.0, 1.0, 2.0], "group": ["a"] * 4})
    assert len(dist.hist(data, "value", "group", kde=True).lines) == 1


def test_hist_kde_of_a_column_above_the_cap_is_drawn_from_a_sample(
    frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dist, "KDE_MAX_N", 50)
    first = dist.hist(frame, "value", kde=True, n_bins=12)
    second = dist.hist(frame, "value", kde=True, n_bins=12)
    (line,) = first.lines
    assert np.array_equal(line.get_ydata(), second.lines[0].get_ydata())
    assert np.isclose(curve_area(line), bar_area(first), rtol=0.1)


def test_hist_options_are_keyword_only(frame: pd.DataFrame) -> None:
    with pytest.raises(TypeError):
        dist.hist(frame, "value", None, True)  # type: ignore[misc]


@pytest.mark.parametrize(
    ("hue", "size"), [(None, THEME.figsize), ("group", THEME.grouped_figsize)]
)
def test_hist_default_figure_size(
    frame: pd.DataFrame, hue: str | None, size: tuple[float, float]
) -> None:
    assert tuple(dist.hist(frame, "value", hue).figure.get_size_inches()) == size


def test_hist_share_of_an_empty_bin_is_zero() -> None:
    data = pd.DataFrame(
        {"value": [0.0, 0.1, 0.2, 9.8, 9.9, 10.0], "group": list("ababab")}
    )
    ax = dist.hist(data, "value", "group", pct=True, norm="x", n_bins=5)
    assert heights(ax)[[1, 2, 3, 6, 7, 8]].tolist() == [0.0] * 6  # the middle bins


def test_faceted_hist_gives_each_panel_its_own_scale() -> None:
    data = pd.DataFrame(
        {
            "value": np.r_[np.zeros(100), np.arange(5.0)],
            "group": ["a"] * 100 + ["b"] * 5,
        }
    )
    first, second = dist.faceted_hist(data, "value", "group", kde=False)
    assert first.get_ylim()[1] > 5 * second.get_ylim()[1]


def test_faceted_hist_and_normality_report_options_are_keyword_only(
    frame: pd.DataFrame,
) -> None:
    with pytest.raises(TypeError):
        dist.faceted_hist(frame, "value", "group", False)  # type: ignore[misc]
    with pytest.raises(TypeError):
        dist.normality_report(frame, "value", True)  # type: ignore[misc]


def test_normality_report_draws_in_the_first_palette_colour(
    frame: pd.DataFrame,
) -> None:
    fig = dist.normality_report(frame.dropna(), "value", kde=False)
    face = fig.axes[0].patches[0].get_facecolor()
    assert to_hex(face) == palettes.current().categorical[0].lower()
