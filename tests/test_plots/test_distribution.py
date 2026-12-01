"""Behaviour of the histograms, as a user would call them."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from misato import config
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
