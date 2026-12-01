"""Behaviour of the categorical bar charts, as a user would call them."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from misato import config
from misato.plots import categorical as cat


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "kind": ["a"] * 6 + ["b"] * 3 + ["c"],
            "flag": [0, 1, 0, 1, 0, 0, 1, 1, 0, 1],
        }
    )


def heights(ax: plt.Axes) -> list[float]:
    return [p.get_height() for p in ax.patches]


def test_bars_draws_the_counts_largest_first(frame: pd.DataFrame) -> None:
    ax = cat.bars(frame, "kind")
    assert heights(ax) == [6, 3, 1]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b", "c"]


def test_bars_pct_draws_shares_of_the_total(frame: pd.DataFrame) -> None:
    ax = cat.bars(frame, "kind", pct=True)
    assert np.allclose(heights(ax), [60, 30, 10])


def test_bars_draws_into_the_axes_given(frame: pd.DataFrame) -> None:
    _, ax = plt.subplots()
    assert cat.bars(frame, "kind", ax=ax) is ax


def test_bars_with_hue_normalises_each_x_group_to_100(frame: pd.DataFrame) -> None:
    ax = cat.bars(frame, "kind", "flag", pct=True, norm="x")
    totals: dict[int, float] = {}
    for p in ax.patches:
        if p.get_width():
            group = round(p.get_x() + p.get_width() / 2)
            totals[group] = totals.get(group, 0) + p.get_height()
    assert sorted(totals) == [0, 1, 2]
    assert np.allclose(list(totals.values()), 100)


def test_bars_labels_follow_the_locale(frame: pd.DataFrame) -> None:
    assert cat.bars(frame, "kind").get_ylabel() == "Conteo"
    with config.option_context(locale="en"):
        ax = cat.bars(frame, "kind")
    assert ax.get_ylabel() == "Count"
    assert ax.get_title(loc="left") == "Distribution of Kind"


def test_bars_rejects_an_unknown_label_mode(frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="labels"):
        cat.bars(frame, "kind", labels="everything")  # type: ignore[arg-type]


def test_bars_rejects_a_missing_column(frame: pd.DataFrame) -> None:
    with pytest.raises(KeyError, match="kinds"):
        cat.bars(frame, "kinds")


def test_segmented_bars_gives_one_panel_per_segment(frame: pd.DataFrame) -> None:
    axes = cat.segmented_bars(frame, "flag", "kind")
    assert len(axes) == 3
    assert [ax.get_title(loc="left") for ax in axes] == [
        "Kind = a  (n=6)",
        "Kind = b  (n=3)",
        "Kind = c  (n=1)",
    ]


def test_segmented_bars_keeps_missing_values_when_asked() -> None:
    frame = pd.DataFrame({"kind": ["a", None, "a"], "seg": ["s", "s", "t"]})
    axes = cat.segmented_bars(frame, "kind", "seg", dropna=False, pct=False)
    labels = [t.get_text() for t in axes[0].get_xticklabels()]
    assert "Sin datos" in labels


def test_segmented_bars_refuses_too_many_panels() -> None:
    frame = pd.DataFrame({"kind": ["a"] * 30, "seg": range(30)})
    with pytest.raises(ValueError, match="30"):
        cat.segmented_bars(frame, "kind", "seg")


def test_segmented_bars_refuses_the_same_column_twice(frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="kind"):
        cat.segmented_bars(frame, "kind", "kind")


def test_segmented_bars_needs_enough_axes(frame: pd.DataFrame) -> None:
    _, axes = plt.subplots(1, 2)
    with pytest.raises(ValueError, match="3"):
        cat.segmented_bars(frame, "flag", "kind", axes=axes)
