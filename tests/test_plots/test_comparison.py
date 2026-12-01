"""Behaviour of the grouped boxplot, as a user would call them."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from misato import config
from misato.plots import comparison


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {"value": rng.normal(size=90), "group": np.repeat(["a", "b", "c"], 30)}
    )


def points(ax: plt.Axes) -> np.ndarray:
    return np.vstack([c.get_offsets() for c in ax.collections])


def test_boxplot_puts_one_box_per_level_on_the_category_axis(
    frame: pd.DataFrame,
) -> None:
    ax = comparison.boxplot(frame, "value", "group")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b", "c"]
    assert ax.get_xlabel() == "Group" and ax.get_ylabel() == "Value"


def test_boxplot_horizontal_swaps_the_axes(frame: pd.DataFrame) -> None:
    ax = comparison.boxplot(frame, "value", "group", orient="h")
    assert [t.get_text() for t in ax.get_yticklabels()] == ["a", "b", "c"]
    assert ax.get_xlabel() == "Value"


def test_boxplot_draws_every_value_as_a_point(frame: pd.DataFrame) -> None:
    ax = comparison.boxplot(frame, "value", "group")
    assert np.allclose(np.sort(points(ax)[:, 1]), np.sort(frame["value"]))


def test_boxplot_jitter_is_reproducible_and_leaves_numpy_state_alone(
    frame: pd.DataFrame,
) -> None:
    np.random.seed(123)  # noqa: NPY002 - the global RNG is what is under test
    before = np.random.get_state()[1].copy()  # noqa: NPY002
    first = points(comparison.boxplot(frame, "value", "group", random_state=5))
    second = points(comparison.boxplot(frame, "value", "group", random_state=5))
    assert np.array_equal(first, second)
    assert np.array_equal(np.random.get_state()[1], before)  # noqa: NPY002


def test_boxplot_without_points_draws_none(frame: pd.DataFrame) -> None:
    assert not comparison.boxplot(frame, "value", "group", points=False).collections


def test_boxplot_draws_into_the_axes_given(frame: pd.DataFrame) -> None:
    _, ax = plt.subplots()
    assert comparison.boxplot(frame, "value", "group", ax=ax) is ax


def test_boxplot_rejects_an_unknown_orientation(frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="orient"):
        comparison.boxplot(frame, "value", "group", orient="x")  # type: ignore[arg-type]


def test_boxplot_title_follows_the_locale(frame: pd.DataFrame) -> None:
    with config.option_context(locale="en"):
        ax = comparison.boxplot(frame, "value", "group")
    assert ax.get_title(loc="left") == "Distribution of Value by Group"
