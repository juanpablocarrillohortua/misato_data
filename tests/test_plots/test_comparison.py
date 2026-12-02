"""Behaviour of the grouped boxplot, as a user would call them."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from misato import config
from misato.config.theme import THEME
from misato.plots import comparison


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {"value": rng.normal(size=90), "group": np.repeat(["a", "b", "c"], 30)}
    )


@pytest.fixture
def spread() -> pd.DataFrame:
    """Level "a" has two planted outliers per side, "b" none at all."""
    a = np.r_[np.linspace(-1, 1, 40), [-9.0, -8.0, 8.0, 9.0]]
    b = np.linspace(-1, 1, 44)
    return pd.DataFrame({"value": np.r_[a, b], "group": ["a"] * 44 + ["b"] * 44})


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


def test_boxplot_draws_only_the_values_beyond_the_whiskers(
    spread: pd.DataFrame,
) -> None:
    ax = comparison.boxplot(spread, "value", "group")
    assert np.array_equal(np.sort(points(ax)[:, 1]), [-9.0, -8.0, 8.0, 9.0])


def test_boxplot_outliers_sit_on_their_own_box_in_its_colour(
    spread: pd.DataFrame,
) -> None:
    ax = comparison.boxplot(spread, "value", "group", palette=["#112233", "#445566"])
    (dots,) = ax.collections
    assert np.all(np.abs(dots.get_offsets()[:, 0] - 0) < 0.5)  # box "a" is at x=0
    assert to_hex(dots.get_facecolor()[0]) == "#112233"


def test_boxplot_outliers_sit_on_their_box_with_a_categorical_dtype(
    spread: pd.DataFrame,
) -> None:
    ax = comparison.boxplot(spread.astype({"group": "category"}), "value", "group")
    box = ax.patches[0].get_path().vertices[:, 0]  # the box of level "a"
    (dots,) = ax.collections
    assert np.isclose((box.min() + box.max()) / 2, 0)
    assert np.all(np.abs(dots.get_offsets()[:, 0]) < 0.1)


def test_boxplot_horizontal_by_a_numeric_column_draws_one_box_per_level() -> None:
    rng = np.random.default_rng(1)
    data = pd.DataFrame(
        {"price": rng.normal(size=60), "level": np.repeat([1, 2, 3], 20)}
    )
    ax = comparison.boxplot(data, "price", "level", orient="h")
    assert [t.get_text() for t in ax.get_yticklabels()] == ["1", "2", "3"]
    assert len(ax.patches) == 3


def test_boxplot_horizontal_puts_the_outliers_on_the_value_axis(
    spread: pd.DataFrame,
) -> None:
    ax = comparison.boxplot(spread, "value", "group", orient="h")
    assert np.array_equal(np.sort(points(ax)[:, 0]), [-9.0, -8.0, 8.0, 9.0])


def test_boxplot_without_outliers_in_the_data_draws_no_points(
    frame: pd.DataFrame,
) -> None:
    calm = frame.assign(value=np.tile(np.linspace(-1, 1, 30), 3))
    assert not comparison.boxplot(calm, "value", "group").collections


def test_boxplot_points_was_renamed_outliers(spread: pd.DataFrame) -> None:
    with pytest.raises(TypeError, match="points"):
        comparison.boxplot(spread, "value", "group", points=False)  # type: ignore[call-arg]


def test_boxplot_jitter_is_reproducible_and_leaves_numpy_state_alone(
    spread: pd.DataFrame,
) -> None:
    np.random.seed(123)  # noqa: NPY002 - the global RNG is what is under test
    before = np.random.get_state()[1].copy()  # noqa: NPY002
    first = points(comparison.boxplot(spread, "value", "group", random_state=5))
    second = points(comparison.boxplot(spread, "value", "group", random_state=5))
    assert np.array_equal(first, second)
    assert np.array_equal(np.random.get_state()[1], before)  # noqa: NPY002


def test_boxplot_outliers_false_draws_no_points(spread: pd.DataFrame) -> None:
    assert not comparison.boxplot(spread, "value", "group", outliers=False).collections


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


@pytest.fixture
def second() -> pd.DataFrame:
    """Only the second level, "b", has outliers; "a" has none."""
    a = np.linspace(-1, 1, 40)
    b = np.r_[np.linspace(-1, 1, 36), [-9.0, -8.5, -8.0, 8.0, 8.5, 9.0]]
    return pd.DataFrame({"value": np.r_[a, b], "group": ["a"] * 40 + ["b"] * 42})


@pytest.mark.parametrize("orient", ["v", "h"])
def test_boxplot_outliers_of_a_later_level_sit_on_that_box(
    second: pd.DataFrame, orient: str
) -> None:
    ax = comparison.boxplot(second, "value", "group", orient=orient)  # type: ignore[arg-type]
    (dots,) = ax.collections
    spots, values = (
        dots.get_offsets().T if orient == "v" else dots.get_offsets().T[::-1]
    )
    assert np.array_equal(np.sort(values), [-9.0, -8.5, -8.0, 8.0, 8.5, 9.0])
    jitter = THEME.jitter
    assert np.all(np.abs(spots - 1) <= jitter)  # box "b" is at 1
    assert spots.min() < 1 < spots.max()  # jittered both ways, not stacked


def test_boxplot_draws_each_outlier_once(spread: pd.DataFrame) -> None:
    ax = comparison.boxplot(spread, "value", "group")
    seaborn_fliers = [
        line
        for line in ax.lines
        if line.get_marker() not in ("None", "", " ")
        and len(line.get_xdata())
        and line.get_markersize() > 0
    ]
    assert not seaborn_fliers


def test_boxplot_options_are_keyword_only(spread: pd.DataFrame) -> None:
    with pytest.raises(TypeError):
        comparison.boxplot(spread, "value", "group", "h")  # type: ignore[misc]


@pytest.mark.parametrize(
    ("orient", "size"),
    [("v", THEME.box_figsize), ("h", THEME.box_figsize_horizontal)],
)
def test_boxplot_default_figure_size_follows_the_orientation(
    spread: pd.DataFrame, orient: str, size: tuple[float, float]
) -> None:
    ax = comparison.boxplot(spread, "value", "group", orient=orient)  # type: ignore[arg-type]
    assert tuple(ax.figure.get_size_inches()) == size


@pytest.mark.parametrize(("rot", "expected"), [(None, 45.0), (0, 0.0)])
def test_boxplot_rotates_the_category_labels(
    spread: pd.DataFrame, rot: float | None, expected: float
) -> None:
    kwargs = {} if rot is None else {"rot": rot}
    ax = comparison.boxplot(spread, "value", "group", **kwargs)
    assert {tick.get_rotation() for tick in ax.get_xticklabels()} == {expected}


def test_boxplot_horizontal_keeps_the_numbers_and_categories_level(
    spread: pd.DataFrame,
) -> None:
    ax = comparison.boxplot(spread, "value", "group", orient="h")
    assert {tick.get_rotation() for tick in ax.get_xticklabels()} == {0.0}
    assert {tick.get_rotation() for tick in ax.get_yticklabels()} == {0.0}


def test_boxplot_horizontal_rot_turns_the_category_labels(spread: pd.DataFrame) -> None:
    ax = comparison.boxplot(spread, "value", "group", orient="h", rot=30)
    assert {tick.get_rotation() for tick in ax.get_yticklabels()} == {30.0}
    assert {tick.get_rotation() for tick in ax.get_xticklabels()} == {0.0}
