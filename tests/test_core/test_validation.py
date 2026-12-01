"""Behaviour of input validation at the package boundary."""

import numpy as np
import pandas as pd
import pytest

from misato._core.validation import (
    column_list,
    numeric_values,
    require_columns,
    require_positive_int,
)


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"price": [1.0], "prices": [2.0], "price_m2": [3.0], "price_x": [4.0], "a": [5]}
    )


def test_every_requested_column_is_checked(frame: pd.DataFrame) -> None:
    require_columns(frame, "price", "a")
    with pytest.raises(KeyError, match="'nope'"):
        require_columns(frame, "price", "nope")


def test_a_missing_column_suggests_at_most_three_close_names(
    frame: pd.DataFrame,
) -> None:
    with pytest.raises(KeyError) as error:
        require_columns(frame, "pric")
    message = str(error.value)
    assert "did you mean" in message
    assert message.count("'price") == 3


def test_a_missing_column_without_close_names_has_no_hint(frame: pd.DataFrame) -> None:
    with pytest.raises(KeyError) as error:
        require_columns(frame, "zzzz")
    assert "did you mean" not in str(error.value)


@pytest.mark.parametrize("good", [1, 2, 60])
def test_positive_integers_are_accepted(good: int) -> None:
    require_positive_int("n", good)


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "3", None])
def test_anything_else_is_rejected(bad: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        require_positive_int("n", bad)


def test_numeric_values_keeps_only_finite_values() -> None:
    frame = pd.DataFrame({"v": [1.0, np.nan, np.inf, -np.inf, 2.0]})
    assert numeric_values(frame, "v").tolist() == [1.0, 2.0]


def test_a_single_finite_value_is_enough() -> None:
    assert numeric_values(pd.DataFrame({"v": [np.nan, 3.0]}), "v").tolist() == [3.0]


def test_numeric_values_rejects_text_and_all_missing() -> None:
    with pytest.raises(TypeError, match="not numeric"):
        numeric_values(pd.DataFrame({"v": ["a"]}), "v")
    with pytest.raises(ValueError, match="no finite"):
        numeric_values(pd.DataFrame({"v": [np.nan]}), "v")


@pytest.mark.parametrize(
    ("given", "expected"),
    [("price", ["price"]), (["a", "b"], ["a", "b"]), (("a",), ["a"]), (7, [7])],
)
def test_column_list_accepts_one_name_or_many(given: object, expected: list) -> None:
    assert column_list(given) == expected  # type: ignore[arg-type]
