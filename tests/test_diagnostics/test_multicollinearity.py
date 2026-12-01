"""Behaviour of the VIF table, as a user would call it."""

import numpy as np
import pandas as pd
import pytest

from misato.diagnostics import multicollinearity


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=200), rng.normal(size=200)
    return pd.DataFrame(
        {
            "y": rng.normal(size=200),
            "a": a,
            "b": b,
            "near_a": a + rng.normal(scale=0.05, size=200),
            "label": ["x"] * 200,
        }
    )


def test_vif_flags_the_collinear_pair_and_not_the_independent_column(
    frame: pd.DataFrame,
) -> None:
    table = multicollinearity.vif(frame, "y").set_index("variable")
    assert table.loc["a", "high"] and table.loc["near_a", "high"]
    assert not table.loc["b", "high"] and table.loc["b", "vif"] < 2


def test_vif_excludes_the_target_and_non_numeric_columns(frame: pd.DataFrame) -> None:
    table = multicollinearity.vif(frame, "y")
    assert set(table["variable"]) == {"a", "b", "near_a"}


def test_vif_is_sorted_from_most_to_least_inflated(frame: pd.DataFrame) -> None:
    vif = multicollinearity.vif(frame, "y")["vif"].to_numpy()
    assert np.all(np.diff(vif) <= 0)


def test_constant_columns_are_reported_not_computed(frame: pd.DataFrame) -> None:
    frame["flat"] = 1.0
    with pytest.warns(UserWarning, match="zero variance"):
        table = multicollinearity.vif(frame, "y").set_index("variable")
    assert np.isnan(table.loc["flat", "vif"])
    assert table.loc["flat", "dropped"] == "varianza cero"


def test_an_exact_linear_dependence_warns(frame: pd.DataFrame) -> None:
    frame["sum"] = frame["a"] + frame["b"]
    with pytest.warns(UserWarning, match="rank"):
        multicollinearity.vif(frame, "y")


def test_vif_needs_two_numeric_features(frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="two numeric"):
        multicollinearity.vif(frame, "y", ["a", "label"])


def test_condition_index_grows_with_collinearity(frame: pd.DataFrame) -> None:
    low = multicollinearity.condition_index(frame, ["a", "b"])
    high = multicollinearity.condition_index(frame, ["a", "near_a"])
    assert low < 3 < high
