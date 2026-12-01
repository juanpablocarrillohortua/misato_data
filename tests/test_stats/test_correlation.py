"""Behaviour of correlation and relevance, as a user would call them."""

import numpy as np
import pandas as pd
import pytest

from misato import config
from misato.plots import correlation as plots
from misato.stats import correlation, relevance


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    a = rng.normal(size=300)
    return pd.DataFrame(
        {
            "a": a,
            "b": 2 * a + rng.normal(scale=0.1, size=300),
            "c": rng.normal(size=300),
            "y": (a > 0).astype(int),
            "label": ["x"] * 300,
        }
    )


def test_matrix_uses_only_numeric_columns_and_is_symmetric(frame: pd.DataFrame) -> None:
    m = correlation.matrix(frame)
    assert list(m.columns) == ["a", "b", "c", "y"]
    assert np.allclose(m.to_numpy(), m.to_numpy().T)
    assert m.loc["a", "b"] > 0.99


def test_matrix_needs_two_numeric_columns(frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="2 numeric"):
        correlation.matrix(frame, ["a", "label"])


def test_matrix_rejects_an_unknown_method(frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="method"):
        correlation.matrix(frame, method="distance")  # type: ignore[arg-type]


def test_with_target_complete_cases_drops_rows_missing_anywhere() -> None:
    frame = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, np.nan],
            "z": [np.nan, 1.0, 2.0, 3.0, 4.0],
            "y": [1.0, 2.0, 3.0, 5.0, 1.0],
        }
    )
    pairwise = correlation.with_target(frame, "y", ["x", "z"])
    complete = correlation.with_target(frame, "y", ["x", "z"], complete_cases=True)
    assert list(complete.index) == ["x", "z"]
    assert not np.isclose(pairwise["z"], complete["z"])


def test_mutual_information_is_highest_for_the_informative_feature(
    frame: pd.DataFrame,
) -> None:
    mi = relevance.mutual_information(frame, "y", ["a", "c"])
    assert mi["a"] > mi["c"]


def test_relevance_score_is_between_0_and_1_and_ranks_the_signal_last(
    frame: pd.DataFrame,
) -> None:
    score = relevance.relevance(frame, "y", ["a", "b", "c"])
    assert score["score"].between(0, 1).all()
    assert score.index[-1] in {"a", "b"} and score.index[0] == "c"


def test_relevance_weights_must_not_sum_to_zero(frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="weights"):
        relevance.relevance(frame, "y", ["a", "c"], weights=(0.0, 0.0))


def test_relevance_needs_a_known_target(frame: pd.DataFrame) -> None:
    with pytest.raises(KeyError, match="target"):
        relevance.relevance(frame, "target")


def test_corr_matrix_draws_the_lower_triangle_without_the_diagonal(
    frame: pd.DataFrame,
) -> None:
    ax = plots.corr_matrix(frame, ["a", "b", "c"])
    assert len(ax.texts) == 3


def test_relevance_chart_labels_follow_the_locale(frame: pd.DataFrame) -> None:
    score = relevance.relevance(frame, "y", ["a", "c"])
    with config.option_context(locale="en"):
        ax = plots.relevance(score)
    assert ax.figure.texts[0].get_text() == "Combined Relevance Score"
