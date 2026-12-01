"""Behaviour of the dependence tests, as a user would call them."""

import numpy as np
import pandas as pd
import pytest

from misato import config
from misato._core.kinds import infer_kind
from misato.stats import association


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    group = np.repeat(["a", "b", "c"], 100)
    shift = {"a": 0.0, "b": 0.0, "c": 3.0}
    return pd.DataFrame(
        {
            "group": group,
            "value": [rng.normal(shift[g]) for g in group],
            "noise": rng.normal(size=300),
            "linked": np.where(group == "c", "yes", rng.choice(["yes", "no"], 300)),
            "coin": rng.choice(["h", "t"], 300),
            "constant": ["k"] * 300,
        }
    )


def test_categorical_detects_dependence_and_reports_effect_size(
    frame: pd.DataFrame,
) -> None:
    table = association.categorical(frame, "group", ["linked", "coin"])
    linked = table.set_index("feature").loc["linked"]
    assert linked["decision"] == "Se rechaza H0"
    assert 0 < linked["cramers_v"] <= 1
    assert "yes × c (+" in linked["post_hoc"]


def test_categorical_marks_single_level_variables_as_not_applicable(
    frame: pd.DataFrame,
) -> None:
    row = association.categorical(frame, "group", ["constant"]).iloc[0]
    assert row["test"] == "no aplica" and np.isnan(row["p_value"])


def test_categorical_uses_yates_on_2x2(frame: pd.DataFrame) -> None:
    row = association.categorical(frame, "coin", ["linked"]).iloc[0]
    assert row["test"] == "chi-cuadrado (Yates)" and row["dof"] == 1


def test_numeric_by_category_finds_the_shifted_group(frame: pd.DataFrame) -> None:
    row = association.numeric_by_category(frame, "value", ["group"]).iloc[0]
    assert row["decision"] == "Se rechaza H0"
    assert "c" in row["post_hoc"]


def test_numeric_by_category_needs_two_large_enough_groups(frame: pd.DataFrame) -> None:
    row = association.numeric_by_category(frame, "value", ["group"], n_min=101).iloc[0]
    assert row["test"] == "no aplica"


@pytest.mark.parametrize(
    ("values", "kind"),
    [
        (pd.Series(["a", "b"]), "categorical"),
        (pd.Series([True, False]), "categorical"),
        (pd.Series([1, 2, 3, 1]), "categorical"),
        (pd.Series(range(50)), "discrete"),
        (pd.Series([0.5, 1.25, 3.0]), "continuous"),
    ],
)
def test_kinds_are_inferred_from_dtype_and_cardinality(
    values: pd.Series, kind: str
) -> None:
    assert infer_kind(values, max_categories=10) == kind


def test_against_target_picks_the_test_from_both_kinds(frame: pd.DataFrame) -> None:
    table = association.against_target(frame, "value", ["group", "noise"])
    tests = dict(zip(table["feature"], table["test"], strict=True))
    assert tests["group"] in {"ANOVA (F)", "Kruskal-Wallis (H)"}
    assert tests["noise"] in {"r de Pearson", "rho de Spearman"}


def test_against_target_rejects_unknown_kinds_and_overlaps(frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="kinds"):
        association.against_target(
            frame, "value", ["group"], kinds={"group": "nominal"}
        )
    with pytest.raises(ValueError, match="target"):
        association.against_target(frame, "value", ["value"])


def test_text_follows_the_locale(frame: pd.DataFrame) -> None:
    with config.option_context(locale="en"):
        row = association.numeric_by_category(frame, "value", ["group"]).iloc[0]
    assert row["decision"] == "H0 rejected"
