"""Behaviour of the small shared helpers: tables, kinds, registry, formatting."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from misato import config
from misato._core.formatting import pretty, unit_label
from misato._core.kinds import infer_kind
from misato._core.registry import Registry
from misato._core.tables import shares


@pytest.fixture
def table() -> pd.DataFrame:
    return pd.DataFrame({"a": [1, 3], "b": [1, 5]}, index=["x", "y"])


def test_shares_along_rows(table: pd.DataFrame) -> None:
    assert np.allclose(shares(table, "rows").sum(axis=1), 100)
    assert np.isclose(shares(table, "rows").loc["x", "a"], 50)


def test_shares_along_columns(table: pd.DataFrame) -> None:
    assert np.allclose(shares(table, "columns").sum(axis=0), 100)
    assert np.isclose(shares(table, "columns").loc["x", "a"], 25)


def test_shares_of_the_grand_total(table: pd.DataFrame) -> None:
    result = shares(table, "all")
    assert np.isclose(result.to_numpy().sum(), 100)
    assert np.isclose(result.loc["y", "b"], 50)


def test_whole_numbers_at_the_category_limit_are_categorical() -> None:
    assert infer_kind(pd.Series(range(10)), max_categories=10) == "categorical"
    assert infer_kind(pd.Series(range(11)), max_categories=10) == "discrete"


def test_an_empty_numeric_column_counts_as_categorical() -> None:
    assert infer_kind(pd.Series([], dtype=float), max_categories=10) == "categorical"


def test_registry_lists_the_options_for_an_unknown_name() -> None:
    registry: Registry = Registry("test")
    registry.register("one")(lambda: 1)
    with pytest.raises(ValueError, match="'one'"):
        registry.get("two")
    assert registry.names() == ("one",)


def test_registry_refuses_a_duplicate_name() -> None:
    registry: Registry = Registry("test")
    registry.register("one")(lambda: 1)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("one")(lambda: 2)


def test_formatting_of_column_names() -> None:
    assert pretty("property_type") == "Property Type"
    assert unit_label("bill_length_mm") == "bill_length\n(mm)"
    assert unit_label("body_mass_g") == "body_mass\n(g)"
    assert unit_label("plain") == "plain"


@pytest.mark.parametrize("folder", ["cache", Path("cache")])
def test_cache_dir_accepts_a_str_or_a_path(folder: object) -> None:
    with config.option_context(cache_dir=folder):
        assert config.get_option("cache_dir") == folder


def test_cache_dir_rejects_other_values() -> None:
    with pytest.raises(ValueError, match="str or Path"):
        config.set_option("cache_dir", 5)
