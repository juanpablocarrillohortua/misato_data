"""Parity: misato.plots.categorical against fancy_barplot and segmented_bars."""

import pytest

from misato.plots import categorical as cat
from tests.parity.cases import df
from tests.parity.check import assert_parity, case_names

UNIT = "categorical"

CALLS = {
    "bars_default": lambda: cat.bars(df(), "property_type"),
    "bars_pct_both_top": lambda: cat.bars(
        df(), "stratum", pct=True, labels="both", top=4, rot=30
    ),
    "bars_order_title": lambda: cat.bars(
        df(),
        "property_type",
        labels="count",
        title="Tipos",
        order=["lote", "casa", "inexistente"],
    ),
    "relation_x": lambda: cat.bars(df(), "property_type", "is_popular", labels="count"),
    "relation_hue_pct": lambda: cat.bars(
        df(), "stratum", "property_type", pct=True, norm="hue", labels="pct", top=4
    ),
    "relation_all_pct": lambda: cat.bars(
        df(), "rooms", "has_parking", pct=True, norm="all", labels="both"
    ),
    "segmented_default": lambda: cat.segmented_bars(df(), "property_type", "stratum"),
    "segmented_counts_bar": lambda: cat.segmented_bars(
        df(), "rooms", "property_type", pct=False, labels="count", ncols=2, top=3
    ),
    "segmented_norm_bar": lambda: cat.segmented_bars(
        df(), "stratum", "is_popular", norm="x", labels="pct", sharey=False
    ),
    "segmented_norm_all": lambda: cat.segmented_bars(
        df(), "stratum", "has_parking", norm="all", labels="both"
    ),
}


def test_every_case_is_covered() -> None:
    assert set(CALLS) == case_names(UNIT)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_parity(name: str) -> None:
    assert_parity(UNIT, name, CALLS[name])
