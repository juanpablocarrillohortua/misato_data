"""Parity: misato.plots.distribution against fancy_hist and category_vs_numeric_plot."""

import copy
from typing import Any

import pytest

from misato.plots import distribution as dist
from tests.parity.cases import df
from tests.parity.check import assert_parity, case_names

UNIT = "distribution"

CALLS = {
    "hist_default": lambda: dist.hist(df(), "area"),
    "hist_pct_bins": lambda: dist.hist(
        df(), "rooms", pct=True, labels="both", n_bins=7, rot=45
    ),
    "hist_counts_labels": lambda: dist.hist(
        df(), "price", labels="count", title="Precio"
    ),
    "num_relation_x": lambda: dist.hist(df(), "area", "is_popular"),
    "num_relation_hue_pct": lambda: dist.hist(
        df(), "stratum", "property_type", pct=True, norm="hue", labels="pct"
    ),
    "num_relation_all": lambda: dist.hist(
        df(), "area", "has_parking", pct=True, norm="all", n_bins=12
    ),
    "faceted": lambda: dist.faceted_hist(df(), "area", "property_type"),
    "faceted_nokde": lambda: dist.faceted_hist(
        df(), "price", "stratum", kde=False, col_wrap=2, title="Precio por estrato"
    ),
}

#: The legacy facet function returned None; misato returns the panels.
RETURNS_NOW = {"faceted", "faceted_nokde"}


def without_ticks(run: dict[str, Any]) -> dict[str, Any]:
    """Drop tick labels: legacy sns.set_theme enlarged fonts globally, so fewer
    ticks fit. Tick density is styling; bars, KDE lines and titles still compare.
    """
    out = copy.deepcopy(run)
    for fig in out["figures"]:
        for ax in fig["axes"]:
            ax.pop("xticklabels")
            ax.pop("yticklabels")
    return out


def test_every_case_is_covered() -> None:
    assert set(CALLS) == case_names(UNIT)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_parity(name: str) -> None:
    keys = (
        ("figures", "shown", "error")
        if name in RETURNS_NOW
        else ("result", "figures", "shown", "error")
    )
    normalize = without_ticks if name in RETURNS_NOW else None
    assert_parity(UNIT, name, CALLS[name], keys=keys, normalize=normalize)
