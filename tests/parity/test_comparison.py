"""Parity: misato.plots.comparison against bivaraite_boxplot."""

import copy
from typing import Any

import pytest

from misato.plots import comparison
from tests.parity.cases import df
from tests.parity.check import assert_parity, case_names

UNIT = "comparison"

#: case -> (call, index of the value axis in the strip points' offsets)
CALLS = {
    "boxplot_default": (lambda: comparison.boxplot(df(), "area", "property_type"), 1),
    "boxplot_h_nopoints": (
        lambda: comparison.boxplot(
            df(), "price", "stratum", orient="h", points=False, title="Precio"
        ),
        0,
    ),
}


def value_axis_only(axis: int) -> Any:
    """Keep only the value coordinate of scatter points: legacy jitter was unseeded."""

    def normalize(run: dict[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(run)
        for fig in out["figures"]:
            for ax in fig["axes"]:
                for coll in ax["collections"]:
                    if "offsets" in coll:
                        coll["offsets"] = [point[axis] for point in coll["offsets"]]
        return out

    return normalize


def test_every_case_is_covered() -> None:
    assert set(CALLS) == case_names(UNIT)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_parity(name: str) -> None:
    call, axis = CALLS[name]
    assert_parity(
        UNIT,
        name,
        call,
        keys=("figures", "shown", "error"),  # legacy returned None after show()
        normalize=value_axis_only(axis),
    )
