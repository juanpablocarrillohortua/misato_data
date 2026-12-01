"""Parity: misato.diagnostics.pca + plots.diagnostics against pca_plots."""

from typing import Any

import pytest

from misato.diagnostics import pca
from misato.plots import diagnostics as plots
from tests.parity.cases import pca_inputs, ppca_inputs
from tests.parity.check import assert_parity, case_names

UNIT = "pca"


def loadings_case(**kw: Any) -> Any:
    """Legacy returned ``(loadings, (fig, axes))``; the figure compares on its own."""
    model, names = pca_inputs()
    plots.loadings_chart(model, names, **kw)
    return pca.loadings(model, names)


#: case -> (call, keys). Legacy chart functions returned ``(fig, axes)``
#: (and printed advice); misato returns the axes, so the figure is compared.
FIGURES = ("figures", "shown", "error")
CALLS = {
    "scree": (lambda: plots.scree(pca_inputs()[0], pca_inputs()[1]), FIGURES),
    "scree_threshold": (
        lambda: plots.scree(pca_inputs()[0], threshold=60),
        FIGURES,
    ),
    "loadings": (lambda: loadings_case(), FIGURES),
    "loadings_pc23": (lambda: loadings_case(pc_x="PC2", pc_y="PC3"), FIGURES),
    "ppca": (lambda: plots.ppca_chart(*ppca_inputs()), FIGURES),
}


def test_every_case_is_covered() -> None:
    assert set(CALLS) == case_names(UNIT)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_parity(name: str) -> None:
    call, keys = CALLS[name]
    assert_parity(UNIT, name, call, keys=keys)


@pytest.mark.parametrize("name", ["loadings", "loadings_pc23"])
def test_loadings_table_parity(name: str) -> None:
    from tests.parity.check import golden
    from tests.parity.fingerprint import assert_same

    expected = golden(UNIT, name)["result"][0]
    assert_same(pca.loadings(*pca_inputs()), expected)
