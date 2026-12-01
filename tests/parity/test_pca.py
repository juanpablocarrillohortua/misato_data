"""Parity: misato.diagnostics.pca + plots.diagnostics against pca_plots."""

from typing import Any

import numpy as np
import pytest

from misato.diagnostics import pca
from misato.plots import diagnostics as plots
from tests.parity.cases import pca_inputs as captured_inputs
from tests.parity.cases import ppca_inputs
from tests.parity.check import assert_parity, case_names, golden

UNIT = "pca"


def pca_inputs() -> tuple[Any, list[str]]:
    """The captured PCA, each component's sign aligned with the golden's.

    A principal component is only defined up to sign, and scikit-learn
    breaks ties by the last bit of the loadings (PC5 here splits +-0.7071
    between two collinear features), so the sign differs by platform.
    """
    model, names = captured_inputs()
    expected = golden(UNIT, "loadings")["result"][0].to_numpy()
    signs = np.sign(np.sum(model.components_ * expected.T, axis=1))
    model.components_ = model.components_ * signs[:, None]
    return model, names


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
    from tests.parity.fingerprint import assert_same

    expected = golden(UNIT, name)["result"][0]
    assert_same(pca.loadings(*pca_inputs()), expected)


#: The same goldens, reached through PCADiagnostics: the class path is proven
#: against the legacy too (its scree labels are the component names).
def diag() -> pca.PCADiagnostics:
    return pca.PCADiagnostics(*pca_inputs())


CLASS_CALLS = {
    "scree_threshold": lambda: diag().scree(threshold=60),
    "loadings": lambda: diag().loadings_chart(),
    "loadings_pc23": lambda: diag().loadings_chart(pc_x="PC2", pc_y="PC3"),
}


@pytest.mark.parametrize("name", sorted(CLASS_CALLS))
def test_class_parity(name: str) -> None:
    assert_parity(UNIT, name, CLASS_CALLS[name], keys=FIGURES)


def test_report_draws_the_legacy_scree_then_loadings() -> None:
    from tests.parity.fingerprint import assert_same, run

    actual = run(lambda: diag().report(threshold=60, pc_x="PC2", pc_y="PC3"))
    expected = (
        golden(UNIT, "scree_threshold")["figures"]
        + golden(UNIT, "loadings_pc23")["figures"]
    )
    assert_same(actual["figures"], expected, "pca/report.figures")
