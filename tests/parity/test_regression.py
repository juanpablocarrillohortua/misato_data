"""Parity: misato.diagnostics.regression + plots.diagnostics +
interactive.influence against fast_OLS.DiagnosticoOLS.
"""

from typing import Any

import pandas as pd
import pytest

from misato.diagnostics.regression import InfluenceCheck, OLSDiagnostics
from misato.interactive.influence import influence_plot
from misato.plots import diagnostics as plots
from tests.parity.cases import ols_model, regression
from tests.parity.check import assert_parity, case_names, golden

UNIT = "regression"

COEFFICIENTS = {
    "coefficient": "coeficiente",
    "std_error": "error_estandar",
    "t": "t",
    "p_value": "p_valor",
    "ci_lower": "ci_lower",
    "ci_upper": "ci_upper",
    "std_error_hc3": "error_estandar_hc3",
    "t_hc3": "t_hc3",
    "p_value_hc3": "p_valor_hc3",
    "ci_lower_hc3": "ci_lower_hc3",
    "ci_upper_hc3": "ci_upper_hc3",
}
TESTS = {"test": "prueba", "statistic": "estadistico", "p_value": "p_valor", "h0": "H0"}
METRICS = {
    "studentized_residual": "resid_studentized_internal",
    "leverage": "hat_diag",
    "cooks_distance": "cook_d",
}
DIAGNOSIS = {
    "leverage": "apalancamiento",
    "studentized_residual": "residual_estudentizado",
    "cooks_distance": "cook",
    "review": "revisar",
}


def d() -> OLSDiagnostics:
    return OLSDiagnostics(ols_model())


def metrics() -> tuple[pd.DataFrame, ...]:
    return tuple(frame.rename(columns=METRICS) for frame in d().influence_metrics())


def renamed(check: InfluenceCheck) -> tuple[Any, ...]:
    return (
        check.table.rename(columns=DIAGNOSIS),
        check.influential.rename(DIAGNOSIS["cooks_distance"]),
        check.review,
    )


def diagnosis(diag: OLSDiagnostics) -> tuple[Any, ...]:
    check = diag.influence_table(regression())
    influence_plot(check).show()
    return renamed(check)


def full_report() -> tuple[Any, ...]:
    """Everything the legacy report produced, from one report() call."""
    report = d().report(regression())
    assert report.check is not None and report.influence_figure is not None
    report.influence_figure.show()  # the legacy showed it; misato returns it
    return renamed(report.check)


def panels(run: dict[str, Any]) -> dict[str, Any]:
    """One figure of all panels: legacy drew two figures, misato one with two."""
    figures = run["figures"]
    merged = {
        "suptitle": "".join(f["suptitle"] for f in figures),
        "texts": [text for f in figures for text in f["texts"]],
        "axes": [ax for f in figures for ax in f["axes"]],
    }
    return {**run, "figures": [merged]}


CALLS = {
    "coefficients": lambda: d().coefficients().rename(columns=COEFFICIENTS),
    "coefficients_hc3": lambda: (
        d().coefficients(alpha=0.1, hc3=True).rename(columns=COEFFICIENTS)
    ),
    "significant": lambda: d().significant().rename(columns=COEFFICIENTS),
    "goodness_of_fit": lambda: d().goodness_of_fit(),
    "f_test": lambda: d().f_test(),
    "residual_se": lambda: d().residual_standard_error(),
    "residuals_plot": lambda: plots.residuals_vs_fitted(ols_model()),
    "qq_plot": lambda: plots.residual_qq(ols_model()),
    "hypothesis_tests": lambda: d().hypothesis_tests().rename(columns=TESTS),
    "decisions": lambda: d().decisions(),
    "influence_metrics": metrics,
    "influence_diagnosis": lambda: diagnosis(d()),
    "full_report": full_report,
}

#: Legacy printed these instead of returning them; the values are compared,
#: the printed text is not (see DIFFERENCES.md).
NO_RESULT = {"residuals_plot", "qq_plot"}


def test_every_case_is_covered() -> None:
    assert set(CALLS) == case_names(UNIT)


def test_report_text_is_the_legacy_printout() -> None:
    report = OLSDiagnostics(ols_model()).report(regression())
    assert str(report) + "\n" == golden(UNIT, "full_report")["stdout"]


@pytest.mark.parametrize("name", sorted(CALLS))
def test_parity(name: str) -> None:
    keys = (
        ("figures", "shown", "error")
        if name in NO_RESULT
        else ("result", "figures", "shown", "error")
    )
    normalize = panels if name == "full_report" else None
    assert_parity(UNIT, name, CALLS[name], keys=keys, normalize=normalize)
