"""Behaviour of the OLS diagnostics, as a user would call them."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from misato import config
from misato.diagnostics.regression import OLSDiagnostics
from misato.plots import diagnostics as plots


def fit(heteroscedastic: bool, seed: int = 0) -> object:
    rng = np.random.default_rng(seed)
    x = rng.uniform(1, 10, 400)
    noise = rng.normal(scale=x if heteroscedastic else 1.0, size=x.size)
    return smf.ols("y ~ x", data=pd.DataFrame({"x": x, "y": 3 + 2 * x + noise})).fit()


def test_coefficients_recover_the_true_slope() -> None:
    table = OLSDiagnostics(fit(False)).coefficients()
    assert abs(table.loc["x", "coefficient"] - 2) < 0.1
    assert table.loc["x", "ci_lower"] < 2 < table.loc["x", "ci_upper"]


def test_hc3_adds_robust_columns() -> None:
    table = OLSDiagnostics(fit(True)).coefficients(hc3=True)
    assert {"std_error_hc3", "p_value_hc3"} <= set(table.columns)


def test_significant_keeps_only_rows_below_alpha() -> None:
    table = OLSDiagnostics(fit(False)).significant(alpha=0.05)
    assert (table["p_value"] < 0.05).all() and "x" in table.index


def test_breusch_pagan_detects_injected_heteroscedasticity() -> None:
    def bp(model: object) -> float:
        tests = OLSDiagnostics(model).hypothesis_tests().set_index("test")
        return float(tests.loc["Breusch-Pagan", "p_value"])

    assert bp(fit(True)) < 0.01 < bp(fit(False, seed=3))


def test_decisions_name_each_test_and_follow_the_locale() -> None:
    lines = OLSDiagnostics(fit(True)).decisions()
    assert lines[1].startswith("Breusch-Pagan: se rechaza H0 al 5 %")
    assert lines[3].startswith("Durbin-Watson")
    with config.option_context(locale="en"):
        lines = OLSDiagnostics(fit(True)).decisions()
    assert lines[1].startswith("Breusch-Pagan: H0 rejected at 5 %")


def test_influence_flags_an_injected_outlier() -> None:
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"x": rng.normal(size=100)})
    data["y"] = data["x"] + rng.normal(scale=0.1, size=100)
    data.loc[0, "y"] = 30.0
    model = smf.ols("y ~ x", data=data).fit()
    check = OLSDiagnostics(model).influence_table(data)
    assert check.review.iloc[0] and check.influential.iloc[0]
    assert {"leverage", "studentized_residual", "cooks_distance"} <= set(check.table)


def test_residual_plots_return_labelled_axes() -> None:
    model = fit(False)
    ax = plots.residuals_vs_fitted(model)
    assert ax.get_xlabel() == "Valores ajustados"
    assert len(ax.collections[0].get_offsets()) == 400
    assert plots.residual_qq(model).get_title() == "Gráfico Q-Q de los residuales"


def test_the_constructor_needs_a_fitted_model() -> None:
    with pytest.raises(TypeError, match="fitted"):
        OLSDiagnostics("not a model")
