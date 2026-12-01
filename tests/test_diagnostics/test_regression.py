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


def outlier_data() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"x": rng.normal(size=100)})
    data["y"] = data["x"] + rng.normal(scale=0.1, size=100)
    data.loc[0, "y"] = 30.0
    return data


def test_report_holds_every_diagnostic_of_the_separate_calls() -> None:
    model = fit(True)
    diag = OLSDiagnostics(model)
    report = diag.report(alpha=0.1)
    pd.testing.assert_frame_equal(report.coefficients, diag.coefficients(alpha=0.1))
    pd.testing.assert_frame_equal(report.significant, diag.significant(alpha=0.1))
    pd.testing.assert_frame_equal(report.tests, diag.hypothesis_tests())
    assert (report.r_squared, report.adj_r_squared) == diag.goodness_of_fit()
    assert (report.f_statistic, report.f_p_value) == diag.f_test()
    assert report.residual_standard_error == diag.residual_standard_error()
    assert report.decisions() == diag.decisions(alpha=0.1)
    assert report.alpha == 0.1 and report.check is None


def test_report_significant_filters_on_the_robust_p_value_with_hc3() -> None:
    report = OLSDiagnostics(fit(True)).report(hc3=True)
    assert "p_value_hc3" in report.coefficients
    expected = report.coefficients[report.coefficients["p_value_hc3"] < 0.05]
    pd.testing.assert_frame_equal(report.significant, expected)


def test_report_with_data_flags_and_counts_an_injected_outlier() -> None:
    data = outlier_data()
    report = OLSDiagnostics(smf.ols("y ~ x", data=data).fit()).report(data)
    assert report.check is not None and report.check.review.iloc[0]
    assert 0 in report.influence.influential.index
    lines = report.lines()
    assert lines[-1] == (
        "Observaciones influyentes (Cook D > 0.040): "
        f"{len(report.influence.influential)}"
    )
    assert report.leverage_limit == 2 * 2 / 100 and report.cook_limit == 4 / 100


def test_report_is_frozen() -> None:
    report = OLSDiagnostics(fit(False)).report()
    with pytest.raises(AttributeError):
        report.alpha = 0.1  # type: ignore[misc]


def test_report_text_follows_the_locale_when_rendered() -> None:
    report = OLSDiagnostics(fit(False)).report()
    assert str(report).splitlines()[1].startswith("R**2 ajustado: ")
    with config.option_context(locale="en"):
        lines = str(report).splitlines()
    assert lines[1].startswith("Adjusted R**2: ")
    assert lines[5].startswith("Jarque-Bera: H0")
    assert len(lines) == 12


def test_ols_report_chart_draws_both_residual_panels_on_one_figure() -> None:
    model = fit(False)
    axes = plots.ols_report(model)
    assert len(axes) == 2 and axes[0].figure is axes[1].figure
    assert [ax.get_title() for ax in axes] == [
        "Residuales frente a valores ajustados",
        "Gráfico Q-Q de los residuales",
    ]
    assert len(axes[0].collections[0].get_offsets()) == 400
    assert len(axes[1].lines[0].get_xdata()) == 400


def test_the_constructor_needs_a_fitted_model() -> None:
    with pytest.raises(TypeError, match="fitted"):
        OLSDiagnostics("not a model")
