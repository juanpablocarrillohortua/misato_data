"""Behaviour of the OLS diagnostics, as a user would call them."""

import sys

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from misato import config
from misato.config.theme import THEME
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


def test_report_draws_residuals_qq_and_influence_charts() -> None:
    data = outlier_data()
    report = OLSDiagnostics(smf.ols("y ~ x", data=data).fit()).report(data)
    assert report.residuals_ax is not None and report.qq_ax is not None
    assert report.residuals_ax.get_title() == "Residuales frente a valores ajustados"
    assert len(report.residuals_ax.collections[0].get_offsets()) == 100
    assert report.qq_ax.get_title() == "Gráfico Q-Q de los residuales"
    assert len(report.qq_ax.lines) == 2  # sample quantiles and the 45° line
    assert len(report.qq_ax.lines[0].get_xdata()) == 100
    assert report.qq_ax.figure is report.residuals_ax.figure
    assert report.influence_figure is not None
    assert len(report.influence_figure.data) >= 1


def test_report_without_data_draws_no_influence_chart() -> None:
    report = OLSDiagnostics(fit(False)).report()
    assert report.qq_ax is not None and report.influence_figure is None


def test_report_with_plot_false_holds_values_only() -> None:
    data = outlier_data()
    report = OLSDiagnostics(smf.ols("y ~ x", data=data).fit()).report(data, plot=False)
    assert (report.residuals_ax, report.qq_ax, report.influence_figure) == (
        None,
        None,
        None,
    )
    assert report.check is not None


def test_report_influence_chart_needs_the_interactive_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = outlier_data()
    diag = OLSDiagnostics(smf.ols("y ~ x", data=data).fit())
    for name in list(sys.modules):
        if name == "plotly" or name.startswith("plotly."):
            monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "plotly", None)
    with pytest.raises(ImportError, match=r"misato\[interactive\]"):
        diag.report(data)
    assert diag.report(data, plot=False).check is not None


def test_the_constructor_needs_a_fitted_model() -> None:
    with pytest.raises(TypeError, match="fitted"):
        OLSDiagnostics("not a model")


# ------------------------------------------------ edges (mutation survivors)
def with_noise_term(seed: int = 4) -> object:
    rng = np.random.default_rng(seed)
    x, z = rng.normal(size=200), rng.normal(size=200)
    data = pd.DataFrame({"x": x, "z": z, "y": 1 + 2 * x + rng.normal(size=200)})
    return smf.ols("y ~ x + z", data=data).fit()


def test_significant_drops_terms_at_or_above_alpha() -> None:
    diag = OLSDiagnostics(with_noise_term())
    p_z = diag.coefficients().loc["z", "p_value"]
    assert p_z > 0.05 and "z" not in diag.significant().index
    assert "z" not in diag.significant(alpha=p_z).index  # alpha is a strict bound
    assert "z" not in diag.report(alpha=p_z, plot=False).significant.index


def test_a_p_value_equal_to_alpha_is_not_rejected() -> None:
    diag = OLSDiagnostics(fit(True))
    tests = diag.hypothesis_tests().set_index("test")
    p_bp = float(tests.loc["Breusch-Pagan", "p_value"])
    assert "no se rechaza" in diag.decisions(alpha=p_bp)[1]


def test_decisions_state_alpha_as_a_percentage() -> None:
    assert " al 90 %" in OLSDiagnostics(fit(False)).decisions(alpha=0.9)[0]


@pytest.mark.parametrize("attribute", ["params", "get_influence"])
def test_the_constructor_needs_both_model_attributes(attribute: str) -> None:
    partial = type("Partial", (), {attribute: None})()
    with pytest.raises(TypeError, match="fitted"):
        OLSDiagnostics(partial)


def test_review_flags_an_influential_high_leverage_point_with_a_small_residual() -> (
    None
):
    rng = np.random.default_rng(5)
    data = pd.DataFrame({"x": rng.normal(size=100)})
    data["y"] = data["x"] + rng.normal(scale=0.1, size=100)
    data.loc[0, ["x", "y"]] = [8.0, 8.15]
    check = OLSDiagnostics(smf.ols("y ~ x", data=data).fit()).influence_table(data)
    row = check.table.iloc[0]
    assert abs(row["studentized_residual"]) <= 2
    assert check.influential.iloc[0] and row["leverage"] > check.leverage_limit
    assert check.review.iloc[0]


def test_alpha_hc3_and_ax_are_keyword_only() -> None:
    model = fit(False)
    with pytest.raises(TypeError):
        OLSDiagnostics(model).report(None, 0.1)  # type: ignore[misc]
    with pytest.raises(TypeError):
        plots.residual_qq(model, None)  # type: ignore[misc]


def test_ols_report_chart_size_defaults_to_the_theme() -> None:
    model = fit(False)
    default = plots.ols_report(model)[0].figure.get_size_inches()
    assert tuple(default) == THEME.ols_report_figsize
    custom = plots.ols_report(model, figsize=(6.0, 3.0))[0].figure.get_size_inches()
    assert tuple(custom) == (6.0, 3.0)


def test_qq_plot_compares_standardised_residuals() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 400)
    data = pd.DataFrame({"x": x, "y": x + rng.normal(scale=5, size=400)})
    model = smf.ols("y ~ x", data=data).fit()
    for ax in (plots.residual_qq(model), plots.ols_report(model)[1]):
        assert abs(np.std(ax.lines[0].get_ydata()) - 1) < 0.05
