"""Diagnostics of a fitted statsmodels OLS model.

Layer: computation. Returns tables and values; the residual charts live in
:mod:`misato.plots.diagnostics` and the influence chart in
:mod:`misato.interactive.influence`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from misato._core.i18n import t
from misato.config.defaults import (
    ALPHA,
    COOK_FACTOR,
    LEVERAGE_FACTOR,
    STUDENTIZED_LIMIT,
)

#: Test name -> locale keys of its (rejected, not rejected) reading.
_READINGS = {
    "Jarque-Bera": ("regression.jb_rejected", "regression.jb_not_rejected"),
    "Breusch-Pagan": ("regression.bp_rejected", "regression.bp_not_rejected"),
    "Ramsey RESET": ("regression.reset_rejected", "regression.reset_not_rejected"),
}


def _significant(table: pd.DataFrame, alpha: float, hc3: bool) -> pd.DataFrame:
    """Coefficient rows whose p-value (HC3 when ``hc3``) is below ``alpha``."""
    return table[table["p_value_hc3" if hc3 else "p_value"] < alpha]


def _decision_lines(tests: pd.DataFrame, alpha: float) -> list[str]:
    """One sentence per row of :meth:`OLSDiagnostics.hypothesis_tests`."""
    return [
        _decision_line(name, statistic, p, alpha)
        for name, statistic, p in tests[["test", "statistic", "p_value"]].itertuples(
            index=False
        )
    ]


def _decision_line(name: str, statistic: float, p: float, alpha: float) -> str:
    """The decision on one test; without a p-value, its heuristic reading."""
    if pd.isna(p):
        return t("regression.durbin_watson", name=name, value=statistic)
    rejected, not_rejected = _READINGS[name]
    key, text = (
        ("regression.rejected", rejected)
        if p < alpha
        else ("regression.not_rejected", not_rejected)
    )
    return t(key, name=name, pct=100 * alpha, text=t(text))


class InfluenceMetrics(NamedTuple):
    """Influence measures of every observation and the flagged subsets."""

    table: pd.DataFrame
    outliers_y: pd.DataFrame
    high_leverage: pd.DataFrame
    influential: pd.DataFrame


class InfluenceCheck(NamedTuple):
    """The data with influence measures appended, and which rows to review."""

    table: pd.DataFrame
    influential: pd.Series
    review: pd.Series
    leverage_limit: float


@dataclass(frozen=True)
class OLSReport:
    """Every diagnostic of a fitted OLS model, computed once.

    Built by :meth:`OLSDiagnostics.report`. ``str(report)`` is the summary
    text in the current locale. With ``plot=True`` the report also holds its
    charts: :func:`misato.plots.diagnostics.ols_report` (residuals and their
    Q-Q plot) and :func:`misato.interactive.influence.influence_plot`.
    """

    alpha: float
    hc3: bool
    coefficients: pd.DataFrame
    r_squared: float
    adj_r_squared: float
    f_statistic: float
    f_p_value: float
    residual_standard_error: float
    tests: pd.DataFrame
    influence: InfluenceMetrics
    leverage_limit: float
    cook_limit: float
    check: InfluenceCheck | None
    #: Residuals against fitted values (matplotlib Axes); ``None`` when not drawn.
    residuals_ax: Any = None
    #: Q-Q plot of the residuals against the normal, 45° line (same figure).
    qq_ax: Any = None
    #: Plotly influence chart of ``check``; drawn only when ``df`` was given.
    influence_figure: Any = None

    @property
    def significant(self) -> pd.DataFrame:
        """Terms with p-value (HC3 when ``hc3``) below ``alpha``."""
        return _significant(self.coefficients, self.alpha, self.hc3)

    def decisions(self) -> list[str]:
        """One sentence per test stating the decision at ``alpha``."""
        return _decision_lines(self.tests, self.alpha)

    def lines(self) -> list[str]:
        """The summary: fit, F test, RSE, decisions and influence counts."""
        influence = self.influence
        return [
            t("regression.r_squared", value=self.r_squared),
            t("regression.adj_r_squared", value=self.adj_r_squared),
            t("regression.f_statistic", value=self.f_statistic),
            t("regression.f_p_value", value=self.f_p_value),
            t("regression.rse", value=self.residual_standard_error),
            *self.decisions(),
            t(
                "regression.outliers_y",
                limit=STUDENTIZED_LIMIT,
                count=len(influence.outliers_y),
            ),
            t(
                "regression.high_leverage",
                limit=self.leverage_limit,
                count=len(influence.high_leverage),
            ),
            t(
                "regression.influential",
                limit=self.cook_limit,
                count=len(influence.influential),
            ),
        ]

    def __str__(self) -> str:
        return "\n".join(self.lines())


def _charts(model: Any, check: InfluenceCheck | None) -> tuple[Any, Any, Any]:
    """``(residuals_ax, qq_ax, influence_figure)`` of an OLS report.

    The lazy bridge to rendering (CLAUDE.md rule 2): imported here, never at
    module level. The optional plotly chart comes first, so a missing extra
    fails before any figure is opened.
    """
    figure = None
    if check is not None:
        from misato.interactive.influence import influence_plot

        figure = influence_plot(check)
    from misato.plots.diagnostics import ols_report

    residuals_ax, qq_ax = ols_report(model)
    return residuals_ax, qq_ax, figure


class OLSDiagnostics:
    """Diagnostics of a fitted OLS model (``sm.OLS(...).fit()`` result)."""

    def __init__(self, model: Any) -> None:
        if not hasattr(model, "get_influence") or not hasattr(model, "params"):
            raise TypeError("model must be a fitted statsmodels OLS result")
        self.model = model

    # ----------------------------------------------------- coefficients
    def coefficients(
        self, alpha: float | None = None, hc3: bool = False
    ) -> pd.DataFrame:
        """Estimate, standard error, t, p-value and confidence interval per term.

        ``hc3=True`` adds heteroscedasticity-robust (HC3) counterparts.
        """
        alpha = ALPHA if alpha is None else alpha
        m = self.model
        ci = m.conf_int(alpha=alpha)
        table = pd.DataFrame(
            {
                "coefficient": m.params,
                "std_error": m.bse,
                "t": m.tvalues,
                "p_value": m.pvalues,
                "ci_lower": ci[0],
                "ci_upper": ci[1],
            }
        )
        if hc3:
            index = m.params.index
            robust = m.get_robustcov_results(cov_type="HC3")
            ci_hc3 = pd.DataFrame(robust.conf_int(alpha=alpha), index=index)
            table["std_error_hc3"] = pd.Series(robust.bse, index=index)
            table["t_hc3"] = pd.Series(robust.tvalues, index=index)
            table["p_value_hc3"] = pd.Series(robust.pvalues, index=index)
            table["ci_lower_hc3"] = ci_hc3[0]
            table["ci_upper_hc3"] = ci_hc3[1]
        return table

    def significant(
        self, alpha: float | None = None, hc3: bool = False
    ) -> pd.DataFrame:
        """Terms with p-value below ``alpha`` (the HC3 p-value when ``hc3``)."""
        alpha = ALPHA if alpha is None else alpha
        return _significant(self.coefficients(alpha=alpha, hc3=hc3), alpha, hc3)

    # ------------------------------------------------------------- fit
    def goodness_of_fit(self) -> tuple[float, float]:
        """``(R², adjusted R²)``."""
        return self.model.rsquared, self.model.rsquared_adj

    def f_test(self) -> tuple[float, float]:
        """Global F statistic and its p-value."""
        return self.model.fvalue, self.model.f_pvalue

    def residual_standard_error(self) -> float:
        """Square root of the residual mean square."""
        return float(np.sqrt(self.model.mse_resid))

    # ----------------------------------------------------------- tests
    def hypothesis_tests(self) -> pd.DataFrame:
        """Jarque-Bera, Breusch-Pagan, Ramsey RESET and Durbin-Watson.

        Durbin-Watson has no p-value: it is read heuristically (about 2).
        """
        resid = self.model.resid
        jb_stat, jb_p, _, _ = jarque_bera(resid)
        bp_lm, bp_p, _, _ = het_breuschpagan(resid, self.model.model.exog)
        reset = linear_reset(self.model, power=2, use_f=True)
        return pd.DataFrame(
            {
                "test": [
                    "Jarque-Bera",
                    "Breusch-Pagan",
                    "Ramsey RESET",
                    "Durbin-Watson",
                ],
                "statistic": [
                    jb_stat,
                    bp_lm,
                    float(reset.fvalue),
                    durbin_watson(resid),
                ],
                "p_value": [jb_p, bp_p, float(reset.pvalue), np.nan],
                "h0": [
                    t("regression.h0_normality"),
                    t("regression.h0_homoscedasticity"),
                    t("regression.h0_specification"),
                    t("regression.h0_autocorrelation"),
                ],
            }
        )

    def decisions(self, alpha: float | None = None) -> list[str]:
        """One sentence per test stating the decision at ``alpha`` and its reading."""
        alpha = ALPHA if alpha is None else alpha
        return _decision_lines(self.hypothesis_tests(), alpha)

    # ------------------------------------------------------- influence
    def _influence(self) -> pd.DataFrame:
        influence = self.model.get_influence()
        return pd.DataFrame(
            {
                "studentized_residual": influence.resid_studentized_internal,
                "leverage": influence.hat_matrix_diag,
                "cooks_distance": influence.cooks_distance[0],
            }
        )

    def _limits(self) -> tuple[float, float]:
        """``(leverage limit, Cook limit)``: ``2k/n`` and ``4/n``."""
        n, k = len(self.model.model.endog), len(self.model.params)
        return LEVERAGE_FACTOR * (k / n), COOK_FACTOR / n

    def influence_metrics(self) -> InfluenceMetrics:
        """Studentized residuals, leverage and Cook's distance, with flagged rows."""
        table = self._influence()
        leverage_limit, cook_limit = self._limits()
        return InfluenceMetrics(
            table,
            table[np.abs(table["studentized_residual"]) > STUDENTIZED_LIMIT],
            table[table["leverage"] > leverage_limit],
            table[table["cooks_distance"] > cook_limit],
        )

    def influence_table(self, df: pd.DataFrame) -> InfluenceCheck:
        """``df`` with the influence measures and a ``review`` flag appended.

        Adds ``leverage``, ``studentized_residual`` and ``cooks_distance``;
        ``review`` marks rows beyond any of the three limits.
        """
        measures = self._influence()
        leverage_limit, cook_limit = self._limits()
        table = df.copy()
        for column in ("leverage", "studentized_residual", "cooks_distance"):
            table[column] = measures[column].to_numpy()
        influential = table["cooks_distance"] > cook_limit
        review = (
            influential
            | (table["leverage"] > leverage_limit)
            | (table["studentized_residual"].abs() > STUDENTIZED_LIMIT)
        )
        table["review"] = review
        return InfluenceCheck(table, influential, review, leverage_limit)

    # ----------------------------------------------------------- report
    def report(
        self,
        df: pd.DataFrame | None = None,
        *,
        alpha: float | None = None,
        hc3: bool = False,
        plot: bool = True,
    ) -> OLSReport:
        """Every diagnostic at once; ``df`` (the fitted rows) adds the influence check.

        ``str(result)`` is the summary text in the current locale. With
        ``plot=True`` the result also holds the residual chart, the residual
        Q-Q plot and, when ``df`` is given, the influence chart (which needs
        the ``interactive`` extra). ``plot=False`` computes values only.
        """
        alpha = ALPHA if alpha is None else alpha
        r_squared, adj_r_squared = self.goodness_of_fit()
        f_statistic, f_p_value = self.f_test()
        leverage_limit, cook_limit = self._limits()
        check = None if df is None else self.influence_table(df)
        residuals_ax, qq_ax, figure = (
            _charts(self.model, check) if plot else (None, None, None)
        )
        return OLSReport(
            alpha=alpha,
            hc3=hc3,
            coefficients=self.coefficients(alpha=alpha, hc3=hc3),
            r_squared=r_squared,
            adj_r_squared=adj_r_squared,
            f_statistic=f_statistic,
            f_p_value=f_p_value,
            residual_standard_error=self.residual_standard_error(),
            tests=self.hypothesis_tests(),
            influence=self.influence_metrics(),
            leverage_limit=leverage_limit,
            cook_limit=cook_limit,
            check=check,
            residuals_ax=residuals_ax,
            qq_ax=qq_ax,
            influence_figure=figure,
        )
