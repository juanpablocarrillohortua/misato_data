"""Parity: misato.stats.normality + plots.distribution.normality_report against
triple_plot.normality_report (one legacy call returned both numbers and figure).
"""

from typing import Any

import pytest

from misato.plots import distribution
from misato.stats import normality
from tests.parity.cases import df
from tests.parity.check import assert_parity, case_names

UNIT = "normality"

#: Arguments that only change the drawing, not the statistics.
PLOT_ONLY = {"kde", "max_qq_points", "max_fliers", "kde_max_n", "random_state"}


def both(col: str, **kw: Any) -> dict[str, Any]:
    """The legacy result: statistics dict plus the figure, from the two new calls."""
    stats_kw = {k: v for k, v in kw.items() if k not in PLOT_ONLY}
    report = normality.analyze(df(), col, **stats_kw).to_dict()
    return {**report, "fig": distribution.normality_report(df(), col, **kw)}


CALLS = {
    "identity_auto": lambda: both("area"),
    "log_scale": lambda: both("price", log_scale=True),
    "log_transform_shift": lambda: both("price", log_transformation=True),
    "log_transform_signed": lambda: both(
        "price", log_transformation=True, neg_strategy="signed"
    ),
    "log_transform_drop": lambda: both(
        "price", log_transformation=True, neg_strategy="drop"
    ),
    "shapiro": lambda: both("area", test="shapiro", kde=False),
    "dagostino": lambda: both("area", test="dagostino"),
    "ks": lambda: both("admin_fee", test="ks", alpha=0.01),
    "ties": lambda: both("rooms"),
    "subsampled": lambda: both(
        "area", max_qq_points=50, max_fliers=5, kde_max_n=100, random_state=3
    ),
}


def test_every_case_is_covered() -> None:
    assert set(CALLS) == case_names(UNIT)


#: Normality statistics come from scipy's test implementations, which are not
#: bit-stable across scipy versions (Shapiro-Wilk differs at ~1e-9 between
#: scipy 1.17 and 1.18); 1e-6 still catches any real change.
STATISTIC_RTOL = 1e-6


@pytest.mark.parametrize("name", sorted(CALLS))
def test_parity(name: str) -> None:
    # The legacy closed its figure; the open-figure list is not comparable.
    assert_parity(
        UNIT, name, CALLS[name], keys=("result", "shown", "error"), rtol=STATISTIC_RTOL
    )
