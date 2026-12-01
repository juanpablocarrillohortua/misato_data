"""Parity: misato.stats.correlation / relevance + plots.correlation against
fancy_corr_matrix, corr_vector and mutual_inf_plot.
"""

from typing import Any

import pandas as pd
import pytest

from misato.plots import correlation as plots
from misato.stats import correlation, relevance
from tests.parity.cases import df
from tests.parity.check import assert_parity, case_names

UNIT = "correlation"
NUM = ["price", "area", "rooms", "stratum", "admin_fee"]

LEGACY_SCORE_COLUMNS = {
    "correlation": "correlacion",
    "mutual_information": "info_mutua",
    "correlation_scaled": "corr_scaled",
    "mi_scaled": "mi_scaled",
    "score": "score",
}


def legacy_score(score: pd.DataFrame) -> pd.DataFrame:
    return score.rename(columns=LEGACY_SCORE_COLUMNS)


def relevance_analysis() -> pd.DataFrame:
    score = relevance.relevance(
        df().dropna(), "is_popular", ["area", "rooms", "stratum"], weights=(0.3, 0.7)
    )
    plots.relevance(score)
    return legacy_score(score)


#: case -> (call, keys compared). The legacy chart functions returned
#: ``(fig, ax)``; misato returns the Axes, so only the figure is compared.
FIGURE_ONLY = ("figures", "shown", "error")
ALL = ("result", "figures", "shown", "error")

CALLS: dict[str, tuple[Any, tuple[str, ...]]] = {
    "matrix_pearson": (lambda: plots.corr_matrix(df()), ALL),
    "matrix_spearman_cols": (
        lambda: plots.corr_matrix(
            df(), NUM, method="spearman", decimals=3, title="Spearman"
        ),
        ALL,
    ),
    "matrix_kendall": (lambda: plots.corr_matrix(df(), NUM, method="kendall"), ALL),
    "matrix_cov": (
        lambda: plots.corr_matrix(df(), ["area", "rooms"], method="cov"),
        ALL,
    ),
    "target_vector": (
        lambda: plots.target_correlation(df(), "is_popular", NUM),
        FIGURE_ONLY,
    ),
    "target_vector_titles": (
        lambda: plots.target_correlation(
            df(), "price", ["area", "rooms"], title="T", subtitle="S"
        ),
        FIGURE_ONLY,
    ),
    "mutual_information": (
        lambda: relevance.mutual_information(
            df().dropna(), "is_popular", ["area", "rooms", "stratum"]
        ).rename("info_mutua"),
        ALL,
    ),
    "mutual_information_discrete": (
        lambda: relevance.mutual_information(
            df().dropna(), "is_popular", ["rooms", "stratum"], discrete=True
        ).rename("info_mutua"),
        ALL,
    ),
    "target_correlation": (
        lambda: correlation.with_target(
            df(),
            "is_popular",
            ["area", "rooms", "stratum"],
            method="spearman",
            complete_cases=True,
        ).rename("correlacion"),
        ALL,
    ),
    "relevance_score": (
        lambda: legacy_score(
            relevance.relevance(
                df().dropna(), "is_popular", ["area", "rooms", "stratum", "admin_fee"]
            )
        ),
        ALL,
    ),
    "relevance_plot": (
        lambda: plots.relevance(
            relevance.relevance(
                df().dropna(), "is_popular", ["area", "rooms", "stratum"]
            ),
            top_n=2,
        ),
        FIGURE_ONLY,
    ),
    "relevance_analysis": (relevance_analysis, ALL),
}


def test_every_case_is_covered() -> None:
    assert set(CALLS) == case_names(UNIT)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_parity(name: str) -> None:
    call, keys = CALLS[name]
    assert_parity(UNIT, name, call, keys=keys)
