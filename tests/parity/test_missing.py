"""Parity: misato.plots.missing against missing_data_plot."""

from misato.plots import missing
from tests.parity.cases import df
from tests.parity.check import assert_parity, case_names


def test_every_case_is_covered() -> None:
    assert case_names("missing") == {"matrix"}


def test_parity() -> None:
    # The legacy returned None after show(); the figure is compared.
    assert_parity(
        "missing",
        "matrix",
        lambda: missing.missing_matrix(df()),
        keys=("figures", "shown", "error"),
    )
