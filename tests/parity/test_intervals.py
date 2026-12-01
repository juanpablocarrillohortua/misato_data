"""Parity: misato.stats.intervals + plots.intervals against cred_intervals."""

from typing import Any

import pandas as pd
import pytest

from misato.plots import intervals as plots
from misato.stats import intervals
from tests.parity.cases import DISTRIBUTIONS
from tests.parity.check import assert_parity, case_names
from tests.parity.fingerprint import RTOL

UNIT = "intervals"

LEGACY_COLUMNS = {
    "source": "fuente",
    "kind": "tipo",
    "level": "nivel",
    "lower": "limite_inferior",
    "upper": "limite_superior",
    "width": "ancho",
}
LEGACY_VALUES = {
    "source": {"exact": "Exacto", "mcmc": "MCMC"},
    "kind": {"equal_tail": "Colas Iguales", "hpdi": "HPDI"},
}


def legacy_table(table: pd.DataFrame) -> pd.DataFrame:
    """The new table in the legacy's Spanish column names and labels."""
    out = table.copy()
    for column, mapping in LEGACY_VALUES.items():
        out[column] = out[column].map(mapping)
    return out.rename(columns=LEGACY_COLUMNS)


def _scalar_calls() -> dict[str, Any]:
    calls: dict[str, Any] = {}
    for key, dist in DISTRIBUTIONS.items():
        calls[f"{key}_exact_equal"] = lambda d=dist: intervals.equal_tail(d())
        calls[f"{key}_exact_hpdi"] = lambda d=dist: intervals.hpdi(d(), 0.9)
        calls[f"{key}_mcmc_equal"] = lambda d=dist: intervals.equal_tail_mcmc(
            d(), n_sim=20_000
        )
        calls[f"{key}_mcmc_hpdi"] = lambda d=dist: intervals.hpdi_mcmc(
            d(), 0.8, n_sim=20_000, random_state=7
        )
    return calls


def _table_plot() -> dict[str, Any]:
    beta = DISTRIBUTIONS["beta"]
    table = intervals.credible_intervals(beta(), 0.9, n_sim=20_000)
    fig = plots.credible_intervals(beta(), 0.9, n_sim=20_000, title="Beta")
    return {"frame": legacy_table(table), "attrs": {"fig": fig}}


CALLS = {
    **_scalar_calls(),
    "table": lambda: legacy_table(
        intervals.credible_intervals(DISTRIBUTIONS["gamma"](), n_sim=20_000)
    ),
    "table_plot": _table_plot,
}


def test_every_case_is_covered() -> None:
    assert set(CALLS) == case_names(UNIT)


#: The exact HPDI minimises its width with L-BFGS-B, whose default ftol
#: (~2.2e-9) fixes the bound only to about sqrt(ftol) ~ 5e-5 relative, so the
#: last digits depend on the platform's floating point.
OPTIMIZER_RTOL = 1e-4


@pytest.mark.parametrize("name", sorted(CALLS))
def test_parity(name: str) -> None:
    # The legacy closed its figure; it is compared inside the result.
    rtol = OPTIMIZER_RTOL if name.endswith("_exact_hpdi") else RTOL
    assert_parity(UNIT, name, CALLS[name], keys=("result", "shown", "error"), rtol=rtol)
