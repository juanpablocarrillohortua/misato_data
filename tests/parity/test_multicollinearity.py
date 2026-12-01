"""Parity: misato.diagnostics.multicollinearity against vif_resume, and
misato.cache.content_hash against cache.content_hash.
"""

import pandas as pd
import pytest

from misato import cache
from misato.diagnostics import multicollinearity
from tests.parity.cases import df, regression
from tests.parity.check import assert_parity, case_names

LEGACY_VIF = {
    "variable": "Variable",
    "vif": "VIF",
    "dropped": "descartada",
    "high": "alto",
}


def legacy_vif(table: pd.DataFrame) -> pd.DataFrame:
    return table.rename(columns=LEGACY_VIF)


VIF_CALLS = {
    "vif_all": lambda: legacy_vif(multicollinearity.vif(regression(), "y")),
    "vif_subset": lambda: legacy_vif(
        multicollinearity.vif(
            df().dropna(), "price", ["area", "rooms", "stratum", "admin_fee"]
        )
    ),
}

CACHE_CALLS = {
    "content_hash_frame": lambda: cache.content_hash(df()),
    "content_hash_mixed": lambda: cache.content_hash(
        df()["area"], [1, 2.5], {"k": "v"}
    ),
}


def test_every_case_is_covered() -> None:
    assert set(VIF_CALLS) == case_names("multicollinearity")
    assert set(CACHE_CALLS) == case_names("cache")


@pytest.mark.parametrize("name", sorted(VIF_CALLS))
def test_vif_parity(name: str) -> None:
    assert_parity("multicollinearity", name, VIF_CALLS[name])


@pytest.mark.parametrize("name", sorted(CACHE_CALLS))
def test_cache_parity(name: str) -> None:
    assert_parity("cache", name, CACHE_CALLS[name])
