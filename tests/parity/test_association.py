"""Parity: misato.stats.association against cat_cat_dep, cat_num_dep and
target_against_features. Columns and kind labels are mapped back to the
legacy names explicitly; the Spanish text values must match as they are.
"""

import pandas as pd
import pytest

from misato.stats import association
from tests.parity.cases import df
from tests.parity.check import assert_parity, case_names

UNIT = "association"

CAT_CAT = {
    "target": "var_base",
    "feature": "var_categorica",
    "table": "tabla",
    "n": "n",
    "test": "prueba",
    "statistic": "estadistico",
    "dof": "gl",
    "p_value": "p_valor",
    "cramers_v": "v_cramer",
    "min_expected": "frec_esperada_min",
    "pct_expected_below_5": "pct_celdas_esp_menor_5",
    "frequency_assumption": "supuesto_frecuencias",
    "independence_assumption": "supuesto_independencia",
    "assumption_detail": "detalle_supuestos",
    "decision": "decision",
    "conclusion": "conclusion",
    "post_hoc": "post_hoc",
}
NUM_CAT = {
    "target": "var_numerica",
    "feature": "var_categorica",
    "n_groups": "n_grupos",
    "test": "prueba",
    "statistic": "estadistico",
    "p_value": "p_valor",
    "normality": "normalidad",
    "homoscedasticity": "homocedasticidad",
    "decision": "decision",
    "conclusion": "conclusion",
    "post_hoc": "post_hoc",
}
AGAINST = {
    "feature": "feature",
    "feature_kind": "tipo_feature",
    "target": "target",
    "target_kind": "tipo_target",
    "n": "n",
    "n_groups": "n_grupos",
    "test": "prueba",
    "statistic": "estadistico",
    "p_value": "p_valor",
    "normality": "normalidad",
    "homoscedasticity": "homocedasticidad",
    "assumption_ok": "supuesto_ok",
    "cramers_v": "cramer_v",
    "decision": "decision",
    "conclusion": "conclusion",
    "post_hoc": "post_hoc",
}
LEGACY_KINDS = {
    "categorical": "categorica",
    "discrete": "discreta",
    "continuous": "continua",
}


def legacy(table: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    out = table.rename(columns=columns)
    for kind in ("tipo_feature", "tipo_target"):
        if kind in out:
            out[kind] = out[kind].map(LEGACY_KINDS)
    return out


CALLS = {
    "cat_cat": lambda: legacy(
        association.categorical(
            df(), "property_type", ["stratum", "has_parking", "is_popular", "rooms"]
        ),
        CAT_CAT,
    ),
    "cat_cat_alpha": lambda: legacy(
        association.categorical(
            df(), "is_popular", ["has_parking", "stratum"], alpha=0.01
        ),
        CAT_CAT,
    ),
    "num_cat": lambda: legacy(
        association.numeric_by_category(
            df(), "area", ["property_type", "stratum", "has_parking"]
        ),
        NUM_CAT,
    ),
    "num_cat_nmin": lambda: legacy(
        association.numeric_by_category(
            df(), "price", ["property_type", "rooms"], n_min=30
        ),
        NUM_CAT,
    ),
    "target_binary": lambda: legacy(
        association.against_target(
            df(),
            "is_popular",
            ["area", "rooms", "stratum", "property_type", "has_parking"],
        ),
        AGAINST,
    ),
    "target_numeric": lambda: legacy(
        association.against_target(
            df(), "price", ["property_type", "stratum", "area", "has_parking"]
        ),
        AGAINST,
    ),
    "target_categorical_types": lambda: legacy(
        association.against_target(
            df(),
            "property_type",
            ["area", "rooms", "has_parking"],
            kinds={"rooms": "categorical"},
            max_categories=5,
        ),
        AGAINST,
    ),
}


def test_every_case_is_covered() -> None:
    assert set(CALLS) == case_names(UNIT)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_parity(name: str) -> None:
    assert_parity(UNIT, name, CALLS[name])
