"""Parity: misato.plots.comparison against bivaraite_boxplot."""

import copy
from typing import Any

import numpy as np
import pytest
from matplotlib import cbook

from misato.config.defaults import WHISKER_IQR
from misato.plots import comparison
from tests.parity.cases import df
from tests.parity.check import Normalizer, assert_parity, case_names

UNIT = "comparison"


def outlier_values(run: dict[str, Any]) -> dict[str, Any]:
    """Reduce the dots to the sorted values beyond their own box's whiskers.

    Legacy drew every value with unseeded jitter, misato only the outliers;
    both reduce to the same list. Boxes, whiskers and labels stay exact.
    """
    data = df()

    def whiskers(label: str) -> tuple[float, float]:
        group = data.loc[data["property_type"].astype(str) == label, "area"]
        stats = cbook.boxplot_stats(group.dropna().to_numpy(), whis=WHISKER_IQR)[0]
        return stats["whislo"], stats["whishi"]

    out = copy.deepcopy(run)
    for fig in out["figures"]:
        for ax in fig["axes"]:
            labels, kept = ax["xticklabels"], []
            for coll in ax["collections"]:
                for spot, value in np.asarray(coll.get("offsets", [])).reshape(-1, 2):
                    low, high = whiskers(labels[round(spot)])
                    if not low <= value <= high:
                        kept.append(float(value))
            ax["collections"] = sorted(kept)
    return out


def text_only(run: dict[str, Any]) -> dict[str, Any]:
    """Keep titles, axis labels and legend; drop the geometry and ticks.

    With a numeric ``by`` legacy never passed ``orient`` to seaborn, which
    then drew one vertical box per *price*; misato draws the eight
    horizontal boxes asked for, so only the text can match.
    """
    out = copy.deepcopy(run)
    for fig in out["figures"]:
        for ax in fig["axes"]:
            for key in ("xticklabels", "yticklabels", "lines", "patches"):
                ax[key] = []
    return out


#: case -> (call, how its golden is compared)
CALLS: dict[str, tuple[Any, Normalizer]] = {
    "boxplot_default": (
        lambda: comparison.boxplot(df(), "area", "property_type"),
        outlier_values,
    ),
    "boxplot_h_nopoints": (
        lambda: comparison.boxplot(
            df(), "price", "stratum", orient="h", outliers=False, title="Precio"
        ),
        text_only,
    ),
}


def test_every_case_is_covered() -> None:
    assert set(CALLS) == case_names(UNIT)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_parity(name: str) -> None:
    call, normalize = CALLS[name]
    assert_parity(
        UNIT,
        name,
        call,
        keys=("figures", "shown", "error"),  # legacy returned None after show()
        normalize=normalize,
    )
