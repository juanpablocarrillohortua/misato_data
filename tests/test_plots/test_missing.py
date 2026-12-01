"""Behaviour of the missing-data chart."""

import numpy as np
import pandas as pd

from misato import config
from misato.plots import missing


def test_labels_carry_each_columns_missing_share() -> None:
    frame = pd.DataFrame({"a": [1.0, np.nan, 3.0, np.nan], "b": [1, 2, 3, 4]})
    ax = missing.missing_matrix(frame)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a (50.0%)", "b (0.0%)"]
    assert ax.get_title() == "Patrón de Faltantes en el df"


def test_title_follows_the_locale() -> None:
    with config.option_context(locale="en"):
        ax = missing.missing_matrix(pd.DataFrame({"a": [1.0, np.nan]}))
    assert ax.get_title() == "Missing-value pattern"
