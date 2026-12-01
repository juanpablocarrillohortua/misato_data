"""A missing optional dependency fails with the command that installs it."""

import sys

import numpy as np
import pandas as pd
import pytest

from misato.geo import maps
from misato.interactive import joint
from misato.stats import relevance


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "a": rng.normal(size=50),
            "lat": rng.normal(size=50),
            "lon": rng.normal(size=50),
            "y": rng.integers(0, 2, 50),
        }
    )


@pytest.mark.parametrize(
    ("hidden", "extra", "call"),
    [
        ("sklearn", "ml", lambda f: relevance.mutual_information(f, "y", ["a"])),
        ("plotly", "interactive", lambda f: joint.discrete_joint(f, "y", "y")),
        ("folium", "geo", lambda f: maps.create_map(f, "lat", "lon")),
    ],
)
def test_missing_extra_names_the_install_command(
    monkeypatch: pytest.MonkeyPatch,
    frame: pd.DataFrame,
    hidden: str,
    extra: str,
    call: object,
) -> None:
    for name in list(sys.modules):
        if name == hidden or name.startswith(f"{hidden}."):
            monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, hidden, None)
    with pytest.raises(ImportError, match=rf"misato\[{extra}\]"):
        call(frame)  # type: ignore[operator]


def test_show_map_without_ipython_asks_for_ipython_not_an_extra(
    monkeypatch: pytest.MonkeyPatch, frame: pd.DataFrame
) -> None:
    m = maps.create_map(frame, "lat", "lon")
    for name in list(sys.modules):
        if name == "IPython" or name.startswith("IPython."):
            monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "IPython", None)
    with pytest.raises(ImportError, match=r'pip install "ipython"') as error:
        maps.show_map(m)
    assert "misato[" not in str(error.value)
