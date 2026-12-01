"""Parity needs goldens it can read: they are pandas >= 3 pickles."""

import pandas as pd
import pytest

#: The goldens were pickled by pandas 3; older pandas cannot unpickle its
#: string dtype. Their numbers also follow the capture environment's
#: scikit-learn and matplotlib, so parity is checked on current libraries
#: and older stacks (e.g. Colab's) run the behaviour tests only.
READABLE = int(pd.__version__.split(".")[0]) >= 3


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if READABLE:
        return
    skip = pytest.mark.skip(reason="parity goldens need pandas >= 3 to load")
    for item in items:
        if "parity" in item.nodeid.split("::")[0]:
            item.add_marker(skip)
