"""HISTORICAL: how the parity goldens were captured from the legacy helpers.

The legacy folder was deleted after misato matched every golden (backup
outside the repository). This script no longer runs; it documents how
``tests/parity/golden/`` was produced. Do not regenerate the goldens.


Usage (from the repo root, while the legacy folder still exists)::

    python tools/parity/capture.py [unit ...]

Runs every case in ``tests/parity/cases.py`` against the legacy code and
writes ``tests/parity/golden/<unit>/<case>.pkl``. Re-running overwrites the
same files, so the capture is idempotent. Historical once the legacy folder
is deleted: the goldens it wrote are the record.
"""

from __future__ import annotations

import importlib
import os
import pickle
import sys
import types
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / "initial_set_(intended_to_discard)"
GOLDEN = ROOT / "tests" / "parity" / "golden"

MODULES = [
    "fancy_barplot", "segmented_bars", "fancy_hist", "category_vs_numeric_plot",
    "bivaraite_boxplot", "triple_plot", "cred_intervals", "fancy_corr_matrix",
    "corr_vector", "mutual_inf_plot", "cat_cat_dep", "cat_num_dep",
    "target_against_features", "vif_resume", "fast_OLS", "pca_plots",
    "evaluador_cv", "join_plots", "joint_plots", "conditional_prob", "geo",
    "map_graph", "missing_data_plot", "cache",
]


def _legacy_namespace() -> types.SimpleNamespace:
    """Import every legacy module; ``utils`` aliases the legacy folder."""
    sys.path.insert(0, str(LEGACY))
    utils = types.ModuleType("utils")
    utils.__path__ = [str(LEGACY)]
    sys.modules["utils"] = utils
    ns = types.SimpleNamespace()
    for name in MODULES:
        module = importlib.import_module(name)
        if hasattr(module, "display"):
            module.display = lambda *a, **k: None
        setattr(ns, name, module)
    return ns


def main(units: list[str]) -> None:
    """Capture the goldens of the given units (all units when empty)."""
    os.environ["MPLBACKEND"] = "Agg"
    sys.path.insert(0, str(ROOT))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.show = lambda *a, **k: None
    from tests.parity.cases import ALL_CASES
    from tests.parity.fingerprint import run

    legacy = _legacy_namespace()
    selected = [c for c in ALL_CASES if not units or c.unit in units]
    for case in selected:
        # Legacy calls sns.set_theme / rcParams globally; reset so each golden
        # reflects only its own call, not whatever ran before it.
        matplotlib.rcdefaults()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            golden = run(lambda c=case: c.legacy(legacy))
        out = GOLDEN / case.unit / f"{case.name}.pkl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as fh:
            pickle.dump(golden, fh, protocol=pickle.HIGHEST_PROTOCOL)
        status = golden["error"] or "ok"
        print(f"{case.unit}/{case.name}: {status}")


if __name__ == "__main__":
    main(sys.argv[1:])
