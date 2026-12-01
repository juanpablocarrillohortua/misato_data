"""Architecture guards: the layering and settings rules of CLAUDE.md, enforced."""

import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "misato"

#: Computation modules: they must never import a plotting library.
COMPUTATION = [
    *sorted((SRC / "stats").glob("*.py")),
    *sorted((SRC / "diagnostics").glob("*.py")),
    *sorted((SRC / "evaluation").glob("*.py")),
    SRC / "geo" / "regions.py",
    SRC / "geo" / "checks.py",
    SRC / "geo" / "distances.py",
    *sorted((SRC / "_core").glob("*.py")),
    *sorted((SRC / "config").glob("*.py")),
    SRC / "cache.py",
]
PLOTTING = ("matplotlib", "seaborn", "plotly", "folium", "missingno")


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


@pytest.mark.parametrize(
    "path", COMPUTATION, ids=lambda p: p.relative_to(SRC).as_posix()
)
def test_computation_never_imports_a_plotting_library(path: Path) -> None:
    offending = {m for m in imported_modules(path) if m.split(".")[0] in PLOTTING}
    assert not offending


RENDERING = ("misato.plots", "misato.interactive", "misato.geo.maps")


def module_level_imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


@pytest.mark.parametrize(
    "path", COMPUTATION, ids=lambda p: p.relative_to(SRC).as_posix()
)
def test_computation_reaches_rendering_only_lazily(path: Path) -> None:
    offending = {m for m in module_level_imports(path) if m.startswith(RENDERING)}
    assert not offending


def test_importing_diagnostics_leaves_rendering_unloaded() -> None:
    code = "import sys, misato.diagnostics; print('misato.plots' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


LAYERS = {
    "config": set(),
    "_core": {"config"},
}


@pytest.mark.parametrize("layer", sorted(LAYERS))
def test_lower_layers_never_import_higher_ones(layer: str) -> None:
    allowed = LAYERS[layer] | {layer}
    for path in (SRC / layer).glob("*.py"):
        for module in imported_modules(path):
            parts = module.split(".")
            if parts[0] == "misato" and len(parts) > 1:
                assert parts[1] in allowed, f"{path.name} imports {module}"


HEX = re.compile(r"#[0-9A-Fa-f]{6}\b")


def test_hex_colours_live_only_in_palettes() -> None:
    offenders = [
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        if path.name != "palettes.py" and HEX.search(path.read_text(encoding="utf-8"))
    ]
    assert not offenders


def test_every_locale_has_the_same_keys() -> None:
    def keys(code: str) -> set[str]:
        table = tomllib.loads(
            (SRC / "config" / "locales" / f"{code}.toml").read_text(encoding="utf-8")
        )
        return {f"{section}.{key}" for section, items in table.items() for key in items}

    assert keys("es") == keys("en")


def test_importing_and_plotting_leave_global_style_untouched() -> None:
    code = (
        "import matplotlib; matplotlib.use('Agg');"
        "import matplotlib as mpl, pandas as pd;"
        "before = dict(mpl.rcParams);"
        "import misato; from misato.plots import categorical, comparison;"
        "df = pd.DataFrame({'a': list('xxy'), 'v': [1.0, 2.0, 3.0]});"
        "categorical.bars(df, 'a'); comparison.boxplot(df, 'v', 'a');"
        "changed = [k for k, v in mpl.rcParams.items() if before[k] != v];"
        "print(changed)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"
