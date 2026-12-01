"""The package surface a user imports."""

import subprocess
import sys

import pytest

import misato


def test_import_is_light_and_leaves_matplotlib_unloaded() -> None:
    code = "import sys, misato; print('matplotlib' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


def test_version_and_options_are_top_level() -> None:
    assert misato.__version__
    with misato.option_context(locale="en"):
        assert misato.get_option("locale") == "en"
    assert misato.get_option("locale") == "es"


@pytest.mark.parametrize(
    ("path", "name"),
    [
        ("plots", "bars"),
        ("plots", "hist"),
        ("plots", "boxplot"),
        ("plots", "normality_report"),
        ("plots", "corr_matrix"),
        ("plots", "missing_matrix"),
        ("plots", "scree"),
        ("plots", "ols_report"),
        ("diagnostics", "vif"),
        ("diagnostics", "OLSDiagnostics"),
        ("diagnostics", "OLSReport"),
        ("diagnostics", "PCADiagnostics"),
        ("diagnostics", "PCAReport"),
        ("geo", "count_outside"),
        ("geo", "create_map"),
        ("interactive", "discrete_joint"),
        ("interactive", "conditional_surface"),
        ("evaluation", "CVEvaluator"),
    ],
)
def test_main_functions_are_reachable_from_their_subpackage(
    path: str, name: str
) -> None:
    assert callable(getattr(getattr(misato, path), name))


def test_stats_modules_are_reachable() -> None:
    assert callable(misato.stats.normality.analyze)
    assert callable(misato.stats.association.against_target)


def test_unknown_attributes_raise() -> None:
    with pytest.raises(AttributeError, match="nonexistent"):
        _ = misato.nonexistent  # type: ignore[attr-defined]
