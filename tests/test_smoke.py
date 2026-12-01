"""Smoke tests: the package and every subpackage import cleanly."""

import importlib

import pytest

SUBPACKAGES = [
    "misato",
    "misato.config",
    "misato.stats",
    "misato.diagnostics",
    "misato.evaluation",
    "misato.plots",
    "misato.interactive",
    "misato.geo",
    "misato.cache",
]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_imports(name: str) -> None:
    importlib.import_module(name)
