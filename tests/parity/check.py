"""Compare a call of the new API against the legacy golden of the same case."""

from __future__ import annotations

import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tests.parity.cases import ALL_CASES
from tests.parity.fingerprint import RTOL, assert_same, run

GOLDEN = Path(__file__).parent / "golden"

Normalizer = Callable[[dict[str, Any]], dict[str, Any]]


def golden(unit: str, name: str) -> dict[str, Any]:
    """The captured legacy output of one case."""
    with (GOLDEN / unit / f"{name}.pkl").open("rb") as fh:
        return pickle.load(fh)  # noqa: S301 - goldens are our own files


def case_names(unit: str) -> set[str]:
    """Every case captured for a unit, to prove a parity test covers them all."""
    return {c.name for c in ALL_CASES if c.unit == unit}


def assert_parity(
    unit: str,
    name: str,
    call: Callable[[], Any],
    *,
    keys: tuple[str, ...] = ("result", "figures", "shown", "error"),
    normalize: Normalizer | None = None,
    rtol: float = RTOL,
) -> None:
    """Run ``call`` and assert it reproduces the golden on the given keys."""
    expected = golden(unit, name)
    actual = run(call)
    if normalize is not None:
        expected, actual = normalize(expected), normalize(actual)
    for key in keys:
        assert_same(actual[key], expected[key], f"{unit}/{name}.{key}", rtol=rtol)
