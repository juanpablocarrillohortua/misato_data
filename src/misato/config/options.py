"""Runtime options registry, in the style of pandas options.

Layer: config. One process-wide mapping with a single writer
(:func:`set_option`); :func:`option_context` restores the previous values
even when the block raises.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from misato.config.palettes import PALETTES


@dataclass(frozen=True)
class _Option:
    default: Any
    validate: Callable[[Any], bool]
    expected: str


_REGISTRY: dict[str, _Option] = {
    "locale": _Option("es", lambda v: v in {"es", "en"}, "'es' or 'en'"),
    "palette": _Option(
        "rei", lambda v: v in PALETTES, " or ".join(repr(name) for name in PALETTES)
    ),
    "cache_dir": _Option(
        ".misato_cache", lambda v: isinstance(v, str | Path), "a str or Path"
    ),
}

_values: dict[str, Any] = {name: opt.default for name, opt in _REGISTRY.items()}


def _option(name: str) -> _Option:
    try:
        return _REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"unknown option {name!r}; known options: {known}") from None


def get_option(name: str) -> Any:
    """Current value of an option."""
    _option(name)
    return _values[name]


def set_option(name: str, value: Any) -> None:
    """Set an option for the rest of the session."""
    opt = _option(name)
    if not opt.validate(value):
        raise ValueError(f"option {name!r} must be {opt.expected}, got {value!r}")
    _values[name] = value


def reset_option(name: str) -> None:
    """Restore an option to its default."""
    _values[name] = _option(name).default


@contextmanager
def option_context(**changes: Any) -> Iterator[None]:
    """Temporarily set options inside a ``with`` block."""
    previous = {name: get_option(name) for name in changes}
    try:
        for name, value in changes.items():
            set_option(name, value)
        yield
    finally:
        _values.update(previous)
