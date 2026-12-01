"""Name-to-strategy registry for interchangeable algorithms.

Layer: core. Statistical tests and measures register under a name, so a
public function selects one with a string and adding a method means adding
one registered function.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

F = TypeVar("F", bound=Callable[..., object])


class Registry(Generic[F]):
    """Strategies of one kind, looked up by name."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, F] = {}

    def register(self, name: str) -> Callable[[F], F]:
        """Decorator adding a strategy under ``name``."""

        def add(fn: F) -> F:
            if name in self._items:
                raise ValueError(f"{self.kind} {name!r} is already registered")
            self._items[name] = fn
            return fn

        return add

    def get(self, name: str) -> F:
        """The strategy registered as ``name``; ``ValueError`` lists the options."""
        try:
            return self._items[name]
        except KeyError:
            options = ", ".join(map(repr, self._items))
            raise ValueError(
                f"{self.kind} must be one of {options}, got {name!r}"
            ) from None

    def names(self) -> tuple[str, ...]:
        """Registered names, in registration order."""
        return tuple(self._items)
