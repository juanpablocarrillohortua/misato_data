"""Translation of user-facing text.

Layer: core. Strings live in ``config/locales/<locale>.toml`` as
``[section] key = "template"``; :func:`t` formats the template of the active
``locale`` option and falls back to English for a key a locale lacks.
"""

from __future__ import annotations

import tomllib
from functools import cache
from importlib.resources import files
from typing import Any

from misato.config import get_option

FALLBACK = "en"


@cache
def _table(locale: str) -> dict[str, dict[str, str]]:
    source = files("misato.config").joinpath("locales", f"{locale}.toml")
    return tomllib.loads(source.read_text(encoding="utf-8"))


def _lookup(locale: str, key: str) -> str | None:
    section, _, name = key.partition(".")
    return _table(locale).get(section, {}).get(name)


def t(key: str, **values: Any) -> str:
    """The text for ``key`` (``"section.name"``) in the active locale."""
    template = _lookup(get_option("locale"), key) or _lookup(FALLBACK, key)
    if template is None:
        raise KeyError(f"no text for {key!r} in any locale")
    return template.format(**values)
