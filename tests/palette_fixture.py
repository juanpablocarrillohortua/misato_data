"""Run a folder's chart tests once per palette (rei, misato, asuka).

Imported by the conftest of each folder that draws, so every chart is shown
to work under every palette, not just the default.
"""

from collections.abc import Iterator

import pytest

from misato import config
from misato.config.palettes import PALETTES


@pytest.fixture(autouse=True, params=list(PALETTES))
def each_palette(request: pytest.FixtureRequest) -> Iterator[str]:
    with config.option_context(palette=request.param):
        yield request.param
