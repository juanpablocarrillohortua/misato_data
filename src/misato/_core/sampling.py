"""Reproducible randomness for drawing.

Layer: core.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np


@contextmanager
def seeded_global_rng(seed: int) -> Iterator[None]:
    """Seed numpy's global RNG for a block and restore its previous state after.

    For third-party code (seaborn's strip-plot jitter) that draws from the
    global RNG and takes no seed: output becomes reproducible without leaving
    the caller's random state changed.
    """
    # The global RNG is the point: it is what the third-party code draws from.
    state = np.random.get_state()  # noqa: NPY002
    np.random.seed(seed)  # noqa: NPY002
    try:
        yield
    finally:
        np.random.set_state(state)  # noqa: NPY002
