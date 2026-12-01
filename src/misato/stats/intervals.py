"""Credible intervals for a frozen ``scipy.stats`` distribution.

Layer: computation. Four methods, one per combination of source and kind:

=====================  =============================================
:func:`equal_tail`      ``ppf`` at both tails
:func:`hpdi`            narrowest interval, by ``scipy.optimize.minimize``
:func:`equal_tail_mcmc` percentiles of a simulated sample
:func:`hpdi_mcmc`       sliding window over the sorted simulated sample
=====================  =============================================
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from misato.config.defaults import INTERVAL_SEED, N_SIM


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be strictly between 0 and 1, got {level!r}")


def equal_tail(dist: Any, level: float = 0.95) -> tuple[float, float]:
    """Exact equal-tailed interval: the same mass left out on each side."""
    tail = (1.0 - level) / 2.0
    return float(dist.ppf(tail)), float(dist.ppf(1.0 - tail))


def hpdi(dist: Any, level: float = 0.95) -> tuple[float, float]:
    """Exact highest-density interval: the narrowest one holding ``level`` mass.

    The width is minimised over the lower bound; the upper bound is placed at
    ``ppf(cdf(low) + level)``, so coverage is right by construction.
    """

    def width(low: Any) -> float:
        start = float(np.ravel(low)[0])
        return float(dist.ppf(dist.cdf(start) + level)) - start

    result = minimize(
        width,
        x0=[float(dist.ppf((1.0 - level) / 2.0))],
        bounds=[(float(dist.ppf(0.0)), float(dist.ppf(1.0 - level)))],
    )
    low = float(result.x[0])
    return low, float(dist.ppf(dist.cdf(low) + level))


def _draws(dist: Any, n_sim: int, random_state: int) -> np.ndarray:
    return np.asarray(dist.rvs(n_sim, random_state=np.random.default_rng(random_state)))


def equal_tail_mcmc(
    dist: Any,
    level: float = 0.95,
    n_sim: int = N_SIM,
    random_state: int = INTERVAL_SEED,
) -> tuple[float, float]:
    """Equal-tailed interval from percentiles of a simulated sample."""
    draws = _draws(dist, n_sim, random_state)
    tail = 100.0 * (1.0 - level) / 2.0
    return float(np.percentile(draws, tail)), float(np.percentile(draws, 100.0 - tail))


def hpdi_mcmc(
    dist: Any,
    level: float = 0.95,
    n_sim: int = N_SIM,
    random_state: int = INTERVAL_SEED,
) -> tuple[float, float]:
    """Highest-density interval: the narrowest window over the sorted sample."""
    draws = np.sort(_draws(dist, n_sim, random_state))
    k = int(np.floor(level * draws.size))
    widths = draws[k:] - draws[: draws.size - k]
    i = int(np.argmin(widths))
    return float(draws[i]), float(draws[i + k])


def credible_intervals(
    dist: Any,
    level: float = 0.95,
    *,
    n_sim: int = N_SIM,
    random_state: int = INTERVAL_SEED,
) -> pd.DataFrame:
    """All four intervals as a table.

    Returns
    -------
    DataFrame
        One row per ``source`` (``exact`` / ``mcmc``) and ``kind``
        (``equal_tail`` / ``hpdi``), with ``level``, ``lower``, ``upper``
        and ``width``.
    """
    _check_level(level)
    bounds = {
        ("exact", "equal_tail"): equal_tail(dist, level),
        ("exact", "hpdi"): hpdi(dist, level),
        ("mcmc", "equal_tail"): equal_tail_mcmc(dist, level, n_sim, random_state),
        ("mcmc", "hpdi"): hpdi_mcmc(dist, level, n_sim, random_state),
    }
    table = pd.DataFrame(
        {
            "source": [source for source, _ in bounds],
            "kind": [kind for _, kind in bounds],
            "level": float(level),
            "lower": [low for low, _ in bounds.values()],
            "upper": [high for _, high in bounds.values()],
        }
    )
    table["width"] = table["upper"] - table["lower"]
    return table
