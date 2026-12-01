"""Seeded synthetic datasets shared by parity and behaviour tests.

Every builder is deterministic: the same call returns an identical frame on
every run, which is what lets parity goldens be compared exactly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PROPERTY_TYPES = ["apartamento", "casa", "oficina", "local", "lote"]
PROPERTY_WEIGHTS = [0.55, 0.25, 0.1, 0.07, 0.03]


def listings(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Real-estate-like listings with numeric, discrete, categorical and geo columns."""
    rng = np.random.default_rng(seed)
    area = rng.lognormal(mean=4.3, sigma=0.45, size=n).round(1)
    stratum = rng.integers(1, 7, size=n)
    rooms = np.clip(rng.poisson(2.6, size=n), 1, 7)
    property_type = rng.choice(PROPERTY_TYPES, size=n, p=PROPERTY_WEIGHTS)
    price = (
        area * (1.5 + 0.6 * stratum) * rng.lognormal(0.0, 0.25, size=n) * 1e6
    ).round(-3)
    price[:6] = [0.0, -5e5, 0.0, 1e3, 2e3, 3e3]
    score = 0.8 * (stratum - 3.5) + 0.02 * (area - 75) + rng.normal(0, 1, n)
    is_popular = (score > 0.3).astype(int)
    lat = rng.normal(4.65, 0.05, size=n)
    lon = rng.normal(-74.08, 0.04, size=n)
    lat[6:12] = [11.0, -3.0, 4.6, 4.7, 30.0, 4.65]
    lon[6:12] = [-74.1, -74.1, -60.0, -80.0, -74.0, -74.05]
    lat[12:18] = np.nan
    lon[15:20] = np.nan
    published = pd.Timestamp("2024-01-01") + pd.to_timedelta(
        rng.integers(0, 365, size=n), unit="D"
    )
    frame = pd.DataFrame(
        {
            "price": price,
            "area": area,
            "rooms": rooms,
            "stratum": stratum,
            "property_type": property_type,
            "has_parking": rng.random(n) < 0.6,
            "is_popular": is_popular,
            "latitude": lat,
            "longitude": lon,
            "published": published,
            "admin_fee": np.where(rng.random(n) < 0.2, np.nan, area * 4e3),
        }
    )
    frame.loc[rng.choice(n, size=25, replace=False), "area"] = np.nan
    return frame


def landmarks() -> pd.DataFrame:
    """Named points labelled positive (amenities) or negative (nuisances)."""
    return pd.DataFrame(
        {
            "name": ["parque", "estacion", "botadero", "plaza", "autopista"],
            "label": ["positive", "positive", "negative", "positive", "negative"],
            "latitude": [4.658, 4.630, 4.560, 4.598, 4.700],
            "longitude": [-74.093, -74.065, -74.150, -74.076, -74.050],
        }
    )


def classification(
    n: int = 240, seed: int = 1
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Binary classification data with groups, for cross-validated evaluation."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n),
            "noise": rng.normal(size=n),
        }
    )
    logit = 1.2 * x["x1"] - 0.8 * x["x2"] + 0.4 * x["x3"]
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int), name="y")
    groups = pd.Series(rng.integers(0, 24, size=n), name="group")
    return x, y, groups


def regression(n: int = 200, seed: int = 2) -> pd.DataFrame:
    """Linear data with a near-collinear pair, for VIF and OLS diagnostics."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    c = a * 0.9 + rng.normal(scale=0.2, size=n)
    y = 2.0 + 1.5 * a - 0.7 * b + rng.normal(scale=1 + 0.5 * np.abs(a), size=n)
    return pd.DataFrame({"y": y, "a": a, "b": b, "c": c})
