"""Feature relevance against a binary target: mutual information and a combined score.

Layer: computation. Requires the ``ml`` extra (scikit-learn).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence

import pandas as pd

from misato._core.optional import require
from misato.config.defaults import RELEVANCE_SEED
from misato.stats.correlation import with_target


def _prepare(
    df: pd.DataFrame, target: Hashable, features: Iterable[Hashable] | None
) -> tuple[pd.DataFrame, pd.Series, list[Hashable]]:
    """Features and target restricted to complete rows."""
    if target not in df.columns:
        raise KeyError(f"target {target!r} is not in the DataFrame")
    names: list[Hashable] = (
        list(features)
        if features is not None
        else list(df.columns.difference([target]))
    )
    if not names:
        raise ValueError("there are no feature columns besides the target")
    data = df[[*names, target]].dropna()
    if data.empty:
        raise ValueError("no rows left after dropping missing values")
    return data[names], data[target], names


def mutual_information(
    df: pd.DataFrame,
    target: Hashable,
    features: Iterable[Hashable] | None = None,
    *,
    discrete: bool | Sequence[bool] = False,
    random_state: int = RELEVANCE_SEED,
) -> pd.Series:
    """Mutual information of each feature with ``target``, ascending."""
    feature_selection = require("sklearn.feature_selection")
    x, y, names = _prepare(df, target, features)
    scores = feature_selection.mutual_info_classif(
        x.to_numpy(), y, discrete_features=discrete, random_state=random_state
    )
    return pd.Series(scores, index=names, name="mutual_information").sort_values()


def _min_max(values: pd.Series) -> pd.Series:
    scaler = require("sklearn.preprocessing").MinMaxScaler()
    scaled = scaler.fit_transform(values.to_numpy().reshape(-1, 1)).ravel()
    return pd.Series(scaled, index=values.index)


def relevance(
    df: pd.DataFrame,
    target: Hashable,
    features: Iterable[Hashable] | None = None,
    *,
    weights: tuple[float, float] = (0.5, 0.5),
    random_state: int = RELEVANCE_SEED,
) -> pd.DataFrame:
    """Weighted mean of min-max scaled |correlation| and mutual information.

    ``weights`` are ``(correlation, mutual information)`` and are normalised
    to sum 1. Returns one row per feature (index ``variable``) with
    ``correlation``, ``mutual_information``, ``correlation_scaled``,
    ``mi_scaled`` and ``score``, sorted by ascending score.
    """
    if sum(weights) == 0:
        raise ValueError("weights must not sum to 0")
    _, _, names = _prepare(df, target, features)
    corr = with_target(df, target, names, complete_cases=True)
    mi = mutual_information(df, target, names, random_state=random_state).reindex(names)
    w_corr, w_mi = (w / sum(weights) for w in weights)
    score = pd.DataFrame(
        {
            "correlation": corr,
            "mutual_information": mi,
            "correlation_scaled": _min_max(corr.abs()),
            "mi_scaled": _min_max(mi),
        }
    )
    score["score"] = w_corr * score["correlation_scaled"] + w_mi * score["mi_scaled"]
    score.index.name = "variable"
    return score.sort_values("score")
