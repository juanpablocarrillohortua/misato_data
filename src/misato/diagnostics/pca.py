"""Principal component diagnostics of a fitted scikit-learn ``PCA``.

Layer: computation. Charts live in :mod:`misato.plots.diagnostics`.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from misato._core.i18n import t


def component_labels(n: int) -> list[str]:
    """``["PC1", ..., "PCn"]``."""
    return [f"PC{i + 1}" for i in range(n)]


def explained_variance(model: Any) -> pd.DataFrame:
    """Share of variance per component, its running total, and the eigenvalue.

    Returns
    -------
    DataFrame indexed ``PC1..PCn`` with ``variance_pct``, ``cumulative_pct``
    and ``eigenvalue``.
    """
    share = model.explained_variance_ratio_ * 100
    return pd.DataFrame(
        {
            "variance_pct": share,
            "cumulative_pct": np.cumsum(share),
            "eigenvalue": model.explained_variance_,
        },
        index=component_labels(model.n_components_),
    )


def kaiser_count(model: Any) -> int:
    """Components with eigenvalue above 1 (Kaiser rule; standardised data only)."""
    return int((model.explained_variance_ > 1).sum())


def loadings(model: Any, feature_names: Sequence[Hashable]) -> pd.DataFrame:
    """Loading of each original feature (rows) on each component (columns)."""
    return pd.DataFrame(
        np.asarray(model.components_).T,
        index=pd.Index(list(feature_names)),
        columns=component_labels(model.n_components_),
    )


def ppca_matrices(
    w: Any, covariance: Any, feature_names: Sequence[Hashable]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Probabilistic PCA loadings ``W`` and model covariance ``C = WWᵀ + σ²I``.

    Both are labelled by feature; ``W``'s columns by latent factor.
    """
    w, covariance = np.asarray(w), np.asarray(covariance)
    names = [str(v) for v in feature_names]
    factors = [t("pca.latent_factor", i=i + 1) for i in range(w.shape[1])]
    return (
        pd.DataFrame(w, index=names, columns=factors),
        pd.DataFrame(covariance, index=names, columns=names),
    )
