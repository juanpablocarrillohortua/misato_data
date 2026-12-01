"""Principal component diagnostics of a fitted scikit-learn ``PCA``.

Layer: computation. Charts live in :mod:`misato.plots.diagnostics`;
:class:`PCADiagnostics` reaches them through the lazy bridge (CLAUDE.md
rule 2).
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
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


@dataclass(frozen=True)
class PCAReport:
    """Every PCA diagnostic, computed once; the charts when drawn."""

    variance: pd.DataFrame
    kaiser: int
    loadings: pd.DataFrame
    #: Explained and cumulative variance panels; ``None`` when not drawn.
    scree_axes: np.ndarray | None = None
    #: Loadings heatmap and paired component bars; ``None`` when not drawn.
    loadings_axes: np.ndarray | None = None


class PCADiagnostics:
    """Diagnostics and charts of a fitted ``PCA`` over named features."""

    def __init__(self, model: Any, feature_names: Sequence[Hashable]) -> None:
        if not hasattr(model, "components_") or not hasattr(
            model, "explained_variance_ratio_"
        ):
            raise TypeError("model must be a fitted PCA")
        names = list(feature_names)
        n_features = np.asarray(model.components_).shape[1]
        if len(names) != n_features:
            raise ValueError(
                f"the model has {n_features} features but {len(names)} names"
            )
        self.model = model
        self.feature_names = names

    def explained_variance(self) -> pd.DataFrame:
        """See :func:`explained_variance`."""
        return explained_variance(self.model)

    def kaiser_count(self) -> int:
        """See :func:`kaiser_count`."""
        return kaiser_count(self.model)

    def loadings(self) -> pd.DataFrame:
        """See :func:`loadings`."""
        return loadings(self.model, self.feature_names)

    def scree(
        self,
        *,
        threshold: float | None = None,
        figsize: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Explained and cumulative variance, as in ``plots.diagnostics.scree``."""
        from misato.plots.diagnostics import scree

        return scree(self.model, threshold=threshold, figsize=figsize)

    def loadings_chart(
        self,
        *,
        pc_x: str = "PC1",
        pc_y: str = "PC2",
        figsize: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Loadings heatmap and ``pc_x`` vs ``pc_y`` bars (``loadings_chart``)."""
        from misato.plots.diagnostics import loadings_chart

        return loadings_chart(
            self.model, self.feature_names, pc_x=pc_x, pc_y=pc_y, figsize=figsize
        )

    def report(
        self,
        *,
        pc_x: str = "PC1",
        pc_y: str = "PC2",
        threshold: float | None = None,
        plot: bool = True,
    ) -> PCAReport:
        """Variance table, Kaiser count and loadings; with ``plot`` both charts."""
        return PCAReport(
            variance=self.explained_variance(),
            kaiser=self.kaiser_count(),
            loadings=self.loadings(),
            scree_axes=self.scree(threshold=threshold) if plot else None,
            loadings_axes=self.loadings_chart(pc_x=pc_x, pc_y=pc_y) if plot else None,
        )
