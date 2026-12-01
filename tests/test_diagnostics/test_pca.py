"""Behaviour of the PCA diagnostics, as a user would call them."""

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from misato import config
from misato.diagnostics import pca
from misato.plots import diagnostics as plots


@pytest.fixture
def fitted() -> tuple[PCA, list[str]]:
    rng = np.random.default_rng(0)
    a = rng.normal(size=300)
    data = pd.DataFrame(
        {"a": a, "b": a + rng.normal(scale=0.1, size=300), "c": rng.normal(size=300)}
    )
    return PCA().fit(StandardScaler().fit_transform(data)), list(data.columns)


def test_explained_variance_accumulates_to_100(fitted: tuple[PCA, list[str]]) -> None:
    table = pca.explained_variance(fitted[0])
    assert list(table.index) == ["PC1", "PC2", "PC3"]
    assert np.isclose(table["cumulative_pct"].iloc[-1], 100)
    assert np.all(np.diff(table["variance_pct"]) <= 0)


def test_kaiser_keeps_components_with_eigenvalue_above_one(
    fitted: tuple[PCA, list[str]],
) -> None:
    eigen = pca.explained_variance(fitted[0])["eigenvalue"]
    assert pca.kaiser_count(fitted[0]) == int((eigen > 1).sum()) >= 1


def test_loadings_have_one_row_per_feature(fitted: tuple[PCA, list[str]]) -> None:
    table = pca.loadings(*fitted)
    assert list(table.index) == ["a", "b", "c"]
    assert np.allclose((table**2).sum(axis=0), 1)


def test_scree_annotates_every_component_and_follows_the_locale(
    fitted: tuple[PCA, list[str]],
) -> None:
    axes = plots.scree(fitted[0])
    assert len(axes) == 2 and len(axes[0].texts) == 3
    with config.option_context(locale="en"):
        axes = plots.scree(fitted[0])
    assert axes[0].figure.get_suptitle().startswith("Scree Plot")
    assert axes[0].get_ylabel() == "Explained variance (%)"


def test_loadings_chart_compares_the_requested_components(
    fitted: tuple[PCA, list[str]],
) -> None:
    axes = plots.loadings_chart(*fitted, pc_x="PC1", pc_y="PC3")
    assert [t.get_text() for t in axes[1].get_legend().get_texts()] == ["PC1", "PC3"]


def test_loadings_chart_rejects_an_unknown_component(
    fitted: tuple[PCA, list[str]],
) -> None:
    with pytest.raises(KeyError, match="PC9"):
        plots.loadings_chart(*fitted, pc_y="PC9")
