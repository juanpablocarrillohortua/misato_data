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


# ------------------------------------------------------------- PCADiagnostics
def test_class_methods_equal_the_module_functions(
    fitted: tuple[PCA, list[str]],
) -> None:
    diag = pca.PCADiagnostics(*fitted)
    pd.testing.assert_frame_equal(
        diag.explained_variance(), pca.explained_variance(fitted[0])
    )
    pd.testing.assert_frame_equal(diag.loadings(), pca.loadings(*fitted))
    assert diag.kaiser_count() == pca.kaiser_count(fitted[0])


def test_class_draws_the_scree_and_loadings_charts(
    fitted: tuple[PCA, list[str]],
) -> None:
    diag = pca.PCADiagnostics(*fitted)
    scree = diag.scree(threshold=60)
    assert len(scree) == 2 and len(scree[0].texts) == 3
    assert scree[0].figure.get_suptitle().startswith("Scree Plot")
    loadings = diag.loadings_chart(pc_x="PC1", pc_y="PC3")
    assert [t.get_text() for t in loadings[1].get_legend().get_texts()] == [
        "PC1",
        "PC3",
    ]


def test_report_holds_tables_and_both_charts(fitted: tuple[PCA, list[str]]) -> None:
    report = pca.PCADiagnostics(*fitted).report(pc_y="PC3")
    pd.testing.assert_frame_equal(report.variance, pca.explained_variance(fitted[0]))
    pd.testing.assert_frame_equal(report.loadings, pca.loadings(*fitted))
    assert report.kaiser == pca.kaiser_count(fitted[0])
    assert report.scree_axes is not None and len(report.scree_axes) == 2
    assert report.loadings_axes is not None
    assert report.loadings_axes[1].get_legend().get_texts()[1].get_text() == "PC3"


def test_report_with_plot_false_holds_tables_only(
    fitted: tuple[PCA, list[str]],
) -> None:
    report = pca.PCADiagnostics(*fitted).report(plot=False)
    assert report.scree_axes is None and report.loadings_axes is None
    assert list(report.loadings.index) == ["a", "b", "c"]


def test_class_needs_a_fitted_pca() -> None:
    with pytest.raises(TypeError, match="fitted PCA"):
        pca.PCADiagnostics(PCA(), ["a"])


def test_class_needs_one_name_per_feature(fitted: tuple[PCA, list[str]]) -> None:
    with pytest.raises(ValueError, match="3 features"):
        pca.PCADiagnostics(fitted[0], ["a", "b"])


def test_class_accepts_fewer_components_than_features(
    fitted: tuple[PCA, list[str]],
) -> None:
    rng = np.random.default_rng(1)
    two = PCA(n_components=2).fit(rng.normal(size=(50, 3)))
    assert list(pca.PCADiagnostics(two, ["a", "b", "c"]).loadings().columns) == [
        "PC1",
        "PC2",
    ]


def test_class_rejects_more_names_than_features(
    fitted: tuple[PCA, list[str]],
) -> None:
    with pytest.raises(ValueError, match="3 features"):
        pca.PCADiagnostics(fitted[0], ["a", "b", "c", "d"])


@pytest.mark.parametrize("method", ["scree", "loadings_chart", "report"])
def test_class_chart_options_are_keyword_only(
    fitted: tuple[PCA, list[str]], method: str
) -> None:
    with pytest.raises(TypeError):
        getattr(pca.PCADiagnostics(*fitted), method)("PC1")


def test_default_scree_marks_the_configured_threshold(
    fitted: tuple[PCA, list[str]],
) -> None:
    diag = pca.PCADiagnostics(*fitted)
    for axes in (diag.scree(), diag.report().scree_axes, plots.scree(fitted[0])):
        assert axes is not None
        labels = [t.get_text() for t in axes[1].get_legend().get_texts()]
        assert labels[0] == "Umbral 80%"


def test_kaiser_counts_eigenvalues_strictly_above_one() -> None:
    eigen = type("Fitted", (), {"explained_variance_": np.array([2.5, 1.5, 1.0, 0.4])})
    assert pca.kaiser_count(eigen()) == 2


def test_report_is_frozen(fitted: tuple[PCA, list[str]]) -> None:
    report = pca.PCADiagnostics(*fitted).report(plot=False)
    with pytest.raises(AttributeError):
        report.kaiser = 0  # type: ignore[misc]


@pytest.mark.parametrize("attribute", ["components_", "explained_variance_ratio_"])
def test_class_needs_both_fitted_attributes(attribute: str) -> None:
    partial = type("Partial", (), {attribute: np.eye(2)})()
    with pytest.raises(TypeError, match="fitted PCA"):
        pca.PCADiagnostics(partial, ["a", "b"])
