"""The fixed inputs shared by the legacy capture and the parity tests.

Each case names a unit, the legacy call that produced its golden, and the
inputs. Parity tests look up the same case by name and call the new API on
the same inputs, so both sides always see identical data.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from tests.fixtures import datasets


@dataclass(frozen=True)
class Case:
    """One golden: ``legacy(lg)`` runs the legacy code, ``lg`` holds its modules."""

    unit: str
    name: str
    legacy: Callable[[SimpleNamespace], Any]


# ------------------------------------------------------------------- inputs
@cache
def listings() -> pd.DataFrame:
    return datasets.listings()


def df() -> pd.DataFrame:
    """A fresh copy so no call can leak mutations into another."""
    return listings().copy()


@cache
def regression() -> pd.DataFrame:
    return datasets.regression()


@cache
def ols_model() -> Any:
    import statsmodels.formula.api as smf

    return smf.ols("y ~ a + b + c", data=regression()).fit()


@cache
def pca_inputs() -> tuple[Any, list[str]]:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    cols = ["price", "area", "rooms", "stratum", "admin_fee"]
    data = listings()[cols].dropna()
    model = PCA().fit(StandardScaler().fit_transform(data))
    return model, cols


def ppca_inputs() -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(3)
    w = rng.normal(size=(4, 2))
    c = w @ w.T + np.eye(4) * 0.3
    return w, c, ["a", "b", "c", "d"]


def selecting_pipeline() -> Any:
    """Pipeline with the step names the evaluator inspects."""
    from sklearn.feature_selection import SelectKBest
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    return Pipeline(
        [
            ("imputer", SimpleImputer()),
            ("select_vars", SelectKBest(k=3)),
            ("model", LogisticRegression(max_iter=500)),
        ]
    )


def classification() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    return datasets.classification()


def pipeline() -> Any:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(
        [("scale", StandardScaler()), ("model", LogisticRegression(max_iter=500))]
    )


DISTRIBUTIONS = {
    "norm": lambda: stats.norm(10, 2),
    "gamma": lambda: stats.gamma(a=2.5, scale=1.5),
    "beta": lambda: stats.beta(2, 7),
}


# -------------------------------------------------------------------- cases
def _categorical() -> list[Case]:
    u = "categorical"
    return [
        Case(
            u,
            "bars_default",
            lambda lg: lg.fancy_barplot.fancy_bars(df(), "property_type"),
        ),
        Case(
            u,
            "bars_pct_both_top",
            lambda lg: lg.fancy_barplot.fancy_bars(
                df(), "stratum", pct=True, labels="both", top=4, rot=30
            ),
        ),
        Case(
            u,
            "bars_order_title",
            lambda lg: lg.fancy_barplot.fancy_bars(
                df(),
                "property_type",
                labels="count",
                title="Tipos",
                order=["lote", "casa", "inexistente"],
            ),
        ),
        Case(
            u,
            "relation_x",
            lambda lg: lg.fancy_barplot.plot_cat_relation(
                df(), "property_type", "is_popular", labels="count"
            ),
        ),
        Case(
            u,
            "relation_hue_pct",
            lambda lg: lg.fancy_barplot.plot_cat_relation(
                df(),
                "stratum",
                "property_type",
                pct=True,
                norm="hue",
                labels="pct",
                top=4,
            ),
        ),
        Case(
            u,
            "relation_all_pct",
            lambda lg: lg.fancy_barplot.plot_cat_relation(
                df(), "rooms", "has_parking", pct=True, norm="all", labels="both"
            ),
        ),
        Case(
            u,
            "segmented_default",
            lambda lg: lg.segmented_bars.segmented_bars(
                df(), "property_type", "stratum"
            ),
        ),
        Case(
            u,
            "segmented_counts_bar",
            lambda lg: lg.segmented_bars.segmented_bars(
                df(),
                "rooms",
                "property_type",
                pct=False,
                labels="count",
                ncols=2,
                top=3,
            ),
        ),
        Case(
            u,
            "segmented_norm_bar",
            lambda lg: lg.segmented_bars.segmented_bars(
                df(), "stratum", "is_popular", norm="barra", labels="pct", sharey=False
            ),
        ),
        Case(
            u,
            "segmented_norm_all",
            lambda lg: lg.segmented_bars.segmented_bars(
                df(), "stratum", "has_parking", norm="all", labels="both"
            ),
        ),
    ]


def _distribution() -> list[Case]:
    u = "distribution"
    return [
        Case(u, "hist_default", lambda lg: lg.fancy_hist.fancy_hist(df(), "area")),
        Case(
            u,
            "hist_pct_bins",
            lambda lg: lg.fancy_hist.fancy_hist(
                df(), "rooms", pct=True, labels="both", n_bins=7, rot=45
            ),
        ),
        Case(
            u,
            "hist_counts_labels",
            lambda lg: lg.fancy_hist.fancy_hist(
                df(), "price", labels="count", title="Precio"
            ),
        ),
        Case(
            u,
            "num_relation_x",
            lambda lg: lg.fancy_hist.plot_num_relation(df(), "area", "is_popular"),
        ),
        Case(
            u,
            "num_relation_hue_pct",
            lambda lg: lg.fancy_hist.plot_num_relation(
                df(), "stratum", "property_type", pct=True, norm="hue", labels="pct"
            ),
        ),
        Case(
            u,
            "num_relation_all",
            lambda lg: lg.fancy_hist.plot_num_relation(
                df(), "area", "has_parking", pct=True, norm="all", n_bins=12
            ),
        ),
        Case(
            u,
            "faceted",
            lambda lg: lg.category_vs_numeric_plot.plot_faceted_histograms(
                df(), "area", "property_type"
            ),
        ),
        Case(
            u,
            "faceted_nokde",
            lambda lg: lg.category_vs_numeric_plot.plot_faceted_histograms(
                df(),
                "price",
                "stratum",
                kde=False,
                col_wrap=2,
                title="Precio por estrato",
            ),
        ),
    ]


def _comparison() -> list[Case]:
    u = "comparison"
    return [
        Case(
            u,
            "boxplot_default",
            lambda lg: lg.bivaraite_boxplot.plot_segmented_boxplot(
                df(), "area", "property_type"
            ),
        ),
        Case(
            u,
            "boxplot_h_nopoints",
            lambda lg: lg.bivaraite_boxplot.plot_segmented_boxplot(
                df(), "price", "stratum", orient="h", show_points=False, title="Precio"
            ),
        ),
    ]


def _normality() -> list[Case]:
    u = "normality"
    def nr(lg: SimpleNamespace, col: str, **kw: Any) -> Any:
        return lg.triple_plot.normality_report(df(), col, show=False, **kw)

    return [
        Case(u, "identity_auto", lambda lg: nr(lg, "area")),
        Case(u, "log_scale", lambda lg: nr(lg, "price", log_scale=True)),
        Case(
            u,
            "log_transform_shift",
            lambda lg: nr(lg, "price", log_transformation=True),
        ),
        Case(
            u,
            "log_transform_signed",
            lambda lg: nr(lg, "price", log_transformation=True, neg_strategy="signed"),
        ),
        Case(
            u,
            "log_transform_drop",
            lambda lg: nr(lg, "price", log_transformation=True, neg_strategy="drop"),
        ),
        Case(u, "shapiro", lambda lg: nr(lg, "area", test="shapiro", kde=False)),
        Case(u, "dagostino", lambda lg: nr(lg, "area", test="dagostino")),
        Case(u, "ks", lambda lg: nr(lg, "admin_fee", test="ks", alpha=0.01)),
        Case(u, "ties", lambda lg: nr(lg, "rooms")),
        Case(
            u,
            "subsampled",
            lambda lg: nr(
                lg,
                "area",
                max_qq_points=50,
                max_fliers=5,
                kde_max_n=100,
                random_state=3,
            ),
        ),
    ]


def _intervals() -> list[Case]:
    u = "intervals"
    cases = []
    for key, dist in DISTRIBUTIONS.items():
        cases += [
            Case(
                u,
                f"{key}_exact_equal",
                lambda lg, d=dist: lg.cred_intervals.colas_iguales_exacto(d()),
            ),
            Case(
                u,
                f"{key}_exact_hpdi",
                lambda lg, d=dist: lg.cred_intervals.hpdi_exacto(d(), 0.9),
            ),
            Case(
                u,
                f"{key}_mcmc_equal",
                lambda lg, d=dist: lg.cred_intervals.colas_iguales_mcmc(
                    d(), n_sim=20_000
                ),
            ),
            Case(
                u,
                f"{key}_mcmc_hpdi",
                lambda lg, d=dist: lg.cred_intervals.hpdi_mcmc(
                    d(), 0.8, n_sim=20_000, random_state=7
                ),
            ),
        ]
    cases += [
        Case(
            u,
            "table",
            lambda lg: lg.cred_intervals.credible_intervals(
                DISTRIBUTIONS["gamma"](), n_sim=20_000
            ),
        ),
        Case(
            u,
            "table_plot",
            lambda lg: lg.cred_intervals.credible_intervals(
                DISTRIBUTIONS["beta"](),
                0.9,
                n_sim=20_000,
                plot=True,
                show=False,
                title="Beta",
            ),
        ),
    ]
    return cases


def _correlation() -> list[Case]:
    u = "correlation"
    num = ["price", "area", "rooms", "stratum", "admin_fee"]
    mi = lambda lg: lg.mutual_inf_plot  # noqa: E731
    return [
        Case(
            u, "matrix_pearson", lambda lg: lg.fancy_corr_matrix.fancy_corr_matrix(df())
        ),
        Case(
            u,
            "matrix_spearman_cols",
            lambda lg: lg.fancy_corr_matrix.fancy_corr_matrix(
                df(), cols=num, method="spearman", decimals=3, title="Spearman"
            ),
        ),
        Case(
            u,
            "matrix_kendall",
            lambda lg: lg.fancy_corr_matrix.fancy_corr_matrix(
                df(), cols=num, method="kendall"
            ),
        ),
        Case(
            u,
            "matrix_cov",
            lambda lg: lg.fancy_corr_matrix.fancy_corr_matrix(
                df(), cols=["area", "rooms"], method="cov"
            ),
        ),
        Case(
            u,
            "target_vector",
            lambda lg: lg.corr_vector.plot_target_correlation(df(), num, "is_popular"),
        ),
        Case(
            u,
            "target_vector_titles",
            lambda lg: lg.corr_vector.plot_target_correlation(
                df(), ["area", "rooms"], "price", title="T", subtitle="S"
            ),
        ),
        Case(
            u,
            "mutual_information",
            lambda lg: mi(lg).calcular_informacion_mutua(
                df().dropna(), "is_popular", ["area", "rooms", "stratum"]
            ),
        ),
        Case(
            u,
            "mutual_information_discrete",
            lambda lg: mi(lg).calcular_informacion_mutua(
                df().dropna(), "is_popular", ["rooms", "stratum"], discretas=True
            ),
        ),
        Case(
            u,
            "target_correlation",
            lambda lg: mi(lg).calcular_correlacion(
                df(), "is_popular", ["area", "rooms", "stratum"], metodo="spearman"
            ),
        ),
        Case(
            u,
            "relevance_score",
            lambda lg: mi(lg).calcular_score_relevancia(
                df().dropna(), "is_popular", ["area", "rooms", "stratum", "admin_fee"]
            ),
        ),
        Case(
            u,
            "relevance_plot",
            lambda lg: mi(lg).graficar_score_relevancia(
                mi(lg).calcular_score_relevancia(
                    df().dropna(), "is_popular", ["area", "rooms", "stratum"]
                ),
                top_n=2,
                mostrar=False,
            ),
        ),
        Case(
            u,
            "relevance_analysis",
            lambda lg: mi(lg).analizar_relevancia_caracteristicas(
                df().dropna(),
                "is_popular",
                ["area", "rooms", "stratum"],
                pesos=(0.3, 0.7),
            ),
        ),
    ]


def _association() -> list[Case]:
    u = "association"
    return [
        Case(
            u,
            "cat_cat",
            lambda lg: lg.cat_cat_dep.hub_pruebas_cat_cat(
                df(), "property_type", ["stratum", "has_parking", "is_popular", "rooms"]
            ),
        ),
        Case(
            u,
            "cat_cat_alpha",
            lambda lg: lg.cat_cat_dep.hub_pruebas_cat_cat(
                df(), "is_popular", ["has_parking", "stratum"], alpha=0.01
            ),
        ),
        Case(
            u,
            "num_cat",
            lambda lg: lg.cat_num_dep.hub_pruebas_num_cat(
                df(), "area", ["property_type", "stratum", "has_parking"]
            ),
        ),
        Case(
            u,
            "num_cat_nmin",
            lambda lg: lg.cat_num_dep.hub_pruebas_num_cat(
                df(), "price", ["property_type", "rooms"], n_min=30
            ),
        ),
        Case(
            u,
            "target_binary",
            lambda lg: lg.target_against_features.test_features_against_target(
                df(),
                ["area", "rooms", "stratum", "property_type", "has_parking"],
                "is_popular",
            ),
        ),
        Case(
            u,
            "target_numeric",
            lambda lg: lg.target_against_features.test_features_against_target(
                df(), ["property_type", "stratum", "area", "has_parking"], "price"
            ),
        ),
        Case(
            u,
            "target_categorical_types",
            lambda lg: lg.target_against_features.test_features_against_target(
                df(),
                ["area", "rooms", "has_parking"],
                "property_type",
                tipos={"rooms": "categorica"},
                max_categorias=5,
            ),
        ),
    ]


def _multicollinearity() -> list[Case]:
    u = "multicollinearity"
    return [
        Case(
            u,
            "vif_all",
            lambda lg: lg.vif_resume.vif_table(regression(), "y", verbose=False),
        ),
        Case(
            u,
            "vif_subset",
            lambda lg: lg.vif_resume.vif_table(
                df().dropna(),
                "price",
                ["area", "rooms", "stratum", "admin_fee"],
                verbose=False,
            ),
        ),
    ]


def _regression() -> list[Case]:
    u = "regression"
    d = lambda lg: lg.fast_OLS.DiagnosticoOLS(ols_model())  # noqa: E731
    return [
        Case(u, "coefficients", lambda lg: d(lg).tabla_coeficientes(mostrar=False)),
        Case(
            u,
            "coefficients_hc3",
            lambda lg: d(lg).tabla_coeficientes(alpha=0.1, hc3=True, mostrar=False),
        ),
        Case(
            u,
            "significant",
            lambda lg: d(lg).coeficientes_significativos(mostrar=False),
        ),
        Case(u, "goodness_of_fit", lambda lg: d(lg).bondad_ajuste()),
        Case(u, "f_test", lambda lg: d(lg).prueba_f_global()),
        Case(u, "residual_se", lambda lg: d(lg).error_estandar_residual()),
        Case(u, "residuals_plot", lambda lg: d(lg).grafico_residuales_vs_ajustados()),
        Case(u, "qq_plot", lambda lg: d(lg).grafico_qq()),
        Case(u, "hypothesis_tests", lambda lg: d(lg).pruebas_hipotesis(mostrar=False)),
        Case(u, "decisions", lambda lg: d(lg).decisiones(mostrar=False)),
        Case(u, "influence_metrics", lambda lg: d(lg).metricas_influencia()),
        Case(
            u,
            "influence_diagnosis",
            lambda lg: d(lg).diagnosticar_influencia_ols(regression()),
        ),
        Case(u, "full_report", lambda lg: d(lg).reporte_completo(regression())),
    ]


def _pca() -> list[Case]:
    u = "pca"
    return [
        Case(
            u,
            "scree",
            lambda lg: lg.pca_plots.plot_scree(pca_inputs()[0], pca_inputs()[1]),
        ),
        Case(
            u,
            "scree_threshold",
            lambda lg: lg.pca_plots.plot_scree(pca_inputs()[0], threshold_cum=60),
        ),
        Case(u, "loadings", lambda lg: lg.pca_plots.plot_loadings(*pca_inputs())),
        Case(
            u,
            "loadings_pc23",
            lambda lg: lg.pca_plots.plot_loadings(
                *pca_inputs(), pc_x="PC2", pc_y="PC3"
            ),
        ),
        Case(u, "ppca", lambda lg: lg.pca_plots.plot_ppca_matrices(*ppca_inputs())),
    ]


def _evaluator(lg: SimpleNamespace, pipe: Any = None, **kw: Any) -> Any:
    x, y, groups = classification()
    return lg.evaluador_cv.EvaluadorCV(
        pipe if pipe is not None else pipeline(),
        x,
        y,
        0.5,
        groups,
        n_jobs=1,
        cache=False,
        **kw,
    )


def _evaluated(lg: SimpleNamespace, pipe: Any = None, **kw: Any) -> Any:
    ev = _evaluator(lg, pipe, **kw)
    ev.evaluar_cv()
    return ev


def _evaluation() -> list[Case]:
    u = "evaluation"
    grid = {"model__C": [0.1, 1.0]}
    return [
        Case(u, "evaluate", lambda lg: _evaluated(lg).scores),
        Case(u, "metrics_summary", lambda lg: _evaluated(lg).resumen_metricas()),
        Case(
            u,
            "variable_frequency",
            lambda lg: _evaluated(lg, selecting_pipeline()).frecuencia_variables(),
        ),
        Case(
            u,
            "coefficients",
            lambda lg: _evaluated(lg, selecting_pipeline()).coeficientes(),
        ),
        Case(u, "pseudo_r2", lambda lg: _evaluated(lg).pseudo_r2()),
        Case(u, "bootstrap", lambda lg: _evaluated(lg).bootstrap_ic(n_boot=200)),
        Case(u, "pr_curves", lambda lg: _evaluated(lg).curvas_pr()),
        Case(u, "threshold_curve", lambda lg: _evaluated(lg).curva_umbral()),
        Case(u, "train_test", lambda lg: _evaluated(lg).comparar_train_test()),
        Case(u, "confusion", lambda lg: _evaluated(lg).matriz_confusion()),
        Case(u, "sets_plot", lambda lg: _evaluated(lg, grid=grid).grafico_conjuntos()),
        Case(u, "final_fit", lambda lg: _evaluated(lg).ajustar_final()),
        Case(
            u,
            "grid_best_params",
            lambda lg: _evaluated(lg, grid=grid).mejores_parametros(),
        ),
        Case(
            u,
            "grid_stability",
            lambda lg: _evaluated(lg, grid=grid).mejores_parametros(estabilidad=True),
        ),
        Case(
            u,
            "grid_params_plot",
            lambda lg: _evaluated(lg, grid=grid).grafico_parametros(),
        ),
    ]


def _interactive() -> list[Case]:
    u = "interactive"
    jp = lambda lg: lg.join_plots  # noqa: E731
    return [
        Case(
            u,
            "joint_discrete",
            lambda lg: jp(lg).discrete_plot_joint(df(), "stratum", "rooms"),
        ),
        Case(
            u,
            "joint_discrete_weights",
            lambda lg: jp(lg).discrete_plot_joint(
                df(), "stratum", "rooms", weights="area", title="Pesos"
            ),
        ),
        Case(
            u,
            "joint_continuous",
            lambda lg: jp(lg).continuous_plot_joint(
                df().dropna(), "area", "price", grid_size=20
            ),
        ),
        Case(
            u,
            "joint_discrete_legacy2",
            lambda lg: lg.joint_plots.discrete_plot_joint(df(), "stratum", "rooms"),
        ),
        Case(
            u,
            "joint_continuous_legacy2",
            lambda lg: lg.joint_plots.continuous_plot_joint(
                df().dropna(), "area", "price", grid_size=20
            ),
        ),
        Case(
            u,
            "conditional",
            lambda lg: lg.conditional_prob.conditional_plot(
                df().dropna(), "stratum", "area", grid_size=20, n_steps=6
            ),
        ),
    ]


def _geo() -> list[Case]:
    u = "geo"
    lat = lambda: df()["latitude"]  # noqa: E731
    lon = lambda: df()["longitude"]  # noqa: E731
    return [
        Case(u, "inside_mask", lambda lg: lg.geo.inside_bbox_mask(lat(), lon())),
        Case(u, "outside_mask", lambda lg: lg.geo.outside_bbox_mask(lat(), lon())),
        Case(u, "count", lambda lg: lg.geo.count_outside_bogota(lat(), lon())),
        Case(
            u,
            "count_custom_box",
            lambda lg: lg.geo.count_outside_bogota(
                lat(), lon(), lg.geo.BBox(4.6, 4.7, -74.12, -74.04)
            ),
        ),
        Case(
            u,
            "single_inside",
            lambda lg: [
                lg.geo.single_bbox_inside(4.65, -74.08, lg.geo.CUNDINAMARCA_BBOX),
                lg.geo.single_bbox_inside(30.0, -74.08, lg.geo.CUNDINAMARCA_BBOX),
            ],
        ),
        Case(
            u,
            "landmark_distances",
            lambda lg: lg.geo.add_landmark_distances(
                df().dropna(subset=["latitude", "longitude"]).head(40),
                datasets.landmarks(),
            ),
        ),
        Case(u, "map_default", lambda lg: lg.map_graph.create_map(df().head(30))),
        Case(
            u,
            "map_labels",
            lambda lg: lg.map_graph.create_map(
                df().head(30),
                name_col="property_type",
                label_col="stratum",
                cluster=False,
            ),
        ),
    ]


def _missing() -> list[Case]:
    return [
        Case(
            "missing", "matrix", lambda lg: lg.missing_data_plot.plot_missing_data(df())
        )
    ]


def _cache() -> list[Case]:
    return [
        Case("cache", "content_hash_frame", lambda lg: lg.cache.content_hash(df())),
        Case(
            "cache",
            "content_hash_mixed",
            lambda lg: lg.cache.content_hash(df()["area"], [1, 2.5], {"k": "v"}),
        ),
    ]


ALL_CASES: list[Case] = [
    *_categorical(),
    *_distribution(),
    *_comparison(),
    *_normality(),
    *_intervals(),
    *_correlation(),
    *_association(),
    *_multicollinearity(),
    *_regression(),
    *_pca(),
    *_evaluation(),
    *_interactive(),
    *_geo(),
    *_missing(),
    *_cache(),
]

CASES: dict[tuple[str, str], Case] = {(c.unit, c.name): c for c in ALL_CASES}
assert len(CASES) == len(ALL_CASES), "duplicate case names"
