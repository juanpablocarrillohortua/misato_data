# Glossary

Domain terms used in misato, and the legacy name each public object replaces.

## Terms

| Term | Meaning |
|---|---|
| **x** | The column whose categories (or bins) form the bars or the horizontal axis. |
| **hue** | A second column that splits each `x` group into one bar or line per level. |
| **by** | A category whose levels are compared side by side on one axis (`boxplot`). |
| **segment** | A column with one small-multiple panel per level (`segmented_bars`). |
| **norm** | Which total a percentage is taken over: each `x` group, each `hue` level / `segment`, or `all`. |
| **labels** | Text written on each bar: `none`, `count`, `pct`, or `both`. |
| **share** | A cell of a frequency table expressed as a percentage of its base total (`_core.tables.shares`). |
| **palette** | The named set of colours every chart reads: `rei` (default, cool blues on white), `misato` (dark) or `asuka` (warm). Chosen with `set_option("palette", ...)`; a chart's `palette=` argument also takes a name, but there it only changes the group colours. |
| **locale** | Language of every text drawn on a figure (`es` by default, `en`). |
| **mode** | How a normality analysis treats the scale: `identity`, `log_scale` (axis only, data untouched) or `log_transformation` (data replaced by log10). |
| **neg_strategy** | What a log transformation does with values <= 0: `shift`, `signed` or `drop`. |
| **report** | A computation result a chart draws, e.g. `NormalityReport`. |
| **kind** | How a column is treated by tests: `categorical`, `discrete` (whole numbers, many values) or `continuous` (`_core.kinds.infer_kind`). |
| **target / features** | The variable explained and the ones tested against it; statistical functions take `(df, target, features)`. |
| **threshold** | Probability above which a classifier predicts the positive class. |
| **fold / outer / inner** | A cross-validation split; with a grid, the search runs in inner folds inside each outer fold (nested CV). |
| **golden** | The captured legacy output a parity test compares against. |

## Legacy → misato

| Legacy | misato |
|---|---|
| `fancy_barplot.fancy_bars(df, x, ...)` | `misato.plots.categorical.bars(df, x)` |
| `fancy_barplot.plot_cat_relation(df, x, hue, ...)` | `misato.plots.categorical.bars(df, x, hue)` |
| `segmented_bars.segmented_bars(..., norm="segmento" / "barra")` | `misato.plots.categorical.segmented_bars(..., norm="segment" / "x")` |
| `fancy_hist.fancy_hist(df, x, ...)` | `misato.plots.distribution.hist(df, x)` |
| `fancy_hist.plot_num_relation(df, x, hue, ...)` | `misato.plots.distribution.hist(df, x, hue)` |
| `category_vs_numeric_plot.plot_faceted_histograms(df, num_col, cat_col)` | `misato.plots.distribution.faceted_hist(df, x, segment)` |
| `bivaraite_boxplot.plot_segmented_boxplot(df, num_col, cat_col, show_points=...)` | `misato.plots.comparison.boxplot(df, x, by, outliers=...)` |
| `triple_plot.normality_report(df, col, ...)` (numbers) | `misato.stats.normality.analyze(df, x).to_dict()` |
| `triple_plot.normality_report(df, col, ...)["fig"]` | `misato.plots.distribution.normality_report(df, x)` |
| `cred_intervals.colas_iguales_exacto / hpdi_exacto / colas_iguales_mcmc / hpdi_mcmc` | `misato.stats.intervals.equal_tail / hpdi / equal_tail_mcmc / hpdi_mcmc` |
| `cred_intervals.credible_intervals(dist, nivel)` | `misato.stats.intervals.credible_intervals(dist, level)` |
| `cred_intervals.credible_intervals(..., plot=True).attrs["fig"]` | `misato.plots.intervals.credible_intervals(dist, level)` |
| `fancy_corr_matrix.fancy_corr_matrix(df, cols, method)` | `misato.plots.correlation.corr_matrix(df, cols, method=)` (matrix: `misato.stats.correlation.matrix`) |
| `corr_vector.plot_target_correlation(df, columns, target_col)` | `misato.plots.correlation.target_correlation(df, target, features)` |
| `mutual_inf_plot.calcular_correlacion(df, target, predictoras, metodo)` | `misato.stats.correlation.with_target(df, target, features, method=, complete_cases=True)` |
| `mutual_inf_plot.calcular_informacion_mutua(...)` | `misato.stats.relevance.mutual_information(...)` |
| `mutual_inf_plot.calcular_score_relevancia(..., pesos)` | `misato.stats.relevance.score(..., weights=)` |
| `mutual_inf_plot.graficar_score_relevancia(df_score, ...)` | `misato.plots.correlation.relevance(score, ...)` |
| `cat_cat_dep.hub_pruebas_cat_cat(df, var_base, vars_cat)` | `misato.stats.association.categorical(df, target, features)` |
| `cat_num_dep.hub_pruebas_num_cat(df, var_num, vars_cat)` | `misato.stats.association.numeric_by_category(df, target, features)` |
| `target_against_features.test_features_against_target(df, feature_variables, target_variable, tipos=)` | `misato.stats.association.against_target(df, target, features, kinds=)` |
| `vif_resume.vif_table(df, target_variable, feature_variables, cache_path=...)` | `misato.cache.cached(...)(misato.diagnostics.multicollinearity.vif)(df, target, features)` |
| `cache.cached(cache_dir=...)` / `cache.content_hash(...)` | `misato.cache.cached(cache_dir=None)` / `misato.cache.content_hash(...)` |
| `fast_OLS.DiagnosticoOLS(modelo)` | `misato.diagnostics.regression.OLSDiagnostics(model)` |
| `.tabla_coeficientes / .coeficientes_significativos / .bondad_ajuste / .prueba_f_global / .error_estandar_residual` | `.coefficients / .significant / .goodness_of_fit / .f_test / .residual_standard_error` |
| `.pruebas_hipotesis / .decisiones / .metricas_influencia / .diagnosticar_influencia_ols(df)` | `.hypothesis_tests / .decisions / .influence_metrics / .influence_table(df)` + `misato.interactive.influence.influence_plot` |
| `.reporte_completo(df, alpha, hc3)` | `.report(df, alpha=, hc3=, plot=True)` → `OLSReport`: `str(report)` is the summary; `.residuals_ax`, `.qq_ax`, `.influence_figure` are the charts (`plot=False`: values only) |
| `.grafico_residuales_vs_ajustados / .grafico_qq` | `misato.plots.diagnostics.residuals_vs_fitted(model) / residual_qq(model)` |
| `pca_plots.plot_scree(model, feature_names, threshold_cum=)` | `misato.plots.diagnostics.scree(model, labels, threshold=)` (+ `misato.diagnostics.pca.explained_variance`, `kaiser_count`) |
| `pca_plots.plot_loadings(model, feature_names, pc_x, pc_y)` | `misato.diagnostics.pca.loadings(model, names)` + `misato.plots.diagnostics.loadings_chart(...)` |
| (new) one object per fitted PCA | `misato.diagnostics.PCADiagnostics(model, names)`: `.explained_variance / .kaiser_count / .loadings / .scree / .loadings_chart / .report(plot=True)` → `PCAReport` |
| `pca_plots.plot_ppca_matrices(W, C_ppca, feature_names)` | `misato.plots.diagnostics.ppca_chart(W, C, names)` (+ `misato.diagnostics.pca.ppca_matrices`) |
| `evaluador_cv.EvaluadorCV(pipeline, X_train, y_train, umbral, grupos)` | `misato.evaluation.cross_validation.CVEvaluator(pipeline, x, y, threshold, groups)` |
| `.evaluar_cv / .resumen_metricas / .frecuencia_variables / .coeficientes / .pseudo_r2 / .bootstrap_ic / .ajustar_final` | `.evaluate / .metrics_summary / .feature_frequency / .coefficients / .pseudo_r2 / .bootstrap_ci / .fit_final` |
| `.mejores_parametros(estabilidad=False / True)` | `.best_params() / .stability()` |
| `.curvas_pr / .curva_umbral / .comparar_train_test / .matriz_confusion / .grafico_conjuntos / .grafico_parametros` | `misato.plots.evaluation.pr_curves / threshold_curve / train_test_chart / confusion_chart / sets_chart / params_chart` |
| `join_plots / joint_plots .discrete_plot_joint(df, x_col, y_col, weights=)` | `misato.interactive.joint.discrete_joint(df, x, y, weights)` (table: `misato.stats.probability.joint_distribution`) |
| `join_plots / joint_plots .continuous_plot_joint(df, x_col, y_col)` | `misato.interactive.joint.continuous_joint(df, x, y)` (grid: `misato.stats.probability.joint_density`) |
| `conditional_prob.conditional_plot(df, given_col, free_col)` | `misato.interactive.conditional.conditional_surface(df, given, free)` (slices: `misato.stats.probability.conditional_density`) |
| `geo.BBox / CUNDINAMARCA_BBOX` | `misato.geo.regions.BBox / CUNDINAMARCA` |
| `geo.inside_bbox_mask / outside_bbox_mask / single_bbox_inside / count_outside_bogota` | `misato.geo.checks.inside_bbox_mask / outside_bbox_mask / point_inside / count_outside` |
| `geo.add_landmark_distances(df_houses, df_landmarks)` | `misato.geo.distances.landmark_distances(df, landmarks)` |
| `map_graph.create_map(df, latitude_col, longitude_col, name_col, label_col)` / `show_map` | `misato.geo.maps.create_map(df, lat, lon, name=, label=)` / `show_map` |
| `missing_data_plot.plot_missing_data(df)` | `misato.plots.missing.missing_matrix(df)` |
