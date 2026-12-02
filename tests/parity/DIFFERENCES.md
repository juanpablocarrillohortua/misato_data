# Parity ledger

Goldens in `golden/` were captured from the legacy helpers
(`initial_set_(intended_to_discard)/`, since deleted) by
`tools/parity/capture.py`, on the fixtures in `tests/fixtures/datasets.py`.
Parity means **the same data and the same text**: tables, dicts and numbers
are equal (floats to `rtol=1e-9`), charts draw the same values and the same
Spanish text. Colours, fonts and sizes are not compared.

The goldens were captured on Windows; the comparison holds on any platform
and supported dependency version by comparing values, never bit patterns:
plotly binary arrays are decoded and compared as numbers, a rounded
negative zero (`-0.00`) reads as `0.00`, PCA components are aligned in sign
with the golden (a component is only defined up to sign), and two units
widen `rtol` to the precision their algorithm has: normality statistics to
`1e-6` (scipy's tests are not bit-stable across versions) and the exact
HPDI to `1e-4` (an L-BFGS-B minimum). `tests/parity/test_fingerprint.py`
pins that real differences still fail.

Everything below is a deliberate difference between legacy and `misato`.

## Across the package

| Difference | Reason |
|---|---|
| Charts never call `plt.show()`; they return the Axes / Figure | The caller decides when to show; tests and scripts stay headless |
| No `sns.set_theme` / `rcParams` mutation; style is applied in a scoped `rc_context` | Importing or calling misato must not change global state |
| No `IPython.display` / `print` side effects; methods return what they used to print | Results are values the caller can use |
| Public identifiers, result columns and dict keys are English | One naming convention; each test maps legacy names explicitly |
| Colours and fonts come from `config/` | One theme instead of seven palettes |

## Volatile in the legacy itself (normalised before comparing)

| Case | What varies | How the test compares |
|---|---|---|
| `comparison/boxplot_*` | seaborn strip-plot jitter is unseeded | the dots are reduced to the sorted values beyond their own box's whiskers |
| `evaluation/*` | `fit_time` / `score_time` columns and the times printed in the summary | timing columns and lines are dropped |

## Per unit

Each unit appends its own rows here when it lands.

### categorical (`fancy_barplot`, `segmented_bars` → `misato.plots.categorical`)

| Difference | Reason |
|---|---|
| `fancy_bars` and `plot_cat_relation` are one function, `bars(df, x, hue=None)` | One calling contract; the grouped form is the `hue` case |
| `segmented_bars(norm=)` takes `"segment"` / `"x"` / `"all"` instead of `"segmento"` / `"barra"` / `"all"` | English identifiers; `"x"` matches `bars(norm="x")` (each category sums 100%) |
| `tight_layout()` only runs on a figure misato created | Legacy re-laid out the caller's figure when an `ax` was passed |
| Grouped bars are drawn with `ax.bar` plus an explicit legend instead of `sns.barplot` | One bar primitive for all three charts; same geometry, labels and legend text |
| Error messages are English and name the bad value; a missing column raises `KeyError` with suggestions | Consistent validation in `_core/validation.py` |

### distribution (`fancy_hist`, `category_vs_numeric_plot` → `misato.plots.distribution`)

| Difference | Reason |
|---|---|
| `fancy_hist` and `plot_num_relation` are one function, `hist(df, x, hue=None)` | Same contract as `bars` |
| A non-numeric column raises `TypeError` (was `ValueError`) | It is a wrong type, not a wrong value |
| `plot_faceted_histograms(df, num_col, cat_col)` is `faceted_hist(df, x, segment)` and returns the panels (was `None` after `plt.show()`) | Callers can keep styling the panels |
| Faceted tick labels are not compared | Legacy `sns.set_theme()` enlarged fonts globally, so fewer ticks fit; bars, KDE lines, titles and axis labels match |
| With `hue`, a bin's share is `(count / total) * 100` (was `count * 100 / total`) | One percentage helper (`_core.tables.shares`); differs by at most one ulp |

### capture

Each legacy case now runs after `matplotlib.rcdefaults()`: legacy modules
call `sns.set_theme` globally, which otherwise leaked into every later
golden.

### comparison (`bivaraite_boxplot` → `misato.plots.comparison`)

| Difference | Reason |
|---|---|
| `plot_segmented_boxplot(df, num_col, cat_col, show_points=, x_rotation=)` is `boxplot(df, x, by, outliers=, rot=)`; it returns the Axes and accepts `ax=` | Same contract as every chart; legacy returned `None` after `plt.show()` |
| Only the outliers (beyond `WHISKER_IQR` = 1.5 IQR) are drawn, as dots in their box's colour, instead of every value in grey | Every value hid the boxes; the outliers are what the dots were for. Parity compares the legacy points beyond the whiskers with the new dots, by value |
| Dot jitter is seeded (`random_state=0`) with its own generator; numpy's global RNG is untouched | Legacy jitter was unseeded, so the chart changed on every call |
| `orient` is passed to seaborn, and boxes are centred on their level (`dodge=False`) | **Legacy bug fixed:** with a numeric `by` (`boxplot_h_nopoints`, `stratum`) seaborn guessed a vertical chart and drew one box per *price*; a `category`-dtype `by` had its boxes shifted off their ticks. That case's golden records the bug, so only its titles, axis labels and legend are compared |

### normality (`triple_plot` → `misato.stats.normality` + `misato.plots.distribution.normality_report`)

| Difference | Reason |
|---|---|
| One legacy call returned the statistics and the figure; now `stats.normality.analyze(df, x)` returns a `NormalityReport` (`.to_dict()` gives the legacy keys) and `plots.distribution.normality_report(df, x)` returns the `Figure` | Computation never imports matplotlib; the chart draws the report |
| The figure is no longer closed inside the call, and `show=` is gone | Same as every chart: the caller decides |
| An unknown `test` raises `ValueError` listing the registered tests (`'auto'` is still accepted) | Tests are a registry (`_core/registry.py`) |
| A transform-label field is named `data` instead of `values` | `.values` reads as the pandas attribute |
| The goldens compare the full panel: figures returned inside a result are fingerprinted in place | The legacy closed its figure, so the open-figure list was empty |

### intervals (`cred_intervals` → `misato.stats.intervals` + `misato.plots.intervals`)

| Difference | Reason |
|---|---|
| Functions are English: `equal_tail`, `hpdi`, `equal_tail_mcmc`, `hpdi_mcmc`; `nivel` is `level` | English identifiers |
| The table uses `source`/`kind`/`level`/`lower`/`upper`/`width` with values `exact`/`mcmc` and `equal_tail`/`hpdi`; the figure shows the localised labels | Data is locale-independent; text is translated |
| `credible_intervals(plot=True)` stored the figure in `df.attrs["fig"]`; now `plots.intervals.credible_intervals(dist, level)` returns the `Figure` | Computation never draws |
| A `level` outside (0, 1) raises `ValueError` | Legacy returned NaN bounds silently |
| The fingerprint compares figures stored in a DataFrame's `attrs` | `assert_frame_equal` ignores attrs |

### correlation (`fancy_corr_matrix`, `corr_vector`, `mutual_inf_plot` → `misato.stats.correlation`, `misato.stats.relevance`, `misato.plots.correlation`)

| Difference | Reason |
|---|---|
| The two "correlation with target" functions are one, `stats.correlation.with_target(df, target, features, complete_cases=)`; `corr_vector` used pairwise rows, `calcular_correlacion` complete cases | Same computation, one flag for the only difference |
| `plot_target_correlation(df, columns, target_col)` is `plots.correlation.target_correlation(df, target, features)` and returns the Axes (was `(fig, ax)`) | One calling contract |
| `graficar_score_relevancia(...)` is `plots.correlation.relevance(score)`, returns the Axes, never calls `show()` | Same |
| `analizar_relevancia_caracteristicas` is gone: `stats.relevance.score(...)` then `plots.correlation.relevance(score)` | Computation and drawing are separate calls |
| Result names are English: series `correlation` / `mutual_information`; score columns `correlation`, `mutual_information`, `correlation_scaled`, `mi_scaled`, `score` | English identifiers |
| `target` has no default (legacy defaulted to `"is_popular"`) | That was the dataset of the original project |
| A non-numeric target raises `TypeError` | Consistent with the other numeric checks |
| Relevance needs the `ml` extra; a missing scikit-learn raises `ImportError` naming it | Optional dependencies are lazy |

### association (`cat_cat_dep`, `cat_num_dep`, `target_against_features` → `misato.stats.association`)

| Difference | Reason |
|---|---|
| `hub_pruebas_cat_cat(df, var_base, vars_cat)` is `categorical(df, target, features)`; `hub_pruebas_num_cat(df, var_num, vars_cat)` is `numeric_by_category(df, target, features)`; `test_features_against_target(df, feature_variables, target_variable)` is `against_target(df, target, features)` | One argument order: data, target, features |
| The numeric-across-groups path, group normality rule and both post-hoc procedures exist once (legacy copied them between two files) | One decision in one place |
| Result columns are English (see `tests/parity/test_association.py` for the exact map); kinds are `categorical` / `discrete` / `continuous` and `kinds=` replaces `tipos=` | English identifiers |
| Text cells (test names, decisions, conclusions, post-hoc) come from the locale; Spanish by default, so values are unchanged | User-facing text lives in locales |
| A missing column raises `KeyError` (legacy: `ValueError` in the target hub) | Consistent validation |
| Group normality catches only `ValueError` from scipy (legacy caught every `Exception`) | A broad except hides real bugs |
| Kept as in legacy: `against_target` computes Cramér's V from the Yates-corrected chi-square on 2x2 tables, while `categorical` uses the uncorrected one | Parity; both behaviours are documented, not silently changed |

### multicollinearity and cache (`vif_resume`, `cache` → `misato.diagnostics.multicollinearity`, `misato.cache`)

| Difference | Reason |
|---|---|
| `vif_table(df, target_variable, feature_variables, cache_path, refresh, verbose)` is `vif(df, target, features)`; its private pickle cache is gone, wrap it with `misato.cache.cached` instead | One caching mechanism for the package |
| Columns are `variable`, `vif`, `dropped`, `high` (legacy `Variable`, `VIF`, `descartada`, `alto`) | English identifiers |
| Zero-variance, rank-deficiency and condition-index notices are `UserWarning`s, not `print` | Callers can filter or escalate them |
| `cached` logs to the `misato.cache` logger instead of printing; `cache_dir` defaults to the `cache_dir` option | No print side effects |
| `condition_index(df, features)` is public | It is a diagnostic in its own right |
| `content_hash` is byte-identical to the legacy one | Existing cache files stay valid |
| `high` flags VIF > 5 (`VIF_HIGH`; legacy `VIF_ALTO` was 10). The fixtures have no VIF between 5 and 10, so parity is unaffected | Stricter rule of thumb: the legacy notes already call VIF 5-10 appreciable collinearity |

### regression (`fast_OLS` → `misato.diagnostics.regression`, `misato.plots.diagnostics`, `misato.interactive.influence`)

| Difference | Reason |
|---|---|
| `DiagnosticoOLS` is `OLSDiagnostics`; methods are English (`coefficients`, `significant`, `goodness_of_fit`, `f_test`, `residual_standard_error`, `hypothesis_tests`, `decisions`, `influence_metrics`, `influence_table`) | English identifiers |
| No method prints or calls `display()`; `mostrar=` is gone. The values that used to be printed are the returned values | Results are values |
| The residual charts are `plots.diagnostics.residuals_vs_fitted(model)` / `residual_qq(model)` returning Axes | Computation never draws |
| The plotly influence chart is `interactive.influence.influence_plot(check)` and returns the figure instead of calling `show()` | Same |
| `reporte_completo(df)` is `report(df, alpha=, hc3=, plot=True)`: it returns a frozen `OLSReport` (tables and values as attributes) instead of printing, and `str(report)` is the legacy printout, line for line. It draws the same charts and keeps them on the report (`residuals_ax`, `qq_ax`, `influence_figure`) instead of showing them; `plot=False` computes values only | Results are values; nothing is shown |
| The residual chart and its Q-Q plot are two panels of one figure (`plots.diagnostics.ols_report`), not two figures; parity compares the panels in order | One report, one figure |
| Influence columns are `studentized_residual`, `leverage`, `cooks_distance` (both in `influence_metrics` and `influence_table`, which now share one computation and one set of limits) | Legacy computed the same measures twice under two naming schemes |
| `influence_metrics` returns a named tuple `(table, outliers_y, high_leverage, influential)` | Self-describing; still unpacks like the legacy tuple |
| A non-model argument raises `TypeError` | Validation at the boundary |

### pca (`pca_plots` → `misato.diagnostics.pca`, `misato.plots.diagnostics`)

| Difference | Reason |
|---|---|
| `plot_scree(model, feature_names, threshold_cum=)` is `plots.diagnostics.scree(model, labels, threshold=)` and returns the axes (was `(fig, axes)`) | One calling contract |
| `plot_scree` printed component-selection advice and the Kaiser count; the count is `diagnostics.pca.kaiser_count(model)`, the advice text is gone | Results are values, not prints |
| `plot_loadings(...)` returned `(loadings, (fig, axes))`; now `diagnostics.pca.loadings(model, names)` and `plots.diagnostics.loadings_chart(model, names, pc_x=, pc_y=)` | Computation and drawing are separate |
| `plot_ppca_matrices(W, C, names)` is `plots.diagnostics.ppca_chart(W, C, names)`; the labelled matrices are `diagnostics.pca.ppca_matrices` | Same |
| An unknown `pc_x` / `pc_y` raises `KeyError` naming the components | Legacy failed inside pandas |
| `diagnostics.pca.explained_variance(model)` exposes the table the scree draws | It is a result in its own right |
| New `diagnostics.pca.PCADiagnostics(model, names)` bundles the tables and both charts (`.scree`, `.loadings_chart`, `.report(plot=True)` → `PCAReport`); its scree labels are the component names, and it is checked against the same goldens | One object per fitted model, like `OLSDiagnostics` |

### evaluation (`evaluador_cv` → `misato.evaluation.cross_validation`, `misato.plots.evaluation`)

| Difference | Reason |
|---|---|
| `EvaluadorCV(pipeline, X_train, y_train, umbral, grupos, ..., pickle=, dir_cache=)` is `CVEvaluator(pipeline, x, y, threshold, groups, ..., cache_dir=)`; the `pickle` alias is gone | English identifiers; one way to say it |
| The cache goes through `misato.cache.cached` (label `cv`); `cache_dir` defaults to the `cache_dir` option instead of `<repo>/data/cache_cv` | One caching mechanism; no repository-relative paths in a package |
| Methods: `evaluate(refit=)`, `metrics_summary`, `feature_frequency`, `coefficients`, `pseudo_r2`, `bootstrap_ci`, `threshold_tradeoff`, `train_test`, `confusion`, `best_params`, `stability`, `fit_final` | English identifiers |
| Nothing prints. `metrics_summary` and `pseudo_r2` return their table (legacy `resumen_metricas` printed and returned `None`); `best_params(stability=True)`'s printed summary is `stability()`'s tables | Results are values |
| Charts are functions of an evaluated `CVEvaluator` in `plots.evaluation`: `pr_curves`, `threshold_curve`, `train_test_chart`, `confusion_chart`, `sets_chart`, `params_chart` | Computation never draws |
| `curva_umbral` stored `k_intersect`; now `crossing(ev.threshold_tradeoff())` returns `(k, value)` | A result, not hidden state |
| `comparar_train_test` stored the table in `train_test`; now `train_test()` returns it and `train_test_chart` draws it | Same |
| Result columns are English (`count`, `pct`, `coef_mean`, `aor`, `estimate`, `ci_lower`, ...; see `tests/parity/test_evaluation.py`) | English identifiers |
| `metrics_summary` parity is checked by formatting the returned table the legacy way and comparing it to the captured printout | The legacy only printed it |
| Process note: this unit's implementation was written before its tests (the goldens predate both) | Logged deviation from TDD |

### interactive (`join_plots`, `joint_plots`, `conditional_prob` → `misato.stats.probability`, `misato.interactive.joint`, `misato.interactive.conditional`)

| Difference | Reason |
|---|---|
| `join_plots.py` and `joint_plots.py` (the latter an unweighted copy) are one module; both files' goldens are matched by it | One implementation |
| `discrete_plot_joint(df, x_col, y_col, weights)` / `continuous_plot_joint(...)` / `conditional_plot(df, given_col, free_col)` are `discrete_joint(df, x, y, weights)` / `continuous_joint(df, x, y)` / `conditional_surface(df, given, free)` and return the figure instead of calling `show()` | The caller decides when to show |
| The densities and the joint table are computed in `stats.probability` (`joint_distribution`, `joint_density`, `conditional_density`) | Computation never draws |

### geo (`geo`, `map_graph` → `misato.geo.regions`, `checks`, `distances`, `maps`)

| Difference | Reason |
|---|---|
| **Bug fixed:** `single_bbox_inside` used strict inequalities, so a point on the box edge was outside, while `inside_bbox_mask` (and the README) count edges as inside; `point_inside` now includes edges. Reproduced by `tests/test_geo/test_geo.py::test_edges_count_as_inside_for_masks_and_single_points` | One rule for one question |
| `count_outside_bogota` is `count_outside`; `CUNDINAMARCA_BBOX` is `regions.CUNDINAMARCA` | Generic names; the region is a preset |
| `add_landmark_distances(df_houses, df_landmarks)` is `distances.landmark_distances(df, landmarks)`; the haversine core is the public `nearest_km` | English, reusable |
| `create_map(df, latitude_col, longitude_col, name_col, label_col)` is `maps.create_map(df, lat, lon, *, name=, label=)` | Shorter keyword names |
| Missing columns raise `KeyError` before folium is touched | Validation at the boundary |

### missing (`missing_data_plot` → `misato.plots.missing`)

| Difference | Reason |
|---|---|
| `plot_missing_data(df)` is `missing_matrix(df, title=None)` and returns the matrix Axes (was `None` after `plt.show()`) | One calling contract |
| The broad `except Exception` fallback to a hand-drawn `imshow` is gone; a missingno failure now raises | A guard that hides the crash is not a fix |

### public surface

| Difference | Reason |
|---|---|
| `stats.normality.normality` is `stats.normality.analyze`, `stats.relevance.relevance` is `stats.relevance.score`, `interactive.conditional.conditional` is `conditional_surface` | A function named like its module would shadow it when re-exported |
| `import misato` loads subpackages on first use; `misato.plots`, `misato.diagnostics`, `misato.geo` and `misato.interactive` re-export their main functions | Light import, short call paths |
