# misato

Exploratory data analysis, statistical tests and model diagnostics for pandas
DataFrames, with one consistent look and one consistent way of calling things.

> **Status:** alpha (0.1.1). Ported from the original notebook helpers;
> every public function is checked against their output (`tests/parity/`).

## Install

```sh
pip install misato                  # core: static plots, stats, diagnostics
pip install "misato[interactive]"   # + plotly charts
pip install "misato[geo]"           # + folium maps
pip install "misato[ml]"            # + scikit-learn (mutual information, CV evaluation)
pip install "misato[all]"           # everything
```

Python 3.11 or newer.

## Tour notebook

[`examples/misato_tour.ipynb`](https://github.com/juanpablocarrillohortua/misato_data/blob/main/examples/misato_tour.ipynb) shows every
public function once, on seaborn's penguins dataset, with the smallest call
that does something useful.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/juanpablocarrillohortua/misato_data/blob/main/examples/misato_tour.ipynb)

## Usage

```python
import misato as ms

ms.plots.hist(df, "area")                                  # histogram
ms.plots.bars(df, "property_type", "is_popular", pct=True)  # grouped bars
ms.plots.normality_report(df, "price", log_transformation=True)

report = ms.stats.normality.analyze(df, "area")
report.test.p_value, report.test.is_normal

tests = ms.stats.association.against_target(
    df, "is_popular", ["area", "stratum", "property_type"]
)
vif = ms.diagnostics.vif(df.dropna(), "price", ["area", "rooms", "stratum"])

ols = ms.diagnostics.OLSDiagnostics(model).report(fitted_rows)  # model: sm.OLS(...).fit()
print(ols)                        # R², F, RSE, test decisions, influence counts
ols.residuals_ax, ols.qq_ax, ols.influence_figure  # the charts it drew
pca = ms.diagnostics.PCADiagnostics(fitted_pca, feature_names).report()
pca.variance, pca.scree_axes, pca.loadings_axes

with ms.option_context(locale="en"):  # figure text in English (default "es")
    ms.plots.boxplot(df, "area", "property_type")
```

Charts take the DataFrame first, then column names, and return the
matplotlib `Axes` (or the panels / figure for multi-panel charts), so you can
keep customising them or draw into your own figure with `ax=`. Statistics
return DataFrames or small result objects. Colours, sizes, thresholds and
the text drawn on figures come from `misato.config`, so you only pass them
when you want something different. Nothing prints, shows or changes global
matplotlib settings: reports that draw keep their charts on the result
(`plot=False` skips them).

Slow results can be cached on disk by content:

```python
from misato.cache import cached

cached_vif = cached(cache_dir="cache")(ms.diagnostics.vif)
```

## Modules

| Module | What it is for |
|---|---|
| `misato.config` | Options, theme, colour palettes, thresholds and the text shown on figures |
| `misato.stats` | Normality, association between variables, correlation, relevance, credible intervals |
| `misato.diagnostics` | Multicollinearity (VIF), OLS regression diagnostics, PCA |
| `misato.evaluation` | Cross-validated evaluation of classifiers |
| `misato.plots` | Static charts: distributions, categories, comparisons, correlation, missing data |
| `misato.interactive` | Interactive 3D joint and conditional plots, influence chart |
| `misato.geo` | Coordinate checks, distances to landmarks, maps |
| `misato.cache` | Disk cache for slow computations |

## Development

```sh
pip install -e ".[dev]"
pytest                    # behaviour, parity and architecture tests
ruff check src tests
mypy
```

`docs/glossary.md` lists the domain terms and maps every function of the
original helpers to its misato name; `tests/parity/DIFFERENCES.md` records
every intentional difference from their output.

## License

MIT
