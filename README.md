# misato

Exploratory data analysis, statistical tests and model diagnostics for pandas
DataFrames, with one consistent look and one consistent way of calling things.

> **Status:** pre-alpha. The package structure is in place; functionality is
> being ported in.

## Install

```sh
pip install misato                  # core: static plots, stats, diagnostics
pip install "misato[interactive]"   # + plotly charts
pip install "misato[geo]"           # + folium maps
pip install "misato[ml]"            # + scikit-learn (mutual information, CV evaluation)
pip install "misato[all]"           # everything
```

Python 3.11 or newer.

## Usage (planned API)

```python
import misato as ms

ms.plots.hist(df, "price")
ms.stats.normality(df, "price")
ms.diagnostics.vif(df, target="price")

ms.set_option("locale", "en")       # figure text in English (Spanish by default)
```

Every chart takes the DataFrame first, then column names, and returns the
matplotlib `Axes`, so you can keep customising it or place it in your own
figure with `ax=`. Colours, fonts and thresholds come from the configuration,
so you only pass them when you want something different.

## Modules

| Module | What it is for |
|---|---|
| `misato.config` | Options, theme, colour palettes, thresholds and the text shown on figures |
| `misato.stats` | Normality, association between variables, correlation, relevance, credible intervals |
| `misato.diagnostics` | Multicollinearity (VIF), OLS regression diagnostics, PCA |
| `misato.evaluation` | Cross-validated evaluation of classifiers |
| `misato.plots` | Static charts: distributions, categories, comparisons, correlation, missing data |
| `misato.interactive` | Interactive 3D joint and conditional plots |
| `misato.geo` | Coordinate checks, distances to landmarks, maps |
| `misato.cache` | Disk cache for slow computations |

## Development

```sh
pip install -e ".[dev]"
pytest
ruff check src tests
mypy
```

## License

MIT
