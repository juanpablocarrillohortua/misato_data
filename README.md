<a id="readme-top"></a>

# misato

Exploratory data analysis, statistical tests and model diagnostics for pandas
DataFrames, with one consistent look and one consistent way of calling things.

[![PyPI][pypi-badge]][pypi-url]
[![Python][python-versions-badge]][pypi-url]
[![License][license-badge]][license-url]
[![Open In Colab][colab-badge]][colab-url]

**New here?** The [tour notebook][tour-url] shows every function once, on
seaborn's penguins dataset. [Open it in Colab][colab-url] to run it without
installing anything.

![Four misato charts on the penguins dataset: a histogram with density curves by species, a boxplot with outliers, a correlation matrix and PCA loadings][showcase]

<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About the project</a>
      <ul>
        <li><a href="#built-with">Built with</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li>
      <a href="#usage">Usage</a>
      <ul>
        <li><a href="#palettes">Palettes</a></li>
        <li><a href="#modules">Modules</a></li>
      </ul>
    </li>
    <li><a href="#example">Example</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
  </ol>
</details>

## About the project

misato started as a folder of notebook helpers for exploring data: histograms,
boxplots, normality checks, association tests, regression and PCA
diagnostics, cross-validated classifiers. It is now a package, with the same
results and one set of rules:

- **One calling convention.** Charts take the DataFrame first, then column
  names, and return the matplotlib `Axes` (or the panels or figure of a
  multi-panel chart), so you can keep customising them or draw into your own
  figure with `ax=`. Statistics return DataFrames or small result objects.
- **Settings in one place.** Colours, sizes, thresholds and the text drawn on
  figures live in `misato.config`. Pass them only when you want something
  different.
- **No surprises.** Nothing prints, shows or changes global matplotlib
  settings. Reports that draw keep their charts on the result (`plot=False`
  skips them).
- **Checked against the original.** Every public function is compared with
  the output of the original helpers (`tests/parity/`). Every intentional
  difference is recorded in `tests/parity/DIFFERENCES.md`.

> **Status:** alpha (0.2.0 on PyPI).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Built with

[![Python][python-badge]][python-url]
[![pandas][pandas-badge]][pandas-url]
[![NumPy][numpy-badge]][numpy-url]
[![Matplotlib][matplotlib-badge]][matplotlib-url]
[![seaborn][seaborn-badge]][seaborn-url]
[![SciPy][scipy-badge]][scipy-url]
[![statsmodels][statsmodels-badge]][statsmodels-url]
[![scikit-learn][sklearn-badge]][sklearn-url]
[![Plotly][plotly-badge]][plotly-url]
[![folium][folium-badge]][folium-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Getting started

### Prerequisites

Python 3.11 or newer.

### Installation

```sh
pip install misato                  # core: static plots, stats, diagnostics
pip install "misato[interactive]"   # + plotly charts
pip install "misato[geo]"           # + folium maps
pip install "misato[ml]"            # + scikit-learn (mutual information, CV evaluation)
pip install "misato[all]"           # everything
```

In Google Colab, run `%pip install "misato[all]"`. misato installs without
upgrading anything Colab pins.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Usage

```python
import seaborn as sns
import misato as ms

penguins = sns.load_dataset("penguins")
ms.set_option("locale", "en")  # figure text in English (default "es")

# Charts
ms.plots.hist(penguins, "flipper_length_mm", "species", kde=True)
ms.plots.boxplot(penguins, "body_mass_g", "species")  # outliers as dots
ms.plots.bars(penguins, "species", "island", pct=True)
ms.plots.normality_report(penguins, "body_mass_g")

# Statistics
report = ms.stats.normality.analyze(penguins, "body_mass_g")
report.test.p_value, report.test.is_normal
tests = ms.stats.association.against_target(
    penguins, "species", ["island", "body_mass_g", "flipper_length_mm"]
)

# Model diagnostics
vif = ms.diagnostics.vif(penguins.dropna(), "body_mass_g", ["bill_length_mm", "flipper_length_mm"])
ols = ms.diagnostics.OLSDiagnostics(model).report(rows)  # model: a fitted sm.OLS
print(ols)  # R², F, RSE, test decisions, influence counts
ols.residuals_ax, ols.qq_ax, ols.influence_figure  # the charts it drew
```

Slow results can be cached on disk by content:

```python
from misato.cache import cached

cached_vif = cached(cache_dir="cache")(ms.diagnostics.vif)
```

### Palettes

Three palettes, named after the Evangelion pilots:

- `rei`: cool blues on white, the default;
- `misato`: dark;
- `asuka`: warm.

```python
ms.set_option("palette", "misato")         # every chart from now on
with ms.option_context(palette="asuka"):   # only inside the block
    ms.plots.boxplot(penguins, "body_mass_g", "species")
ms.plots.bars(penguins, "species", "island", palette="asuka")  # group colours only
```

### Modules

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

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Example

[`examples/misato_tour.ipynb`][tour-url] shows every public function once,
with the smallest call that does something useful, and the three palettes
side by side. It is saved with its outputs, so it reads on GitHub without
running.

[![Open In Colab][colab-badge]][colab-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Contributing

Contributions are welcome. [CONTRIBUTING.md][contributing-url] explains:

- how to set up the development environment;
- the commit format;
- the checks a change must pass;
- the few architecture rules that keep the package consistent.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## License

MIT. See [LICENSE][license-url].

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- LINKS -->
[showcase]: https://raw.githubusercontent.com/juanpablocarrillohortua/misato_data/main/docs/images/showcase.png
[tour-url]: https://github.com/juanpablocarrillohortua/misato_data/blob/main/examples/misato_tour.ipynb
[colab-badge]: https://colab.research.google.com/assets/colab-badge.svg
[colab-url]: https://colab.research.google.com/github/juanpablocarrillohortua/misato_data/blob/main/examples/misato_tour.ipynb
[contributing-url]: https://github.com/juanpablocarrillohortua/misato_data/blob/main/CONTRIBUTING.md
[license-url]: https://github.com/juanpablocarrillohortua/misato_data/blob/main/LICENSE
[pypi-badge]: https://img.shields.io/pypi/v/misato
[pypi-url]: https://pypi.org/project/misato/
[python-versions-badge]: https://img.shields.io/pypi/pyversions/misato
[license-badge]: https://img.shields.io/pypi/l/misato
[python-badge]: https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/
[pandas-badge]: https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white
[pandas-url]: https://pandas.pydata.org/
[numpy-badge]: https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white
[numpy-url]: https://numpy.org/
[matplotlib-badge]: https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge
[matplotlib-url]: https://matplotlib.org/
[seaborn-badge]: https://img.shields.io/badge/seaborn-4C72B0?style=for-the-badge
[seaborn-url]: https://seaborn.pydata.org/
[scipy-badge]: https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white
[scipy-url]: https://scipy.org/
[statsmodels-badge]: https://img.shields.io/badge/statsmodels-4051B5?style=for-the-badge
[statsmodels-url]: https://www.statsmodels.org/
[sklearn-badge]: https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white
[sklearn-url]: https://scikit-learn.org/
[plotly-badge]: https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white
[plotly-url]: https://plotly.com/python/
[folium-badge]: https://img.shields.io/badge/folium-77B829?style=for-the-badge&logo=leaflet&logoColor=white
[folium-url]: https://python-visualization.github.io/folium/
