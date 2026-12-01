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
| **locale** | Language of every text drawn on a figure (`es` by default, `en`). |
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
| `bivaraite_boxplot.plot_segmented_boxplot(df, num_col, cat_col, ...)` | `misato.plots.comparison.boxplot(df, x, by)` |
