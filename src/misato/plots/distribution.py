"""Distribution of a numeric variable.

Layer: rendering.

Will draw histograms (alone, split by a hue, or faceted by a category) and
the three-panel normality report (histogram, boxplot, Q-Q) whose test comes
from :mod:`misato.stats.normality`.

Absorbs: ``fancy_hist`` and ``plot_num_relation`` (fancy_hist),
``plot_faceted_histograms`` (category_vs_numeric_plot) and the chart part of
``normality_report`` (triple_plot).
"""
