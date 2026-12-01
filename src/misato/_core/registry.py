"""Name-to-strategy registry for interchangeable algorithms.

Layer: core.

Will let statistical tests and measures register under a name (for example
``"shapiro"``, ``"dagostino"``, ``"ks"``, ``"chi2"``, ``"kruskal"``,
``"spearman"``) so public functions select them with a string, ``"auto"``
resolves through one rule, and adding a method means adding one class.
"""
