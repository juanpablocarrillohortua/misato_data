"""Regression diagnostics for fitted statsmodels OLS results.

Layer: computation.

Will run residual normality, heteroscedasticity (Breusch-Pagan),
specification (RESET), autocorrelation (Durbin-Watson) and influence checks
and summarise them.

Absorbs: ``DiagnosticoOLS`` (fast_OLS); its charts move to
:mod:`misato.plots.diagnostics`.
"""
