"""Credible intervals for a ``scipy.stats`` distribution.

Layer: computation.

Will compute equal-tailed and highest-posterior-density intervals, exactly
and by Monte Carlo, and return them as a table.

Absorbs: ``colas_iguales_exacto``, ``hpdi_exacto``, ``colas_iguales_mcmc``,
``hpdi_mcmc`` and the table part of ``credible_intervals``
(cred_intervals).
"""
