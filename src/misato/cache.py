"""Disk cache for slow computations: the package's only caching mechanism.

Layer: utility (depends on ``config`` only).

Will provide the ``@cached`` decorator, keyed on the *content* of its
arguments (DataFrames hashed by values, labels and dtypes, not by block
layout) plus any watched source files. The cache directory comes from the
``cache_dir`` option.

Absorbs: ``cache.py``, the ``CACHE_VERSION`` handling of ``vif_resume.py``
and the ``DIR_CACHE`` handling of ``evaluador_cv.py``.
"""
