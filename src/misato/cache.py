"""Disk cache for slow computations: the package's only caching mechanism.

Layer: utility (depends on ``config`` only).

``cached`` stores a function's return value in a ``.pkl`` file and loads it
back when the function is called again with the same inputs. DataFrames
and Series are hashed by content, so a frame loaded from a pickle hits the
same entry as the frame it was saved from.
"""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

import joblib
import pandas as pd

from misato.config import get_option

log = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


def _content(obj: Any) -> Any:
    """Replace pandas objects by their values, so equal data hashes equal.

    ``joblib.hash`` pickles a DataFrame's internal block layout, which differs
    between a frame just computed and the same frame loaded from a ``.pkl``.
    Hashing values, labels and dtypes keeps the key stable.
    """
    if isinstance(obj, pd.DataFrame | pd.Series):
        frame = obj.to_frame() if isinstance(obj, pd.Series) else obj
        return (
            type(obj).__name__,
            list(frame.columns),
            [str(t) for t in frame.dtypes],
            pd.util.hash_pandas_object(frame, index=True).to_numpy(),
        )
    if isinstance(obj, list | tuple):
        return type(obj)(_content(o) for o in obj)
    if isinstance(obj, dict):
        return {k: _content(v) for k, v in obj.items()}
    return obj


def content_hash(*objs: Any) -> str:
    """``joblib.hash`` of ``objs``, with DataFrames and Series hashed by content."""
    return str(joblib.hash(_content(objs)))


def _source(func: Callable[..., Any]) -> str:
    """The function's source, or its qualified name when there is none."""
    try:
        return inspect.getsource(func)
    except (OSError, TypeError):
        return f"{func.__module__}.{func.__qualname__}"


def cached(
    *,
    cache_dir: str | Path | None = None,
    watch: Iterable[str | Path] = (),
    label: str | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Cache the return value of the decorated function on disk.

    The result goes to ``<cache_dir>/<label>_<key>.pkl``; the key hashes the
    function's source, every argument and the bytes of each file in
    ``watch``. Change any of them and the next call recomputes; change them
    back and the older file is found again. ``cache_dir`` defaults to the
    ``cache_dir`` option. Call the decorated function with
    ``force_rerun=True`` to recompute and overwrite, e.g. after editing a
    helper it calls (helpers are not part of the key).

    Examples
    --------
    >>> @cached(cache_dir="cv_cache", watch=["pipeline_steps.py"])
    ... def fit_report(pipeline, X, y): ...
    >>> from misato.diagnostics.multicollinearity import vif
    >>> cached_vif = cached()(vif)
    """
    watched = [Path(p) for p in watch]

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        prefix = label or func.__name__
        source = _source(func)

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            force_rerun = bool(kwargs.pop("force_rerun", False))
            folder = Path(
                cache_dir if cache_dir is not None else get_option("cache_dir")
            )
            files = [p.read_bytes() for p in watched]
            key = content_hash(prefix, source, args, kwargs, files)
            path = folder / f"{prefix}_{key}.pkl"
            if path.exists() and not force_rerun:
                log.info("loaded %s from the cache: %s", prefix, path)
                result: R = joblib.load(path)
                return result
            log.info("computing %s (no cache entry or inputs changed)", prefix)
            result = func(*args, **kwargs)
            folder.mkdir(parents=True, exist_ok=True)
            joblib.dump(result, path)
            log.info("saved %s to %s", prefix, path)
            return result

        return wrapper

    return decorator
