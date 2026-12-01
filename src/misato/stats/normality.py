"""Normality tests and the distribution summary they are read with.

Layer: computation. No plotting: :func:`misato.plots.distribution.normality_report`
draws a :class:`NormalityReport`.

Tests are registered by name (``"shapiro"``, ``"dagostino"``, ``"ks"``);
``test="auto"`` picks Shapiro-Wilk up to ``SHAPIRO_MAX_N`` observations and
D'Agostino-Pearson K² above, resolved with the n of each sample tested.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors

from misato._core.i18n import t
from misato._core.registry import Registry
from misato._core.transforms import NEG_STRATEGIES, NegStrategy, log_transform
from misato._core.validation import require_choice, require_columns
from misato.config.defaults import ALPHA, MIN_N, SHAPIRO_MAX_N, TIES_UNIQUE_RATIO

Mode = Literal["identity", "log_scale", "log_transformation"]

#: A test returns ``(display name, statistic, p-value)``.
TestFn = Callable[[np.ndarray], tuple[str, float, float]]
TESTS: Registry[TestFn] = Registry("test")


@dataclass(frozen=True)
class TestResult:
    """One normality test. ``is_normal`` is ``None`` when there is no p-value."""

    name: str
    statistic: float
    p_value: float
    n: int
    is_normal: bool | None


def _warn_ties(values: np.ndarray, name: str) -> None:
    n_unique = np.unique(values).size
    if n_unique < TIES_UNIQUE_RATIO * values.size:
        warnings.warn(
            f"{name} assumes a continuous distribution, but the sample has "
            f"{n_unique:,} distinct values across {values.size:,} observations; "
            "with that many ties the statistic is biased and the p-value is "
            "not interpretable.",
            stacklevel=4,
        )


@TESTS.register("shapiro")
def _shapiro(values: np.ndarray) -> tuple[str, float, float]:
    _warn_ties(values, "Shapiro-Wilk")
    statistic, p = stats.shapiro(values)
    return "Shapiro-Wilk", float(statistic), float(p)


@TESTS.register("dagostino")
def _dagostino(values: np.ndarray) -> tuple[str, float, float]:
    statistic, p = stats.normaltest(values)
    return "D'Agostino-Pearson K²", float(statistic), float(p)


@TESTS.register("ks")
def _lilliefors(values: np.ndarray) -> tuple[str, float, float]:
    sd = values.std(ddof=1)
    if sd <= 0 or not np.isfinite(sd):
        return "Lilliefors (KS)", np.nan, np.nan
    _warn_ties(values, "Lilliefors (KS)")
    statistic, p = lilliefors(values, dist="norm")
    return "Lilliefors (KS)", float(statistic), float(p)


def _resolve(test: str, n: int) -> str:
    if test == "auto":
        return "shapiro" if n <= SHAPIRO_MAX_N else "dagostino"
    return test


def run_test(values: np.ndarray, test: str = "auto", *, alpha: float) -> TestResult:
    """Run one registered test on ``values``; ``"auto"`` resolves with this n."""
    n = int(values.size)
    name, statistic, p = TESTS.get(_resolve(test, n))(values)
    verdict = None if not np.isfinite(p) else bool(p > alpha)
    return TestResult(name, statistic, p, n, verdict)


@dataclass(frozen=True)
class NormalityReport:
    """Everything the normality panel shows, computed once."""

    column: Hashable
    mode: Mode
    transform: str
    values: np.ndarray  # the analysed sample, sorted
    n_dropped: int
    n_dropped_nonpositive: int
    mean: float
    median: float
    std: float
    q1: float
    q3: float
    skew: float
    kurtosis: float
    alpha: float
    test: TestResult
    raw_test: TestResult | None

    @property
    def n(self) -> int:
        """Number of observations analysed."""
        return int(self.values.size)

    @property
    def iqr(self) -> float:
        """Interquartile range of the analysed sample."""
        return self.q3 - self.q1

    @property
    def degenerate(self) -> bool:
        """``True`` for a sample without variance: no shape, no verdict."""
        return not np.isfinite(self.std) or self.std <= 0

    def to_dict(self) -> dict[str, Any]:
        """The summary as a flat dict (``*_raw`` keys describe untransformed x)."""
        raw = self.raw_test
        return {
            "n": self.n,
            "n_dropped": self.n_dropped,
            "n_dropped_nonpositive": self.n_dropped_nonpositive,
            "mode": self.mode,
            "transform": self.transform,
            "mean": self.mean,
            "median": self.median,
            "std": self.std,
            "skew": self.skew,
            "kurtosis": self.kurtosis,
            "test": self.test.name,
            "statistic": self.test.statistic,
            "p_value": self.test.p_value,
            "is_normal": self.test.is_normal,
            "n_test": self.test.n,
            "test_raw": raw.name if raw else None,
            "statistic_raw": raw.statistic if raw else np.nan,
            "p_value_raw": raw.p_value if raw else np.nan,
            "is_normal_raw": raw.is_normal if raw else None,
            "n_raw": raw.n if raw else 0,
        }


def _mode(log_scale: bool, log_transformation: bool) -> Mode:
    if log_scale and log_transformation:
        raise ValueError(
            "log_scale and log_transformation are mutually exclusive: log_scale "
            "only rescales the axes while log_transformation replaces the data, "
            "so both would apply the logarithm twice to the view"
        )
    if log_transformation:
        return "log_transformation"
    return "log_scale" if log_scale else "identity"


def _finite(df: pd.DataFrame, column: Hashable) -> tuple[np.ndarray, int]:
    values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size < MIN_N:
        raise ValueError(
            f"{column!r} has only {finite.size} valid values (minimum {MIN_N})"
        )
    return finite, int(values.size - finite.size)


def _positive_for_log_axis(
    values: np.ndarray, column: Hashable, strategy: NegStrategy
) -> tuple[np.ndarray, int]:
    positive = values[values > 0]
    dropped = int(values.size - positive.size)
    if not dropped:
        return values, 0
    if strategy != "drop":
        warnings.warn(
            f"neg_strategy={strategy!r} does not apply under log_scale, which "
            f"transforms nothing; the {dropped:,} non-positive values of "
            f"{column!r} cannot be drawn on a log axis and were dropped from the "
            "plot, the statistics and the test",
            stacklevel=3,
        )
    if positive.size < MIN_N:
        raise ValueError(
            f"{column!r} has only {positive.size} positive values, which is what "
            f"a log axis can show (minimum {MIN_N})"
        )
    return positive, dropped


class _Prepared(NamedTuple):
    values: np.ndarray
    transform: str
    raw: np.ndarray | None  # untransformed values, tested too under a log transform
    n_nonpositive: int


def _prepare(
    values: np.ndarray, column: Hashable, mode: Mode, strategy: NegStrategy
) -> _Prepared:
    """The sample to analyse under ``mode``, and what was done to get it."""
    if mode == "log_scale":
        positive, dropped = _positive_for_log_axis(values, column, strategy)
        return _Prepared(positive, t("normality.identity"), None, dropped)
    if mode == "identity":
        return _Prepared(values, t("normality.identity"), None, 0)
    result = log_transform(values, strategy)
    finite = result.data[np.isfinite(result.data)]
    if finite.size < MIN_N:
        raise ValueError(
            f"{column!r} has only {finite.size} finite values after "
            f"{result.label!r} (minimum {MIN_N})"
        )
    return _Prepared(finite, result.label, values, result.n_dropped)


def _shape_and_tests(
    xs: np.ndarray, std: float, raw: np.ndarray | None, test: str, alpha: float
) -> tuple[float, float, TestResult, TestResult | None]:
    """Skew, kurtosis and the test(s); a sample without variance gets no verdict."""
    if not np.isfinite(std) or std <= 0:
        no_variance = TestResult(
            t("normality.no_variance"), np.nan, np.nan, xs.size, None
        )
        return np.nan, np.nan, no_variance, None
    raw_test = run_test(raw, test, alpha=alpha) if raw is not None else None
    return (
        float(stats.skew(xs, bias=False)),
        float(stats.kurtosis(xs, bias=False)),
        run_test(xs, test, alpha=alpha),
        raw_test,
    )


def analyze(
    df: pd.DataFrame,
    x: Hashable,
    *,
    log_scale: bool = False,
    log_transformation: bool = False,
    neg_strategy: NegStrategy = "shift",
    test: str = "auto",
    alpha: float | None = None,
) -> NormalityReport:
    """Describe a numeric column and test it for normality.

    ``log_scale`` keeps the data and only drops ``x <= 0`` (a log axis cannot
    show them). ``log_transformation`` analyses ``log10(x)`` following
    ``neg_strategy``, and then also tests the untransformed x, each test
    resolving ``"auto"`` with its own n. The two flags are mutually exclusive.
    """
    require_columns(df, x)
    mode = _mode(log_scale, log_transformation)
    if test != "auto":
        TESTS.get(test)
    if mode != "identity":
        require_choice("neg_strategy", neg_strategy, NEG_STRATEGIES)
    alpha = ALPHA if alpha is None else alpha

    values, n_dropped = _finite(df, x)
    prepared = _prepare(values, x, mode, neg_strategy)
    xs = np.sort(prepared.values)
    q1, median, q3 = np.percentile(xs, [25, 50, 75], method="linear")
    mean, std = xs.mean(), xs.std(ddof=1)
    skew, kurtosis, main, raw_test = _shape_and_tests(
        xs, std, prepared.raw, test, alpha
    )
    transform, n_nonpositive = prepared.transform, prepared.n_nonpositive
    return NormalityReport(
        column=x,
        mode=mode,
        transform=transform,
        values=xs,
        n_dropped=n_dropped,
        n_dropped_nonpositive=n_nonpositive,
        mean=float(mean),
        median=float(median),
        std=float(std),
        q1=float(q1),
        q3=float(q3),
        skew=skew,
        kurtosis=kurtosis,
        alpha=alpha,
        test=main,
        raw_test=raw_test,
    )
