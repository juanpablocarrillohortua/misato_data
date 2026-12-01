"""Behaviour of the normality analysis, as a user would call it."""

import warnings

import numpy as np
import pandas as pd
import pytest

from misato import config
from misato.config import defaults
from misato.plots import distribution
from misato.stats import normality


def frame(values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"v": values})


@pytest.fixture
def normal() -> pd.DataFrame:
    return frame(np.random.default_rng(0).normal(50, 5, 400))


def test_auto_uses_shapiro_up_to_the_cap_and_k2_above() -> None:
    rng = np.random.default_rng(1)
    small = normality.normality(frame(rng.normal(size=defaults.SHAPIRO_MAX_N)), "v")
    large = normality.normality(frame(rng.normal(size=defaults.SHAPIRO_MAX_N + 1)), "v")
    assert small.test.name == "Shapiro-Wilk"
    assert large.test.name.startswith("D'Agostino")


def test_a_normal_sample_is_not_rejected(normal: pd.DataFrame) -> None:
    report = normality.normality(normal, "v")
    assert report.test.is_normal is True
    assert report.test.n == 400


def test_a_skewed_sample_is_rejected() -> None:
    skewed = frame(np.random.default_rng(2).exponential(size=400))
    assert normality.normality(skewed, "v").test.is_normal is False


def test_missing_and_infinite_values_are_dropped_and_counted() -> None:
    values = np.r_[np.random.default_rng(3).normal(size=50), [np.nan, np.inf]]
    report = normality.normality(frame(values), "v")
    assert (report.n, report.n_dropped) == (50, 2)


def test_log_scale_and_log_transformation_together_raise(normal: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        normality.normality(normal, "v", log_scale=True, log_transformation=True)


def test_too_few_values_raise() -> None:
    with pytest.raises(ValueError, match="minimum"):
        normality.normality(frame(np.arange(defaults.MIN_N - 1.0)), "v")


@pytest.mark.parametrize(
    ("strategy", "n", "dropped"),
    [("shift", 12, 0), ("signed", 12, 0), ("drop", 10, 2)],
)
def test_neg_strategy_keeps_or_drops_nonpositive_rows(
    strategy: str, n: int, dropped: int
) -> None:
    values = np.r_[[-3.0, 0.0], np.arange(1.0, 11.0)]
    report = normality.normality(
        frame(values), "v", log_transformation=True, neg_strategy=strategy
    )
    assert (report.n, report.n_dropped_nonpositive) == (n, dropped)


def test_log_transformation_tests_both_the_transform_and_the_raw_data() -> None:
    values = np.random.default_rng(4).lognormal(size=300)
    report = normality.normality(frame(values), "v", log_transformation=True)
    assert report.transform == "log(x)"
    assert report.test.is_normal is True
    assert report.raw_test is not None and report.raw_test.is_normal is False


def test_log_scale_drops_nonpositive_values_and_warns_unless_drop() -> None:
    values = np.r_[[0.0, -1.0], np.random.default_rng(5).lognormal(size=50)]
    with pytest.warns(UserWarning, match="log axis"):
        report = normality.normality(frame(values), "v", log_scale=True)
    assert (report.n, report.n_dropped_nonpositive) == (50, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        normality.normality(frame(values), "v", log_scale=True, neg_strategy="drop")


def test_a_constant_column_has_no_verdict() -> None:
    report = normality.normality(frame(np.full(20, 3.0)), "v")
    assert report.test.is_normal is None
    assert np.isnan(report.skew)


def test_ks_without_variance_is_inconclusive_not_rejected() -> None:
    result = normality.run_test(np.full(20, 1.0), "ks", alpha=0.05)
    assert np.isnan(result.p_value) and result.is_normal is None


def test_heavy_ties_warn_for_continuous_tests() -> None:
    with pytest.warns(UserWarning, match="ties"):
        normality.run_test(np.repeat([1.0, 2.0, 3.0], 20), "shapiro", alpha=0.05)


def test_an_unknown_test_name_raises(normal: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="test"):
        normality.normality(normal, "v", test="jarque")


def test_report_figure_states_the_verdict_and_follows_the_locale(
    normal: pd.DataFrame,
) -> None:
    fig = distribution.normality_report(normal, "v")
    qq_text = fig.axes[2].texts[0].get_text()
    assert "NO se rechaza H0" in qq_text
    with config.option_context(locale="en"):
        fig = distribution.normality_report(normal, "v")
    assert "H0 not rejected" in fig.axes[2].texts[0].get_text()


def test_lilliefors_floor_is_printed_as_a_bound() -> None:
    skewed = frame(np.random.default_rng(6).exponential(size=2000))
    fig = distribution.normality_report(skewed, "v", test="ks")
    assert "p < 0.001" in fig.axes[2].texts[0].get_text()
