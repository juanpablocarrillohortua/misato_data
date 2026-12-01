"""Behaviour of the credible intervals, as a user would call them."""

from typing import Any

import numpy as np
import pytest
from scipy import stats

from misato import config
from misato.plots import intervals as plots
from misato.stats import intervals


@pytest.fixture
def skewed() -> Any:
    return stats.gamma(a=2.0, scale=1.0)


def test_equal_tail_leaves_half_the_mass_out_on_each_side() -> None:
    low, high = intervals.equal_tail(stats.norm(0, 1), 0.95)
    assert np.isclose(low, -1.959964, atol=1e-6) and np.isclose(
        high, 1.959964, atol=1e-6
    )


@pytest.mark.parametrize("method", [intervals.equal_tail, intervals.hpdi])
def test_exact_intervals_cover_the_requested_mass(
    skewed: Any, method: Any
) -> None:
    low, high = method(skewed, 0.9)
    assert np.isclose(skewed.cdf(high) - skewed.cdf(low), 0.9, atol=1e-6)


def test_hpdi_equals_equal_tail_for_a_symmetric_distribution() -> None:
    dist = stats.norm(3, 2)
    assert np.allclose(
        intervals.hpdi(dist, 0.9), intervals.equal_tail(dist, 0.9), atol=1e-4
    )


def test_hpdi_is_narrower_than_equal_tail_for_a_skewed_one(skewed: Any) -> None:
    low_h, high_h = intervals.hpdi(skewed, 0.9)
    low_e, high_e = intervals.equal_tail(skewed, 0.9)
    assert high_h - low_h < high_e - low_e


def test_sampled_intervals_approach_the_exact_ones(skewed: Any) -> None:
    exact = intervals.equal_tail(skewed, 0.9)
    sampled = intervals.equal_tail_mcmc(skewed, 0.9, n_sim=200_000)
    assert np.allclose(sampled, exact, atol=0.02)


def test_sampled_intervals_are_reproducible(skewed: Any) -> None:
    first = intervals.hpdi_mcmc(skewed, 0.9, n_sim=5_000, random_state=1)
    assert first == intervals.hpdi_mcmc(skewed, 0.9, n_sim=5_000, random_state=1)


def test_table_has_one_row_per_method_and_consistent_widths(skewed: Any) -> None:
    table = intervals.credible_intervals(skewed, 0.8, n_sim=5_000)
    assert list(zip(table["source"], table["kind"], strict=True)) == [
        ("exact", "equal_tail"),
        ("exact", "hpdi"),
        ("mcmc", "equal_tail"),
        ("mcmc", "hpdi"),
    ]
    assert np.allclose(table["width"], table["upper"] - table["lower"])
    assert (table["level"] == 0.8).all()


@pytest.mark.parametrize("level", [0.0, 1.0, 1.5])
def test_a_level_outside_zero_one_raises(skewed: Any, level: float) -> None:
    with pytest.raises(ValueError, match="level"):
        intervals.credible_intervals(skewed, level)


def test_figure_labels_each_method_and_follows_the_locale(skewed: Any) -> None:
    fig = plots.credible_intervals(skewed, 0.9, n_sim=2_000)
    labels = [t.get_text() for t in fig.axes[1].get_yticklabels()]
    assert labels == [
        "Exacto Colas Iguales",
        "Exacto HPDI",
        "MCMC Colas Iguales",
        "MCMC HPDI",
    ]
    with config.option_context(locale="en"):
        fig = plots.credible_intervals(skewed, 0.9, n_sim=2_000)
    assert fig.texts[0].get_text() == "Credible intervals at 90%"
