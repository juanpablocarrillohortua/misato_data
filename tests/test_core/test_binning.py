"""Behaviour of the automatic histogram bin count."""

import numpy as np

from misato._core.binning import bin_edges, default_bins


def test_freedman_diaconis_applies_to_small_scale_data() -> None:
    values = np.linspace(0.0, 1.0, 1000)  # IQR 0.5, range 1 -> 10 bins
    assert default_bins(values) == 10


def test_zero_iqr_falls_back_to_the_square_root_rule() -> None:
    values = np.r_[np.full(99, 5.0), [50.0]]  # IQR 0, range 45
    assert default_bins(values) == 10  # sqrt(100)


def test_a_constant_sample_falls_back_to_the_square_root_rule() -> None:
    assert default_bins(np.full(400, 2.0)) == 20


def test_bin_counts_are_clipped_to_the_limits() -> None:
    assert default_bins(np.full(4, 1.0)) == 5  # sqrt(4) = 2, raised to the minimum
    assert default_bins(np.random.default_rng(0).normal(size=100_000)) == 60


def test_an_explicit_bin_count_overrides_the_rule() -> None:
    assert len(bin_edges(np.linspace(0, 1, 1000), 7)) == 8
