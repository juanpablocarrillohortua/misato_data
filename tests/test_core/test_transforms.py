"""Behaviour of the log transformations used by the normality analysis."""

import numpy as np
import pytest

from misato._core.transforms import log_transform


def test_positive_values_take_a_plain_log() -> None:
    result = log_transform(np.array([1.0, 10.0, 100.0]), "shift")
    assert result.label == "log(x)"
    assert np.allclose(result.data, [0, 1, 2]) and result.n_dropped == 0


def test_shift_with_a_zero_minimum_uses_log_x_plus_one() -> None:
    result = log_transform(np.array([0.0, 9.0, 99.0]), "shift")
    assert result.label == "log(x + 1)"
    assert np.allclose(result.data, [0, 1, 2])


def test_shift_with_negatives_moves_the_minimum_to_one() -> None:
    result = log_transform(np.array([-9.0, 0.0, 90.0]), "shift")
    assert result.label.startswith("log(x - min + 1)")
    assert np.allclose(result.data, [0, 1, 2])


def test_signed_keeps_sign_and_order() -> None:
    result = log_transform(np.array([-99.0, 0.0, 9.0]), "signed")
    assert np.allclose(result.data, [-2, 0, 1])


def test_drop_discards_zero_and_negatives_and_counts_them() -> None:
    values = np.r_[[-1.0, 0.0], np.full(8, 10.0)]
    result = log_transform(values, "drop")
    assert result.n_dropped == 2 and np.allclose(result.data, 1)


def test_drop_with_too_few_positive_values_raises() -> None:
    with pytest.raises(ValueError, match="positive"):
        log_transform(np.array([-1.0, 0.0, 5.0]), "drop")


def test_drop_accepts_exactly_the_minimum_number_of_positive_values() -> None:
    from misato.config.defaults import MIN_N

    values = np.r_[np.zeros(3), np.full(MIN_N, 10.0)]
    assert log_transform(values, "drop").data.size == MIN_N


def test_drop_counts_more_dropped_rows_than_kept_ones() -> None:
    values = np.r_[np.full(10, -1.0), np.full(8, 100.0)]
    result = log_transform(values, "drop")
    assert result.n_dropped == 10 and np.allclose(result.data, 2)


def test_the_result_is_immutable() -> None:
    from dataclasses import FrozenInstanceError

    result = log_transform(np.array([1.0, 10.0]), "shift")
    with pytest.raises(FrozenInstanceError):
        result.label = "changed"  # type: ignore[misc]
