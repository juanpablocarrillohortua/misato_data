"""The parity comparison: tolerant to float noise, strict about real changes."""

import base64

import numpy as np
import pytest

from tests.parity.fingerprint import assert_same


def binary(values: list[float]) -> dict[str, str]:
    data = np.asarray(values, dtype="f8")
    return {"dtype": "f8", "bdata": base64.b64encode(data.tobytes()).decode()}


def test_binary_arrays_compare_by_value_not_bytes() -> None:
    assert_same(binary([1.0, 2.0 + 1e-15]), binary([1.0, 2.0]))
    with pytest.raises(AssertionError, match="binary array"):
        assert_same(binary([1.0, 2.1]), binary([1.0, 2.0]))


def test_negative_zero_text_equals_zero_but_negatives_do_not() -> None:
    assert_same("-0.00", "0.00")
    assert_same("PC5 -0.00%", "PC5 0.00%")
    with pytest.raises(AssertionError):
        assert_same("-0.01", "0.01")


def test_rtol_is_strict_by_default_and_widened_only_when_asked() -> None:
    with pytest.raises(AssertionError):
        assert_same(0.35729608, 0.35729618)
    assert_same(0.35729608, 0.35729618, rtol=1e-4)


def test_a_plain_list_matches_a_binary_array_of_the_same_values() -> None:
    # plotly < 6 writes lists where plotly >= 6 writes base64 binary arrays
    assert_same([1.0, 2.0], binary([1.0, 2.0]))
    assert_same([[1.0], [2.0]], binary([1.0, 2.0]) | {"shape": "2, 1"})
    with pytest.raises(AssertionError, match="binary array"):
        assert_same([1.0, 2.5], binary([1.0, 2.0]))
