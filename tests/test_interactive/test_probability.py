"""Behaviour of the joint / conditional distributions and their 3D charts."""

import numpy as np
import pandas as pd
import pytest

from misato import config
from misato.interactive import conditional, joint
from misato.stats import probability


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    return pd.DataFrame(
        {
            "a": rng.integers(0, 3, 400),
            "b": rng.integers(0, 2, 400),
            "w": rng.uniform(1, 5, 400),
            "x": x,
            "y": 2 * x + rng.normal(size=400),
        }
    )


def test_joint_distribution_sums_to_one_with_or_without_weights(
    frame: pd.DataFrame,
) -> None:
    assert np.isclose(
        probability.joint_distribution(frame, "a", "b").to_numpy().sum(), 1
    )
    weighted = probability.joint_distribution(frame, "a", "b", weights="w")
    assert np.isclose(weighted.to_numpy().sum(), 1)


def test_joint_density_integrates_to_about_one(frame: pd.DataFrame) -> None:
    density = probability.joint_density(frame, "x", "y", grid_size=80)
    area = np.trapezoid(np.trapezoid(density.density, density.x, axis=1), density.y)
    assert 0.9 < area < 1.01


def test_each_conditional_slice_integrates_to_about_one(frame: pd.DataFrame) -> None:
    result = probability.conditional_density(frame, "x", "y", grid_size=120, n_steps=5)
    areas = np.trapezoid(result.conditional, result.y, axis=0)
    assert np.allclose(areas, 1, atol=0.05)


def test_discrete_joint_draws_one_bar_per_cell(frame: pd.DataFrame) -> None:
    figure = joint.discrete_joint(frame, "a", "b")
    assert len(figure.data) == 3 * 2


def test_continuous_joint_has_surface_and_two_marginals(frame: pd.DataFrame) -> None:
    figure = joint.continuous_joint(frame, "x", "y", grid_size=20)
    assert [trace.type for trace in figure.data] == ["surface", "scatter", "scatter"]


def test_conditional_slider_has_one_step_per_value(frame: pd.DataFrame) -> None:
    figure = conditional.conditional_surface(frame, "x", "y", grid_size=20, n_steps=7)
    assert len(figure.layout.sliders[0].steps) == 7


def test_titles_follow_the_locale(frame: pd.DataFrame) -> None:
    with config.option_context(locale="en"):
        figure = joint.discrete_joint(frame, "a", "b", weights="w")
    assert figure.layout.title.text == "Joint distribution of A and B (weighted)"
