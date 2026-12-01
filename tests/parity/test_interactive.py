"""Parity: misato.interactive (+ stats.probability) against join_plots,
joint_plots and conditional_prob. The legacy functions called ``show()``;
the new ones return the figure, which the tests show so it is captured.
"""

from typing import Any

import pytest

from misato.interactive import conditional, joint
from tests.parity.cases import df
from tests.parity.check import assert_parity, case_names

UNIT = "interactive"


def shown(figure: Any) -> None:
    figure.show()


CALLS = {
    "joint_discrete": lambda: shown(joint.discrete_joint(df(), "stratum", "rooms")),
    "joint_discrete_weights": lambda: shown(
        joint.discrete_joint(df(), "stratum", "rooms", weights="area", title="Pesos")
    ),
    "joint_continuous": lambda: shown(
        joint.continuous_joint(df().dropna(), "area", "price", grid_size=20)
    ),
    # joint_plots.py was the unweighted copy of join_plots.py: same results.
    "joint_discrete_legacy2": lambda: shown(
        joint.discrete_joint(df(), "stratum", "rooms")
    ),
    "joint_continuous_legacy2": lambda: shown(
        joint.continuous_joint(df().dropna(), "area", "price", grid_size=20)
    ),
    "conditional": lambda: shown(
        conditional.conditional_surface(
            df().dropna(), "stratum", "area", grid_size=20, n_steps=6
        )
    ),
}


def test_every_case_is_covered() -> None:
    assert set(CALLS) == case_names(UNIT)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_parity(name: str) -> None:
    assert_parity(UNIT, name, CALLS[name])
