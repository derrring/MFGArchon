"""The generator Q of a regime chain: a matrix that is none is refused, and pi Q = 0 has one solution or is refused."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon.core.regime_switching import RegimeSwitchingConfig

PAIR = np.array([[-0.05, 0.05], [0.3, -0.3]])
ROUNDED = np.zeros((4, 4))  # three regimes whose rates have 12 decimals, and one that is not left
ROUNDED[:3, :3] = 0.333333333333 - np.eye(3)


@pytest.mark.parametrize(
    ("Q", "names", "said"),
    [
        (np.zeros((2, 3)), None, r"\(2, 3\)"),
        (np.array([[-0.1, 0.1], [-0.2, 0.2]]), None, "-2.00e-01"),
        (np.array([[-0.1, 0.2], [0.2, -0.2]]), None, r"0\.1"),
        (PAIR, ["a", "b", "c"], "regime_names"),
    ],
    ids=["not square", "a negative rate", "a row's sum", "three names of two"],
)
def test_a_matrix_that_is_no_generator_is_refused(Q, names, said):
    with pytest.raises(ValueError, match=said):
        RegimeSwitchingConfig(transition_matrix=Q, regime_names=names).validate()


@pytest.mark.parametrize(
    ("Q", "pi"),
    [
        (PAIR, [6 / 7, 1 / 7]),
        (np.array([[-1.0, 1.0, 0.0], [0.0, -2.0, 2.0], [4.0, 0.0, -4.0]]), [4 / 7, 2 / 7, 1 / 7]),
        (np.array([[-1.0, 1.0, 0.0], [0.0, -1e-17, 1e-17], [0.0, 0.0, 0.0]]), [0.0, 0.0, 1.0]),
        (np.zeros((1, 1)), [1.0]),
        (np.array([[-1.0, 1.0, 0.0], [1.0, -1.0, 1e-17], [0.0, 1e-17, -1e-17]]), [1 / 3, 1 / 3, 1 / 3]),
        (np.zeros((2, 2)), None),
        (ROUNDED, None),
        (np.array([[0.0, 0.0, 0.0], [1.0, -2.0, 1.0], [0.0, 0.0, 0.0]]), None),
    ],
    ids=[
        "two regimes",
        "a cycle",
        "one that is not left",
        "one regime",
        "one seldom left",
        "no switching",
        "rounded",
        "two that are not left",
    ],
)
def test_the_stationary_distribution_is_the_only_one(Q, pi):
    config = RegimeSwitchingConfig(transition_matrix=Q)
    config.validate()
    if pi is None:
        with pytest.raises(ValueError, match="transition_matrix"):
            config.stationary_distribution()
    else:
        np.testing.assert_allclose(config.stationary_distribution(), pi, rtol=0, atol=1e-12)


def test_a_transition_rate_is_from_the_first_regime_to_the_second():
    assert RegimeSwitchingConfig(transition_matrix=PAIR).transition_rate(0, 1) == 0.05
