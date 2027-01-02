"""The generator Q of a regime chain: a matrix that is none is refused, and pi Q = 0 has one solution or is refused.
Components on different points, which a route would couple by index, are refused."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling.graph_coupling import AdjacencyCoupling
from mfgarchon.alg.numerical.coupling.graph_mfg_solver import GraphMFGSolver
from mfgarchon.alg.numerical.coupling.regime_switching_iterator import RegimeSwitchingIterator
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.regime_switching import RegimeSwitchingConfig
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

PAIR = np.array([[-0.05, 0.05], [0.3, -0.3]])
ROUNDED = np.zeros((4, 4))  # three regimes whose rates have 12 decimals, and one that is not left
ROUNDED[:3, :3] = 0.333333333333 - np.eye(3)


@pytest.mark.parametrize(
    ("Q", "names", "said"),
    [
        (np.zeros((2, 3)), None, r"\(2, 3\)"),
        (np.array([[-0.1, 0.1], [-0.2, 0.2]]), None, "-2.00e-01"),
        (1e-13 * np.array([[-0.1, 0.1], [-0.2, 0.2]]), None, "-2.00e-14"),
        (np.array([[-0.1, 0.2], [0.2, -0.2]]), None, r"0\.1"),
        (1e-11 * np.array([[-1.0, 5.0], [1.0, -1.0]]), None, r"4\.?e-11"),
        (np.array([[-1.0, 1.5, 0.0], [0.0, -1e6, 1e6], [1.0, 0.0, -1.0]]), None, r"0\.5"),
        (PAIR, ["a", "b", "c"], "regime_names"),
    ],
    ids=[
        "not square",
        "a negative rate",
        "a small negative rate",
        "a row's sum",
        "a row's sum of small rates",
        "a row's sum beside large rates",
        "three names of two",
    ],
)
def test_a_matrix_that_is_no_generator_is_refused(Q, names, said):
    with pytest.raises(ValueError, match=said):
        RegimeSwitchingConfig(transition_matrix=Q, regime_names=names).validate()


@pytest.mark.parametrize(
    ("Q", "pi"),
    [
        (PAIR, [6 / 7, 1 / 7]),
        (1e-17 * PAIR, [6 / 7, 1 / 7]),
        (np.array([[-1.0, 1.0, 0.0], [1.0, -1.0, 1e-20], [0.0, 1e-20, -1e-20]]), [1 / 3, 1 / 3, 1 / 3]),
        (np.array([[-1e-200, 0.0, 1e-200], [0.0, -1e-200, 1e-200], [1e-200, 1.0, -1.0]]), [0.0, 1.0, 0.0]),
        (np.array([[-1.0, 1.0, 0.0], [0.0, -2.0, 2.0], [4.0, 0.0, -4.0]]), [4 / 7, 2 / 7, 1 / 7]),
        (np.array([[-1.0, 1.0, 0.0], [0.0, -2.0, 2.0], [0.0, 0.0, 0.0]]), [0.0, 0.0, 1.0]),
        (np.zeros((1, 1)), [1.0]),
        (np.zeros((2, 2)), None),
        (ROUNDED, None),
        (np.array([[0.0, 0.0, 0.0], [1.0, -2.0, 1.0], [0.0, 0.0, 0.0]]), None),
    ],
    ids=[
        "two regimes",
        "two that switch seldom",
        "one that is seldom left",
        "two that are seldom left, one seldom entered",
        "a cycle",
        "one that is not left",
        "one regime",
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


@pytest.mark.parametrize("route", [RegimeSwitchingIterator, GraphMFGSolver])
def test_components_on_different_points_are_refused(route):
    """Each is solved on 11 points, of [0, 1] and of [5, 6], and the i-th of one was coupled to the i-th of the other."""
    problems = [
        MFGProblem(
            model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost()), volatility=0.3),
            domain=TensorProductGrid(
                bounds=[(low, low + 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1)
            ),
            conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.2),
            Nt=2,
        )
        for low in (0.0, 5.0)
    ]
    coupled = (
        RegimeSwitchingConfig(transition_matrix=PAIR)
        if route is RegimeSwitchingIterator
        else AdjacencyCoupling(PAIR**2)
    )
    solver = route(problems, coupled, [HJBFDMSolver(p) for p in problems], [FPFDMSolver(p) for p in problems])
    with pytest.raises(ValueError, match="other coordinates"):
        solver.solve()
