"""When a coupled solve stops: the caller's function of a sweep, and the stop by exploitability."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling import Exploitability, FictitiousPlayIterator
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core.coupling_costs import InteractionCost
from mfgarchon.core.hamiltonian import L1ControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.operators.interaction.kernels import GaussianKernel

PRICE = 0.5  # of moving at unit speed for unit time; the optimal speed is 0 where |du/dx| is below it and 1 above


def _problem(n: int = 41, **given) -> MFGProblem:
    """A crowd on [0, 1] that dislikes density, near it at the end, and pays PRICE for its speed, of at most 1."""
    model = Model(
        hamiltonian=SeparableHamiltonian(L1ControlCost(PRICE), coupling=lambda m: m, coupling_dm=lambda m: 1.0),
        volatility=given.pop("volatility", 0.3),
        terminal_coupling=InteractionCost(GaussianKernel(0.3)),
    )
    conditions = Conditions(
        m_initial=lambda x: 1 + 0.8 * np.cos(np.pi * x[0]), u_terminal=lambda x: 0.5 * np.cos(2 * np.pi * x[0]), T=0.3
    )
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[n], boundary_conditions=no_flux_bc(dimension=1))
    return MFGProblem(model=model, domain=grid, conditions=conditions, Nt=(n - 1) // 2, **given)


def _fictitious_play(problem: MFGProblem) -> FictitiousPlayIterator:
    return FictitiousPlayIterator(problem, HJBFDMSolver(problem), FPFDMSolver(problem))


def test_the_exploitability_is_what_the_best_responses_cost_over_the_least_cost():
    """The cost of every earlier best response in the present game, from its control: PRICE times its speed, the coupling
    and the terminal cost. Under the kink of this cost the change of a sweep does not fall, and the solve ends."""
    problem = _problem()
    weights, dt, h = problem.spatial_measure().weights.ravel(), problem.dt, 1 / 40
    exploitability = Exploitability(2e-4)
    shares, played, costs = [], [], []  # played: the density of each best response, and the cost of its control

    def stop(sweep) -> bool:
        if sweep.index:
            shares[:] = [(1 - sweep.weight) * share for share in shares] + [sweep.weight]
            in_this_game = [
                control + dt * np.sum(weights * m[1:] * sweep.M[1:]) + np.sum(weights * m[-1] * sweep.U_map[-1])
                for m, control in played
            ]
            costs.append(np.dot(shares, in_this_game) - np.sum(weights * problem.get_m_initial() * sweep.U_map[0]))
        slope = np.diff(sweep.U_map[:-1], axis=1) / h
        to_the_left = np.pad(slope > PRICE, ((0, 0), (1, 0)))
        to_the_right = np.pad(slope < -PRICE, ((0, 0), (0, 1)))
        speed = to_the_left.astype(float) + to_the_right
        played.append((sweep.M_map, dt * PRICE * np.sum(weights * sweep.M_map[1:] * speed)))
        return exploitability(sweep)

    result = _fictitious_play(problem).solve(stop=stop, verbose=False)
    assert result.converged
    assert result.error_history_M[-1] > 1e-2
    np.testing.assert_allclose(exploitability.values, costs, rtol=0, atol=1e-4)
    assert exploitability.values[-1] <= 2e-4 < exploitability.values[-2]


def test_a_callers_stop_ends_the_solve_at_the_pair_its_sweep_started_from():
    problem, seen = _problem(n=11), []

    def third(sweep) -> bool:
        seen.append((sweep.U, sweep.M))
        return sweep.index == 2

    result = _fictitious_play(problem).solve(stop=third, verbose=False)
    assert result.converged
    assert len(seen) == 3
    np.testing.assert_array_equal(result.U, seen[-1][0])
    np.testing.assert_array_equal(result.M, seen[-1][1])


@pytest.mark.parametrize(
    ("given", "solve", "named"),
    [
        ({}, {"tolerance": 1e-3}, "tolerance beside stop="),
        ({}, {}, "weight 0.5"),
        ({"source_term_fp": lambda t, x, m: 0.1 * m}, {}, "source_term_fp"),
        ({"source_term_hjb": lambda t, x, v: 0.1 * v}, {}, "source_term_hjb reads v"),
        ({"volatility": lambda t, x, m: 0.3 + 0.1 * m}, {}, "volatility reads m"),
    ],
)
def test_the_exploitability_refuses_what_it_does_not_read(given, solve, named):
    with pytest.raises(ValueError, match=named):
        _problem(n=11, **given).solve(stop=Exploitability(1e-3), verbose=False, **solve)
