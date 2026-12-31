"""The particle solver's drift from a value function, and the initial densities it refuses."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.utils.non_finite_read import NonFiniteReadError


def _solver(n):
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=0.2),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[n], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.2),
        Nt=5,
    )
    return FPParticleSolver(problem, num_particles=200)


def test_the_drift_at_a_wall_is_the_value_functions_own_slope():
    """grad U = 2x for U = x^2 at every node, the wall nodes included: the wall's stencil is second order and reads
    neither the opposite wall nor the ghost of a zero-slope condition (#2470)."""
    x = np.linspace(0.0, 1.0, 51)
    np.testing.assert_allclose(_solver(51)._compute_gradient_nd(x**2)[0], 2 * x, rtol=0, atol=1e-10)


@pytest.mark.filterwarnings("ignore:initial density mass")
def test_a_particle_on_the_last_node_takes_the_drift_there():
    """With no noise and U = x / 2 every particle moves by -dt / 2. The nodes of [0.2, 0.9] end at 0.9 while 0.2 + 0.7
    is less, and a particle past the last node of the drift's grid would not move (#2756)."""
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=0.0),
        domain=TensorProductGrid(bounds=[(0.2, 0.9)], Nx_points=[15], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.2),
        Nt=4,
    )
    solver = FPParticleSolver(problem, num_particles=3000, seed=7)
    x = np.asarray(problem.geometry.get_spatial_grid(), dtype=float).ravel()
    solver.solve_fp_system(np.ones(15), np.tile(x / 2, (5, 1)), show_progress=False)
    first, second = (np.asarray(solver.M_particles_trajectory[k], dtype=float).ravel() for k in (0, 1))
    assert np.any(first == x[-1])
    away = first > 0.2 + 0.05 / 2
    np.testing.assert_allclose(second[away] - first[away], -0.05 / 2, rtol=0, atol=1e-12)


@pytest.mark.parametrize(("value", "error"), [(np.nan, NonFiniteReadError), (-5.0, ValueError)])
def test_an_initial_density_with_no_sampling_law_is_refused(value, error):
    """Sampled uniformly instead, it would solve another problem (#1071)."""
    m0 = np.ones(31)
    m0[0] = value
    with pytest.raises(error, match=r"M_initial|sampling"):
        _solver(31).solve_fp_system(m0, np.zeros((6, 31)))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="#2412: a level past the horizon")
def test_a_drift_that_is_a_function_gives_the_time_levels_of_the_problem():
    solved = _solver(11).solve_fp_system(np.ones(11), drift_field=lambda t, x, m: 0.0 * x[0], show_progress=False)
    assert len(solved) == 6
