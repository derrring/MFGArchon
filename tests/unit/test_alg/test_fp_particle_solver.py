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


@pytest.mark.parametrize(("value", "error"), [(np.nan, NonFiniteReadError), (-5.0, ValueError)])
def test_an_initial_density_with_no_sampling_law_is_refused(value, error):
    """Sampled uniformly instead, it would solve another problem (#1071)."""
    m0 = np.ones(31)
    m0[0] = value
    with pytest.raises(error, match=r"M_initial|sampling"):
        _solver(31).solve_fp_system(m0, np.zeros((6, 31)))
