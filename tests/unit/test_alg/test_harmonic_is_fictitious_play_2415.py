"""FictitiousPlayIterator runs fictitious play, and stops on the map's residual (#2415).

Fictitious play answers the average of the past densities, M <- M + (M_best - M)/(n + 1): Cardaliaguet and Hadikhanloo,
*ESAIM: COCV* 23(2) (2017), (2.2). The reference is that update written out, with the same HJB and FP solvers. The step is
scaled by 0.1, so that a floor of 0.01 under it would show within 14 sweeps.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling import FictitiousPlayIterator
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.config.damping import DampingPolicy
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.utils.convergence import sweep_change

SWEEPS, BASE = 14, 0.1


def _problem() -> MFGProblem:
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1))
    mass = grid.integrate(np.exp(-10 * (grid.get_spatial_grid()[:, 0] - 0.5) ** 2))
    return MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0), coupling=lambda m: m),
            volatility=0.1,
        ),
        domain=grid,
        conditions=Conditions(
            m_initial=lambda x: np.exp(-10 * (x[0] - 0.5) ** 2) / mass, u_terminal=lambda x: 0.0, T=0.2
        ),
        Nt=4,
    )


def _reference(m0: np.ndarray, u_terminal: np.ndarray, average_u: bool):
    """The average after the last sweep, and each sweep's relative residual in M and in U, from the loop's start."""
    problem = _problem()
    hjb, fp = HJBFDMSolver(problem), FPFDMSolver(problem)
    M, U = np.tile(m0, (problem.Nt + 1, 1)), np.tile(u_terminal, (problem.Nt + 1, 1))
    residuals = []
    for k in range(SWEEPS):
        U_best = hjb.solve_hjb_system(M, u_terminal, U)
        M_best = fp.solve_fp_system(m0, potential_field=U_best)
        change = sweep_change(U_best, U, M_best, M, problem.dt, l2=problem.spatial_measure().l2_norm)
        residuals.append((change["l2distm_rel"], change["l2distu_rel"]))
        weight = BASE / (k + 1)
        M = (1 - weight) * M + weight * M_best
        U = (1 - weight) * U + weight * U_best if average_u else U_best
    return M, np.array(residuals).T


@pytest.mark.parametrize("average_u", [False, True])
def test_fictitious_play_follows_the_average_and_records_the_maps_residual(average_u):
    """Mutants: a floor under the step; the change of the average recorded, which is the step times the residual and so
    falls whether or not the average is near a fixed point."""
    problem = _problem()
    damping = DampingPolicy.fictitious_play(BASE, damp_value_function=average_u)
    iterator = FictitiousPlayIterator(problem, HJBFDMSolver(problem), FPFDMSolver(problem), damping=damping)
    result = iterator.solve(max_iterations=SWEEPS)
    assert result.iterations == SWEEPS
    M, (residual_M, residual_U) = _reference(result.M[0], result.U[-1], average_u)
    np.testing.assert_allclose(result.M, M, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result.metadata["l2distm_rel"], residual_M, rtol=1e-10)
    np.testing.assert_allclose(result.metadata["l2distu_rel"], residual_U, rtol=1e-10)
