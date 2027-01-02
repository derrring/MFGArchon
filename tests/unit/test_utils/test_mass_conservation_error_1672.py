"""`result.mass_conservation_error` is the drift of a mass that the FP equation conserves, and None where there is none
to measure: 0.0 is a measurement (#1672, #2846)."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import MFGProblem
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver, FPParticleSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, flux_bc, mixed_bc, no_flux_bc, robin_bc
from mfgarchon.utils.solver_result import SolverResult

#: A wall at x = 0 and an exit at x = 1
EXIT = mixed_bc(
    [
        BCSegment(name="wall", bc_type=BCType.NO_FLUX, boundary="x_min"),
        BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=0.0, boundary="x_max"),
    ],
    dimension=1,
)


def _problem(bc=None, **kwargs):
    return MFGProblem(
        geometry=TensorProductGrid(
            bounds=[(0.0, 1.0)], Nx_points=[21], boundary_conditions=bc or no_flux_bc(dimension=1)
        ),
        Nt=10,
        T=1.0,
        volatility=1.0,
        components=MFGComponents(
            m_initial=lambda x: np.exp(-10 * (np.asarray(x[0]) - 0.5) ** 2).squeeze(),
            u_terminal=lambda x: 0.0,
            hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)),
        ),
        **kwargs,
    )


def test_an_unmeasured_field_is_none_not_zero():
    """A bare SolverResult does not claim a conservation it never measured."""
    result = SolverResult(
        U=np.zeros((2, 3)),
        M=np.zeros((2, 3)),
        iterations=1,
        error_history_U=np.zeros(1),
        error_history_M=np.zeros(1),
        solver_name="stub",
        converged=False,
    )
    assert result.mass_conservation_error is None


@pytest.mark.parametrize("fp", [FPFDMSolver, lambda problem: FPParticleSolver(problem, num_particles=500, seed=0)])
def test_the_coupled_solve_reports_the_quantity_it_documents(fp):
    """Against the trapezoid weights written out here: an end node holds half a cell, and a plain sum of M is another
    functional. Both are roundings of 0, so the tolerance is absolute; what an order-one drift reads is
    `test_the_mass_error_is_the_drift_of_the_mass_the_model_conserves`'s."""
    problem = _problem()
    result = problem.solve(hjb_solver=HJBFDMSolver(problem), fp_solver=fp(problem), max_iterations=5, verbose=False)
    weights = np.full(21, 1 / 20)
    weights[[0, -1]] /= 2
    mass = np.asarray(result.M, dtype=float) @ weights
    assert result.mass_conservation_error == pytest.approx(np.max(np.abs(mass / mass[0] - 1.0)), abs=1e-14)


@pytest.mark.parametrize(
    ("fp", "shared", "problem", "solver"),
    [
        (FPFDMSolver, EXIT, {}, {}),
        (FPParticleSolver, EXIT, {}, {"num_particles": 500, "seed": 0}),
        (FPFDMSolver, None, {}, {"boundary_conditions": flux_bc(dimension=1, value=0.1)}),
        (FPFDMSolver, None, {}, {"boundary_conditions": robin_bc(0.0, alpha=1.0, beta=1.0, dimension=1)}),
        (FPFDMSolver, None, {"source_term_fp": lambda t, x, v, m: -0.5 * m}, {}),
    ],
    ids=["an exit", "an exit for particles", "a flux wall of the solver's", "a Robin wall of the solver's", "a sink"],
)
def test_a_mass_that_the_model_changes_is_no_error(fp, shared, problem, solver):
    """What left through the wall, or went into the sink, was reported as the error of the scheme."""
    problem = _problem(shared, **problem)
    result = problem.solve(
        hjb_solver=HJBFDMSolver(problem), fp_solver=fp(problem, **solver), max_iterations=3, verbose=False
    )
    mass = problem.spatial_measure().integrate(result.M)
    assert mass[-1] < 0.9 * mass[0]
    assert result.mass_conservation_error is None
