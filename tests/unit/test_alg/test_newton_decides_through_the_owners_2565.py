"""NewtonMFGSolver stops on the outer tolerances, as the other coupled routes do (#2565).

Its residual is the map's output less its input, which is what the outer tolerance bounds (docs/user/CONVENTIONS.md § *What a
tolerance bounds*), so both of its phases take the criteria of `check_convergence_criteria`.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling import NewtonMFGSolver
from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.utils.convergence import sweep_change
from mfgarchon.utils.numerical.nonlinear_solvers import NewtonSolver


def _solve(**kw):
    """The result, and the relative change that the map makes at the pair returned."""
    x = np.linspace(0.0, 1.0, 6)
    scale = 1.0 / np.trapezoid(np.exp(-20 * (x - 0.4) ** 2), x)
    problem = MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0), coupling=lambda m: 0.5 * m),
            volatility=0.3,
        ),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[6], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(
            m_initial=lambda x: scale * np.exp(-20 * (x[0] - 0.4) ** 2), u_terminal=lambda x: 0.0 * x[0], T=0.3
        ),
        Nt=2,
    )
    solver = NewtonMFGSolver(problem, HJBFDMSolver(problem), FPFDMSolver(problem))
    result = solver.solve(max_iterations=30, verbose=False, **kw)
    _, F_U, F_M = solver.mfg_residual.compute_residual(result.U, result.M, return_components=True)
    l2 = problem.spatial_measure().l2_norm
    change = sweep_change(result.U + F_U, result.U, result.M + F_M, result.M, problem.dt, l2=l2)
    return result, max(change["l2distu_rel"], change["l2distm_rel"])


def test_the_outer_tolerance_decides_newtons_own_iterations():
    """A looser tolerance stops Newton earlier, and a converged result is within its bound. Mutant: a bound of Newton's
    own in place of `tolerance` or `absolute_tolerance`."""
    loose, loose_change = _solve(tolerance=1e-3)
    tight, tight_change = _solve(tolerance=1e-12)
    absolute, _ = _solve(tolerance=1e-3, absolute_tolerance=1e-10)
    assert loose.converged
    assert tight.converged
    assert absolute.converged
    assert loose_change < 1e-3
    assert tight_change < 1e-12
    steps = [result.metadata["newton_iterations"] for result in (loose, tight, absolute)]
    assert steps[0] < min(steps[1:]), steps


def test_a_newton_solver_given_no_verdict_keeps_its_norm_test():
    """`NewtonSolver` alone stops at the first iterate whose residual norm is under its tolerance; with a verdict, that
    decides, and it is handed F at the iterate."""

    def F(x):
        return x**2 - 2.0

    # From 1.0 the residuals are 0.25, 6.9e-3, 6.0e-6, 4.5e-12
    x, info = NewtonSolver(tolerance=1e-6, line_search=False, norm=np.linalg.norm).solve(F, 1.0)
    assert info.converged
    assert info.residual_history[-1] < 1e-6 <= info.residual_history[-2]
    assert x == pytest.approx(np.sqrt(2.0), abs=1e-9)
    # The fourth step reaches that iterate (#3219)
    for budget in (3, 4):
        solver = NewtonSolver(max_iterations=budget, tolerance=1e-6, line_search=False, norm=np.linalg.norm)
        assert solver.solve(F, 1.0)[1].converged == (budget == 4)

    seen = []

    def verdict(x_k, F_k):
        seen.append((float(x_k), float(F_k)))
        return len(seen) == 2, "second iterate"

    _, info = NewtonSolver(tolerance=1e-10, line_search=False, norm=np.linalg.norm).solve(F, 1.0, converged=verdict)
    assert info.iterations == 2
    assert all(f == F(x_k) for x_k, f in seen)
