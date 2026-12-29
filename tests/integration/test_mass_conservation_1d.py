"""The FDM Fokker-Planck step conserves the mass on the grid's own measure at no-flux walls, to rounding."""

from __future__ import annotations

import numpy as np

from mfgarchon.alg.numerical.coupling.fixed_point_iterator import FixedPointIterator
from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.mfg_problem import MFGProblem
from mfgarchon.geometry import TensorProductGrid, no_flux_bc


def _problem(n, nt, coupling, coupling_dm):
    return MFGProblem(
        geometry=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[n], boundary_conditions=no_flux_bc(dimension=1)),
        T=0.5,
        Nt=nt,
        volatility=0.3,
        components=MFGComponents(
            m_initial=lambda x: np.exp(-30 * (np.asarray(x[0]) - 0.5) ** 2),
            u_terminal=lambda x: 0.0 * np.asarray(x[0]),
            hamiltonian=SeparableHamiltonian(
                control_cost=QuadraticControlCost(control_cost=1.0), coupling=coupling, coupling_dm=coupling_dm
            ),
        ),
    )


def _worst_drift(problem, M) -> float:
    mass = np.asarray(problem.geometry.integrate(np.asarray(M, dtype=float)))
    return float(np.max(np.abs(mass - mass[0])) / mass[0])


def test_a_coupled_fdm_solve_conserves_mass():
    """At every level, whether or not the iteration has converged (#1184)."""
    problem = _problem(21, 8, lambda m: np.asarray(m), lambda m: np.ones_like(np.asarray(m)))
    result = FixedPointIterator(problem, hjb_solver=HJBFDMSolver(problem), fp_solver=FPFDMSolver(problem)).solve(
        max_iterations=3, tolerance=1e-4
    )
    assert _worst_drift(problem, result.M) < 1e-10


def test_the_explicit_drift_paths_diffusion_conserves_mass():
    """A callable drift takes a path of its own; with no drift, only its diffusion step runs (#1184)."""
    problem = _problem(51, 50, lambda m: 0.0 * np.asarray(m), lambda m: 0.0 * np.asarray(m))
    m0 = np.exp(-30 * (np.linspace(0.0, 1.0, 51) - 0.5) ** 2)
    M = FPFDMSolver(problem).solve_fp_system(m0, drift_field=lambda t, x, m: np.zeros(51), volatility=0.3)
    assert _worst_drift(problem, M) < 1e-12
