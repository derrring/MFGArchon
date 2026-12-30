"""`FPFDMSolver.build_advection_operator` is the matrix the solve moves the density with (#2338). That it is the transpose of
HJB-FDM's linearised operator is in `test_hjb_fdm_exact_solutions.py`."""

from __future__ import annotations

import warnings

import numpy as np

from mfgarchon import MFGProblem
from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc


def _operator_problem(grid: TensorProductGrid) -> MFGProblem:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MFGProblem(
            geometry=grid,
            Nt=8,
            T=0.4,
            volatility=0.05,
            components=MFGComponents(
                m_initial=lambda x: np.ones_like(np.asarray(x[0])),
                u_terminal=lambda x: np.zeros_like(np.asarray(x[0])),
                hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)),
            ),
        )


def test_the_fp_operator_is_the_scheme_the_solver_is_configured_with():
    """`build_advection_operator` reads ``advection_scheme``: a transposition check of another scheme's operator would
    say nothing of the one that is solved (#2338)."""
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[41], boundary_conditions=no_flux_bc(dimension=1))
    x = grid.coordinates[0]
    u = np.cos(4 * np.pi * x) + 0.1 * x
    upwind, centered = (
        FPFDMSolver(_operator_problem(grid), advection_scheme=scheme).build_advection_operator(u)
        for scheme in ("divergence_upwind", "divergence_centered")
    )
    assert float(np.abs((upwind - centered).toarray()).max()) > 1.0


def test_the_fp_operator_wraps_on_a_periodic_axis_and_leaves_a_no_flux_wall_empty():
    """The wall rows are the ones the solve assembles (#2338). On a ramp every face flows one way, so on a periodic axis
    row 0 reaches across the seam to node 9: node 10 repeats node 0. A no-flux wall's row is its handler's."""
    walled = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1))
    circle = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], periodic_dims=(0,))
    ramp = walled.coordinates[0].copy()
    on_walls, on_circle = (
        FPFDMSolver(_operator_problem(grid)).build_advection_operator(ramp).toarray() for grid in (walled, circle)
    )
    assert 9 in np.flatnonzero(on_circle[0])
    assert not np.any(on_walls[[0, -1]])
