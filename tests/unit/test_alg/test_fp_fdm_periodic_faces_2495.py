"""FP-FDM refuses a grid periodic on some axes only (#2495, #3125).

ADMISSION (#2257). Class 1, a refusal test by reading: FP-FDM wraps every axis or none -- a wall node is assembled
by a handler that cannot wrap -- so a channel, periodic on one axis and walled on the other, would be solved as no-flux
on every face, with no error. The grid declares which axes wrap (`periodic_axes`), and the refusal is checked at
hand-over and where the wall handlers are dispatched.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.fp_solvers.fp_fdm_time_stepping import solve_fp_nd_full_system
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions

N, NT = 17, 15


def _faces(bc_type, axes="xy"):
    return [BCSegment(name=f"{a}_{s}", bc_type=bc_type, boundary=f"{a}_{s}") for a in axes for s in ("min", "max")]


def _problem(grid):
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0)), volatility=0.3),
        domain=grid,
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.3),
        Nt=NT,
    )
    X, Y = np.meshgrid(*grid.coordinates, indexing="ij")
    m0 = 1 + 0.5 * np.cos(2 * np.pi * (X - 0.2)) * np.sin(2 * np.pi * Y)
    U = np.broadcast_to(0.5 * np.sin(2 * np.pi * X), (NT + 1, N, N)).copy()
    return problem, m0, U


def _channel():
    """No-flux on the x faces, y periodic, declared by the grid."""
    bc = BoundaryConditions(dimension=2, segments=_faces(BCType.NO_FLUX, "x"))
    return TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[N, N], boundary_conditions=bc, periodic_dims=(1,))


@pytest.mark.parametrize("entry", ["construction", "assembly"])
@pytest.mark.parametrize(
    ("grid_factory", "error", "refusal"),
    [pytest.param(_channel, NotImplementedError, r"declares axes \[1\] of 2 periodic", id="channel")],
)
def test_a_bc_periodic_on_some_faces_only_is_refused_2495(grid_factory, error, refusal, entry):
    """FP-FDM cannot wrap one axis and wall another: a channel was solved as no-flux on every face."""
    problem, m0, U = _problem(grid_factory())
    run = (
        (lambda: FPFDMSolver(problem))
        if entry == "construction"
        else (lambda: solve_fp_nd_full_system(m0, U, problem, show_progress=False))
    )
    with pytest.raises(error, match=refusal):
        run()
