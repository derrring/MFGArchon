"""An inner nonlinear iteration that exhausts its budget hands its failure to one owner (#2644).

The HJB wrapper, `base_hjb.report_inner_solve_failure`, hands the failure to the one owner,
`mfgarchon.utils.exceptions.report_inner_failure`, which raises a `ConvergenceError` by default; under
`on_inner_failure="record"` it keeps the iterate, records the step for `inner_solve_failures()`, and warns. A coupled
solve records for its sweeps and reads the record at its verdict (#1878), which `test_outer_iteration.py` tests.

Each test is an oracle: a verdict, an identity, or a residual recomputed outside the solver.
"""

from __future__ import annotations

import warnings

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.gfdm_components import TaylorLeastSquares
from mfgarchon.alg.numerical.hjb_solvers import ConvergenceError, HJBGFDMSolver, InnerNewton
from mfgarchon.alg.numerical.hjb_solvers.base_hjb import InnerSolveFailure
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions


def test_a_failure_with_no_record_begun_is_refused_under_record():
    """A member that forgot to begin its record raised standalone, but inside a coupler it warned and dropped the
    failure, so the coupler read an empty record and certified (#2644 review 1, S9)."""
    from mfgarchon.alg.numerical.hjb_solvers.base_hjb import report_inner_solve_failure

    failure = InnerSolveFailure(t_idx=0, residual=1.0, tolerance=1e-6, steps=1, reason="budget exhausted", measure="m")
    with pytest.raises(RuntimeError, match="began none"):
        report_inner_solve_failure(failure, policy="record", record=None, solver="AMember")


def test_the_weak_form_newton_refuses_an_exhausted_budget_and_records_it_when_asked():
    """It logged on a logger that does not propagate and returned the iterate. #2642's P1 problem, at one Newton
    iteration a step: refused by default; under "record", every recorded step is a failure the record names."""
    from mfgarchon.alg.numerical.fem.hjb_fem_solver import HJBFEMSolver
    from mfgarchon.geometry.boundary import dirichlet_bc
    from mfgarchon.geometry.meshes.mesh_1d import Mesh1D

    mesh = Mesh1D(bounds=(0.0, 1.0), num_elements=16)
    mesh.generate_mesh()
    mesh.boundary_conditions = dirichlet_bc(value=0.7, dimension=1)
    model = Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)), volatility=0.4)
    cond = Conditions(m_initial=lambda x: 1.0 + 0.0 * x[0], u_terminal=lambda x: 0.0, T=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fem = HJBFEMSolver(MFGProblem(model=model, domain=mesh, conditions=cond, Nt=8), order=1)
    size = fem._disc.dof_coordinates.shape[0]
    args = {
        "M_density": np.ones((9, size)),
        "U_terminal": np.zeros(size),
        "use_newton": True,
        "max_newton_iterations": 1,
    }
    with pytest.raises(ConvergenceError, match="Newton iteration budget exhausted"):
        fem.solve_hjb_system(**args)
    fem.on_inner_failure = "record"
    with pytest.warns(RuntimeWarning, match="Newton iteration budget exhausted"):
        fem.solve_hjb_system(**args)
    assert fem.inner_solve_failures(), "a one-iteration budget recorded no step"
    # a budget below 1 took no step and handed back the terminal value as every step's answer (#2644 review 1, S1)
    with pytest.raises(ValueError, match="budget of at least 1"):
        fem.solve_hjb_system(**{**args, "max_newton_iterations": 0})


def test_hjb_gfdm_records_the_residual_of_the_step_it_returns():
    """The recorded residual is the L2 norm, in the problem's measure, of the returned step's residual: at the level that
    the record names, (u - u_next) / dt + |u_x|^2 / 2 - sigma^2 / 2 u_xx, and u - g at the walls."""
    L, T, NX, NT = 2.0, 1.0, 21, 10
    x = np.linspace(0.0, L, NX)
    bc = BoundaryConditions(
        dimension=1,
        segments=[
            BCSegment(name="a", bc_type=BCType.DIRICHLET, value=0.7, boundary="x_min"),
            BCSegment(name="b", bc_type=BCType.DIRICHLET, value=0.4, boundary="x_max"),
        ],
    )
    grid = TensorProductGrid(bounds=[(0.0, L)], Nx_points=[NX], boundary_conditions=bc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = MFGProblem(
            model=Model(
                hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)), volatility=0.5
            ),
            domain=grid,
            conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=T),
            Nt=NT,
        )
    solver = HJBGFDMSolver(
        problem,
        collocation_points=x.reshape(-1, 1),
        stencil=TaylorLeastSquares(delta=3.0 * L / (NX - 1)),
        inner_solver=InnerNewton(max_iterations=1),
        on_inner_failure="record",
    )
    U_T, M = np.full(NX, 0.1), np.ones((NT + 1, NX)) / L
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        U = np.asarray(solver.solve_hjb_system(M_density=M, U_terminal=U_T, U_coupling_prev=np.tile(U_T, (NT + 1, 1))))
    failures = solver.inner_solve_failures()
    assert len(failures) == NT, len(failures)
    for failure in failures:
        u, after = U[failure.t_idx], U[failure.t_idx + 1]
        slope, curvature = solver.rows.gradient[0] @ u, solver.rows.laplacian @ u
        residual = (u - after) / (T / NT) + slope**2 / 2 - 0.5**2 / 2 * curvature
        residual[[0, -1]] = u[[0, -1]] - [0.7, 0.4]
        np.testing.assert_allclose(failure.residual, problem.spatial_measure().l2_norm(residual), rtol=1e-12)
