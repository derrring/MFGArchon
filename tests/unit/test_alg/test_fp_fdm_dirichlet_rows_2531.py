"""FP-FDM Dirichlet rows hold their value under a source (#2531).

A Dirichlet row reads m = g, a constraint rather than a balance, so a source does not enter it.

The fixtures put the Dirichlet wall on x_max only, with no-flux on x_min.
"""

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, no_flux_bc

N, NT, T, SIGMA = 21, 10, 0.5, 0.4
DT = T / NT


def _wall_on_x_max(g: float = 0.7) -> BoundaryConditions:
    return BoundaryConditions(
        dimension=1,
        segments=[
            BCSegment(name="wall", bc_type=BCType.NO_FLUX, boundary="x_min"),
            BCSegment(name="exit", bc_type=BCType.DIRICHLET, boundary="x_max", value=g),
        ],
    )


def _problem(bc, nt: int = NT, **problem_kw) -> MFGProblem:
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[N], boundary_conditions=bc)
    x = np.linspace(0.0, 1.0, N)
    bump = lambda z: np.exp(-20 * (np.asarray(z, dtype=float) - 0.6) ** 2)  # noqa: E731
    scale = 1.0 / np.trapezoid(bump(x), x)
    return MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)), volatility=SIGMA
        ),
        domain=grid,
        conditions=Conditions(
            m_initial=lambda x: scale * bump(x[0]), u_terminal=lambda x: 0.0 * np.asarray(x[0], dtype=float), T=T
        ),
        Nt=nt,
        **problem_kw,
    )


def _constant(value: float):
    return lambda t, x: np.full(np.asarray(x).shape[0], value)


def _solve(solver, source):
    x = np.linspace(0.0, 1.0, N)
    return np.asarray(
        solver.solve_fp_system(np.exp(-20 * (x - 0.6) ** 2), drift_field=np.zeros((NT + 1, N)), source_term=source)
    )


def test_a_shared_exit_holds_zero_under_a_source():
    """Main held it at dt*S = 0.05 for S = 1 at dt = 0.05."""
    M = _solve(FPFDMSolver(_problem(_wall_on_x_max())), _constant(1.0))
    assert np.all(M[1:, -1] == 0.0)


def test_an_explicit_dirichlet_holds_g_under_a_source():
    """The FP's own DIRICHLET(0.7) is a prescribed density; main held it at 0.7 + dt*S = 0.75."""
    solver = FPFDMSolver(_problem(no_flux_bc(dimension=1)), boundary_conditions=_wall_on_x_max(0.7))
    M = _solve(solver, _constant(1.0))
    np.testing.assert_allclose(M[1:, -1], 0.7, rtol=0, atol=1e-12)


def test_the_source_still_enters_every_balance_row():
    """Moving the Dirichlet rows after the source must not drop it elsewhere: on no-flux walls the
    divergence form conserves, so the mass grows by exactly dt*S*|domain| per step."""
    grid_problem = _problem(no_flux_bc(dimension=1))
    M = _solve(FPFDMSolver(grid_problem), _constant(1.0))
    mass = np.array([grid_problem.geometry.integrate(m) for m in M])
    np.testing.assert_allclose(np.diff(mass), DT * 1.0, rtol=1e-10)


def test_problem_solve_holds_a_shared_exit_at_zero_under_a_problem_source():
    """The route #2531 was measured on: plain problem.solve, a shared exit, a problem-level source."""
    problem = _problem(_wall_on_x_max(), nt=20, source_term_fp=lambda t, x, v, m: np.full(np.asarray(m).shape, 1.0))
    result = problem.solve(scheme="fdm_upwind", max_iterations=40, tolerance=1e-6)
    M = np.asarray(result.M)
    # Picard damps each iterate toward the initial guess, which is nonzero at the exit, so the bound is the
    # Picard tolerance. Before the fix the exit held 0.025 here (dt*S).
    assert np.abs(M[1:, -1]).max() < 1e-6


def test_the_callable_drift_step_refuses_walls_with_no_common_condition():
    """Its Laplacian carries no boundary term, so faces declared one by one, with no ``default_bc``, are refused (#2924)."""
    faces = [BCSegment(name=face, bc_type=BCType.NO_FLUX, boundary=face) for face in ("x_min", "x_max")]
    solver = FPFDMSolver(
        _problem(no_flux_bc(dimension=1)), boundary_conditions=BoundaryConditions(dimension=1, segments=faces)
    )
    with pytest.raises(NotImplementedError, match="no-flux on all walls"):
        solver.solve_fp_system(np.ones(N), drift_field=lambda t, x, m: np.zeros_like(m), show_progress=False)


def _fall_through(g: float) -> BoundaryConditions:
    """No-flux on x_min, and x_max left to a DIRICHLET ``default_bc``."""
    return BoundaryConditions(
        dimension=1,
        segments=[BCSegment(name="wall", bc_type=BCType.NO_FLUX, boundary="x_min")],
        default_bc=BCType.DIRICHLET,
        default_value=g,
    )


@pytest.mark.parametrize("source", [None, 1.0], ids=["no_source", "source"])
def test_a_dirichlet_default_fall_through_wall_holds_its_value(source):
    """The matrix gave the fall-through wall an identity row, and the RHS loop, gated on segments alone,
    never wrote its value: the wall held its initial 0.0408, or climbed 0.0908 -> 0.5408 under S = 1."""
    src = None if source is None else _constant(source)
    explicit = _solve(FPFDMSolver(_problem(no_flux_bc(dimension=1)), boundary_conditions=_fall_through(0.7)), src)
    np.testing.assert_allclose(explicit[1:, -1], 0.7, rtol=0, atol=1e-12)
    shared = _solve(FPFDMSolver(_problem(_fall_through(0.7))), src)
    assert np.all(shared[1:, -1] == 0.0), "a shared Dirichlet default is an exit"


def test_the_source_still_reaches_the_interior_beside_a_dirichlet_wall():
    """Linearity: the source's contribution is the solve with dt*S on the balance rows and 0 on the wall.
    A positive source therefore raises every interior value; a reorder that dropped the source whenever a
    Dirichlet row exists would leave the difference at zero."""
    solver = FPFDMSolver(_problem(_wall_on_x_max()))
    difference = _solve(solver, _constant(1.0)) - _solve(solver, None)
    assert np.all(difference[1:, 1:-1] > 0.0)
    assert np.all(difference[1:, -1] == 0.0)
