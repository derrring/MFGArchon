"""HJB-GFDM's Newton step imposes a Dirichlet value, and returns a root of the system it solves (#2599).

The step tested convergence, and measured its Armijo line search, on the PDE residual alone. The system it solves
replaces each boundary row with the BC's, u - g at a Dirichlet point. Two failures followed:
- **A spatially constant iterate with no source has a zero PDE residual.** The step stopped at iteration 0 and
  returned the terminal unchanged, imposing no Dirichlet value.
- **The merit read the PDE residual at the boundary points too, whose rows the step replaces with the BC's.** The
  Newton direction solves the replaced system and need not descend that merit, with any BC: the search backtracked to
  its floor, and steps ran out of iterations without converging, silently.

Measured at 52219be2 (main), on the issue's 1-D fixture:

| terminal | U(0) at x_min, x_max | final residual, boundary rows included |
|---|---|---|
| 0 | 0, 0 | not formed |
| 0.1 | 0.1, 0.1 | not formed |
| 0.1 + 0.05 x | 0.7, 0.4 | 3.0e-2 to 5.2e-3 (at 375122e5) |

In 2-D (6 x 6, g = x + 2y), the max |U - g| on the boundary was 2.9 under Newton with a constant terminal, and 0
under Howard. Newton now reads the residual with its boundary rows, and every case here imposes g; Howard is unchanged.

Convergence is not uniform. The constant and linear 1-D cases converge at every step, to below 1e-6, and a step
that does not now says so. Others still do not converge, and are now logged (#2610):
- the zero terminal, where the walls jump from 0 to 0.7 and 0.4: 8 of 10 steps, final residual about 4;
- the 2-D Newton cases: 10 of 10 steps, about 29.
On 52219be2 every step of each of these ended unconverged too, in silence: 0.81 for the zero terminal, and 7.5 and
25 in 2-D, where the walls were not imposed. So the root test below covers the constant and linear cases only.
"""

from __future__ import annotations

import warnings

import pytest

import numpy as np

from mfgarchon.alg.numerical.hjb_solvers import ConvergenceError, HJBGFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.mfg_problem import MFGProblem
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, dirichlet_bc

L, T, NX, NT = 2.0, 1.0, 21, 10
X = np.linspace(0.0, L, NX)
TERMINALS = {"zero": np.zeros(NX), "constant": np.full(NX, 0.1), "linear": 0.1 + 0.05 * X}
HOWARD = {"inner_solver": "howard"}


def _problem(grid):
    comps = MFGComponents(
        hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)),
        m_initial=lambda x: 1.0,
        u_terminal=lambda x: 0.0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MFGProblem(geometry=grid, components=comps, T=T, Nt=NT, volatility=0.5)


def _solve_1d(terminal, **solver_kwargs):
    bc = BoundaryConditions(
        dimension=1,
        segments=[
            BCSegment(name="a", bc_type=BCType.DIRICHLET, value=0.7, boundary="x_min"),
            BCSegment(name="b", bc_type=BCType.DIRICHLET, value=0.4, boundary="x_max"),
        ],
    )
    grid = TensorProductGrid(bounds=[(0.0, L)], Nx_points=[NX], boundary_conditions=bc)
    solver = HJBGFDMSolver(
        _problem(grid),
        collocation_points=X.reshape(-1, 1),
        delta=3.0 * L / (NX - 1),
        **solver_kwargs,
    )
    U_T = TERMINALS[terminal]
    M = np.ones((NT + 1, NX)) / L
    return (
        solver,
        M,
        np.asarray(solver.solve_hjb_system(M_density=M, U_terminal=U_T, U_coupling_prev=np.tile(U_T, (NT + 1, 1)))),
    )


@pytest.mark.parametrize("terminal", sorted(TERMINALS))
def test_newton_imposes_the_dirichlet_value_whatever_the_terminal(terminal):
    """The zero terminal does not converge (above), so every case solves under "record" and reads its record. What this
    asserts is imposed on the Dirichlet rows whatever the iteration does: measured at #2644's head, |U - g| on the walls
    is 0.0 at every step below NT for all three terminals, the zero one's 8 unconverged steps (t_idx 7 to 0) among them.
    So the row reads the walls from a recorded solve, and asserts the record's count (#2644 review 1, S8)."""
    solver, _, U = _solve_1d(terminal, on_inner_failure="record")
    np.testing.assert_allclose(U[:NT, 0], 0.7, rtol=0, atol=1e-12)
    np.testing.assert_allclose(U[:NT, -1], 0.4, rtol=0, atol=1e-12)
    assert len(solver.inner_solve_failures()) == (8 if terminal == "zero" else 0), solver.inner_solve_failures()


@pytest.mark.parametrize("terminal", ["constant", "linear"])
def test_each_level_is_a_root_of_the_system_its_step_solves(terminal):
    """The residual with its boundary rows, at each level returned, is below the Newton tolerance: the step
    converged rather than running out of iterations (#2599)."""
    solver, M, U = _solve_1d(terminal)
    H = solver.problem.hamiltonian_class
    for n in range(NT):
        grad, lap = solver._compute_derivatives_vectorized(U[n])
        pde = solver._compute_hjb_residual_hamiltonian(U[n], U[n + 1], M[n + 1], grad, lap, H, n * T / NT)
        _, residual = solver._apply_boundary_conditions_to_sparse_system(None, pde, n, U[n])
        assert np.linalg.norm(residual) < solver.newton_tolerance, (n, np.linalg.norm(residual))


def test_beside_an_exit_u_stays_between_its_data():
    """The HJB alone with H = |p|^2 / 2 and no running cost, so constants solve it, and by comparison u lies between the
    least and the largest of u_T and the exit's value: here -1 and 1. A line search that weighs the exit's row against
    the PDE's refuses the first full step, and Newton then ends on another root, which goes down to -3.5, with no
    failure (#3266)."""
    exit_at_right = BoundaryConditions(
        dimension=1,
        segments=[BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=1.0, boundary="x_max")],
        default_bc=BCType.NO_FLUX,
    )
    x = np.linspace(0.0, 1.0, 41)
    components = MFGComponents(
        hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)),
        m_initial=lambda x: 1.0,
        u_terminal=lambda x: np.cos(np.pi * x[0]),
    )
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[41], boundary_conditions=exit_at_right)
    problem = MFGProblem(geometry=grid, components=components, T=1.0, Nt=NT, volatility=1.0)
    solver = HJBGFDMSolver(problem, collocation_points=x[:, None])
    U = np.asarray(solver.solve_hjb_system(np.ones((NT + 1, 41)), np.cos(np.pi * x), np.zeros((NT + 1, 41))))
    assert np.abs(U).max() < 1.02, (U.min(), U.max())


@pytest.mark.parametrize("iterations", [1, None], ids=["one iteration", "the default"])
def test_newton_says_when_it_runs_out_of_iterations(iterations):
    """It returned its last iterate in silence, which hid #2599, then said so in a log line no caller could see. The
    constant case needs 2 to 4 iterations a step: given one, the solve is refused by default, and under "record" every
    step warns and is recorded; given the default, none is (#2644)."""
    kwargs = {} if iterations is None else {"max_newton_iterations": iterations}
    if iterations == 1:
        with pytest.raises(ConvergenceError, match="HJB-GFDM Newton iteration budget exhausted"):
            _solve_1d("constant", **kwargs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver, _, _ = _solve_1d("constant", on_inner_failure="record", **kwargs)
    warned = [w for w in caught if "HJB-GFDM Newton iteration budget exhausted" in str(w.message)]
    expected = NT if iterations == 1 else 0
    assert len(warned) == expected, [str(w.message) for w in warned][:2]
    assert len(solver.inner_solve_failures()) == expected, solver.inner_solve_failures()


@pytest.mark.parametrize("inner", ["newton", "howard"])
@pytest.mark.parametrize("terminal", ["constant", "linear"])
def test_both_inner_solvers_impose_it_in_2d(inner, terminal):
    n = 6
    xs = np.linspace(0.0, 1.0, n)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)], Nx_points=[n, n], boundary_conditions=dirichlet_bc(dimension=2, value=0.0)
    )
    kwargs = HOWARD if inner == "howard" else {}
    # 2-D Newton does not converge here (above), so both solve under "record" and read the record. The walls asserted
    # below are imposed on the Dirichlet rows whatever the iteration does: measured at #2644's head, |U - g| there is 0.0
    # at every step below NT, Newton's 10 unconverged ones among them; so the row asserts the record's count (#2644
    # review 1, S8).
    solver = HJBGFDMSolver(
        _problem(grid),
        collocation_points=pts,
        delta=0.5,
        boundary_conditions=dirichlet_bc(dimension=2, value=lambda x: x[0] + 2 * x[1]),
        on_inner_failure="record",
        **kwargs,
    )
    U_T = np.full(n * n, 0.1) if terminal == "constant" else 0.1 + 0.05 * pts[:, 0]
    U = np.asarray(
        solver.solve_hjb_system(
            M_density=np.ones((NT + 1, n * n)), U_terminal=U_T, U_coupling_prev=np.tile(U_T, (NT + 1, 1))
        )
    )
    walls = solver.boundary_indices
    g = pts[walls, 0] + 2 * pts[walls, 1]
    assert np.abs(U[:NT][:, walls] - g).max() < 1e-12
    assert len(solver.inner_solve_failures()) == (NT if inner == "newton" else 0), solver.inner_solve_failures()
