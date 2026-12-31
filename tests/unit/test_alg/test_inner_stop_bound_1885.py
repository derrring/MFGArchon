"""When the inner Newton iteration of an HJB step ends, for HJB-GFDM, the weak-form solvers and the generic solvers (#1885).

`docs/user/CONVENTIONS.md` § *What a tolerance bounds* states the bound. `test_hjb_fdm_exact_solutions.py` has the same facts
for HJB-FDM, which shares the bound's function with HJB-GFDM.
"""

from __future__ import annotations

from itertools import pairwise

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fem import HJBFEMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBGFDMSolver
from mfgarchon.alg.numerical.meshless_galerkin.hjb_solver import MeshlessGalerkinHJBSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_problem import SpatialMeasure
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import dirichlet_bc, no_flux_bc
from mfgarchon.geometry.meshes.mesh_1d import Mesh1D
from mfgarchon.utils.numerical import nonlinear_solvers as nls

pytestmark = pytest.mark.filterwarnings("ignore:initial density mass")

EPS = np.finfo(float).eps


def _hand_l2(f, w):
    return float(np.sqrt(np.sum(w * np.square(f))))


def _hand_osc(f, w, rows):
    w = np.where(rows, w, 0.0)
    return float(np.sqrt(np.sum(w * np.square(f - np.sum(w * f) / np.sum(w)))))


def _hand_bound(u, f, w, rows, *, rtol, dt, T, c=0.0):
    relative = rtol * (_hand_osc(u, w, np.ones_like(rows)) + dt * _hand_osc(f, w, rows)) / T
    return relative + 100 * EPS * (_hand_l2(u - c, w) + dt * _hand_l2(f, w)) / dt


WEAK_FORMS = ("P1", "P2", "meshless")


def _solve(path: str, *, Nt: int, s: float = 1.0, **kwargs):
    """(solver, U): one HJB solve by Newton on [0, 1], u held at its terminal value at both ends. ``s`` multiplies the
    terminal data and the control cost, so U is ``s`` times the U of ``s = 1``."""

    def u_terminal(x):
        return s * (np.cos(np.pi * np.asarray(x[0], dtype=float)) + 0.5 * np.asarray(x[0], dtype=float))

    bc = dirichlet_bc(value=lambda t, x: u_terminal(x), dimension=1)
    if path in ("meshless", "GFDM"):
        domain = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=bc)
    else:
        domain = Mesh1D(bounds=(0.0, 1.0), num_elements=10)
        domain.generate_mesh()
        domain.boundary_conditions = bc
    problem = MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=5 * s)), volatility=0.5
        ),
        domain=domain,
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=u_terminal, T=0.5),
        Nt=Nt,
    )
    points = np.linspace(0.0, 1.0, 11)
    if path == "GFDM":
        solver = HJBGFDMSolver(problem, collocation_points=points[:, None], **kwargs)
        return solver, solver.solve_hjb_system(np.ones((Nt + 1, 11)), u_terminal(points[None]))
    if path == "meshless":
        solver = MeshlessGalerkinHJBSolver(problem, points[:, None], delta=0.35)
    else:
        solver = HJBFEMSolver(problem, order=int(path[1]))
    solver.on_inner_failure = "record"
    x = solver.dof_points
    density = np.ones((Nt + 1, len(x)))
    return solver, np.asarray(solver.solve_hjb_system(density, u_terminal(x.T), use_newton=True, **kwargs))


# A budget of a few corrections is not enough, on purpose.
@pytest.mark.filterwarnings("ignore:.*did not converge:RuntimeWarning")
@pytest.mark.parametrize("path", WEAK_FORMS)
def test_the_weak_form_stop_reads_the_hand_bound_and_norm(path):
    """The first step under budgets of 1 to 6 corrections, whose differences are its corrections. The record under a
    budget of 2 holds the norm of the second one over dt, and the bound with the first one over dt in the residual's
    place. The step ends at the first correction whose norm is within that bound. P1 reads the mesh's weights, the
    others 1/n; FEM's rows leave out the two ends, which the meshless solver's weak condition does not replace."""
    dt, rtol = 0.25, 1e-7
    runs = [_solve(path, Nt=2, max_newton_iterations=k, newton_tolerance=rtol) for k in range(1, 7)]
    n = runs[0][1].shape[1]
    w = np.full(n, 1.0 / n)
    if path == "P1":
        w = np.full(n, 1.0 / (n - 1))
        w[[0, -1]] /= 2
    rows = np.full(n, True) if path == "meshless" else ~np.isin(runs[0][0].dof_points[:, 0], (0.0, 1.0))
    iterates = [runs[0][1][2], *(U[1] for _, U in runs)]
    rates = [(after - before) / dt for before, after in pairwise(iterates)]
    bound = _hand_bound(iterates[0], rates[0], w, rows, rtol=rtol, dt=dt, T=0.5)
    norms = [_hand_l2(rate, w) for rate in rates]

    (record,) = (failure for failure in runs[1][0].inner_solve_failures() if failure.t_idx == 1)
    assert record.residual == pytest.approx(norms[1], rel=1e-9, abs=0)
    assert record.tolerance == pytest.approx(bound, rel=1e-9, abs=0)
    last = max(k for k, norm in enumerate(norms) if norm > 0.0)
    assert norms[last] <= bound < norms[last - 1]


@pytest.mark.parametrize("path", [*WEAK_FORMS, "GFDM"])
def test_the_unit_of_u_is_the_callers(path):
    """A bound of 1e-6 on delta itself stopped the solve at s = 1e-6 after one correction, off a root."""
    solver, U = _solve(path, Nt=4)
    assert not solver.inner_solve_failures()
    for s in (1e-6, 1e6):
        assert np.abs(_solve(path, Nt=4, s=s)[1] / s - U).max() < 1e-10


def test_a_constant_in_u_only_adds_itself_to_gfdms_answer():
    """The equation reads u through its derivatives alone. A step that keeps the constant in its unknown has its rounding
    times the diffusion's ``4 D / h^2`` in the residual, and ends early on a bound that grows with it (#3183)."""
    x, levels = np.linspace(0.0, 1.0, 201), 21
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=2.0),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[x.size], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=1.0),
        Nt=levels - 1,
    )

    def answer(constant):
        solver = HJBGFDMSolver(problem, collocation_points=x[:, None])
        return solver.solve_hjb_system(np.ones((levels, x.size)), 0.1 * np.cos(np.pi * x) + constant) - constant

    np.testing.assert_allclose(answer(1e8), answer(0.0), rtol=0, atol=1e-6)


@pytest.mark.parametrize("path", ["GFDM", "P1"])
def test_a_tolerance_that_any_step_meets_is_refused(path):
    with pytest.raises(ValueError, match="newton_tolerance"):
        _solve(path, Nt=1, newton_tolerance=float("inf"))


def test_rows_is_a_boolean_mask_of_the_weights_shape_and_an_empty_one_has_no_mean():
    measure = SpatialMeasure(np.array([0.25, 0.5, 0.25]), "probe")
    f = np.array([1.0, 2.0, 4.0])
    with pytest.raises(ValueError, match="rows"):
        measure.l2_deviation(f, rows=np.array([1, 0, 1]))
    with pytest.raises(ValueError, match="rows"):
        measure.mean(f, rows=np.zeros(3, dtype=bool))
    assert measure.l2_deviation(f, rows=np.zeros(3, dtype=bool)) == 0.0
    np.testing.assert_array_equal(measure.l2_deviation(np.ones((4, 3)), rows=np.zeros(3, dtype=bool)), np.zeros(4))
    rows = np.array([True, True, False])
    assert measure.mean(f, rows=rows) == pytest.approx((0.25 * 1 + 0.5 * 2) / 0.75, rel=1e-15, abs=0)


@pytest.mark.parametrize("kind", ["fixed_point", "newton"])
def test_a_solve_stops_on_the_bound_it_is_handed_and_a_solver_built_without_one_refuses_none(kind):
    def norm(v):
        return float(np.abs(np.asarray(v, dtype=float)).max())

    if kind == "fixed_point":  # G halves the distance to its fixed point, 2, at each step

        def make(tol):
            return nls.FixedPointSolver(max_iterations=200, tolerance=tol, norm_type="absolute", norm=norm)

        problem = (lambda x: 0.5 * x + 1.0, np.zeros(1))
    else:  # F has the root 2, reached quadratically from 3

        def make(tol):
            return nls.NewtonSolver(max_iterations=50, tolerance=tol, sparse=False, use_jax_autodiff=False, norm=norm)

        problem = (lambda x: x**3 - 8.0, np.array([3.0]))
    handed = make(1e-14).solve(*problem, tolerance=1e-2)[1]
    own = make(1e-14).solve(*problem)[1]
    assert handed.converged
    assert own.converged
    assert handed.iterations < own.iterations, f"{kind}: the solve did not stop on the bound it was handed"
    with pytest.raises(ValueError, match="tolerance=None"):
        make(None).solve(*problem)
