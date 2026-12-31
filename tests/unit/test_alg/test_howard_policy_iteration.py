"""What Howard's policy iteration takes from a Hamiltonian, and what it refuses.

`HJBGFDMSolver(inner_solver="howard")` solves through the control cost's Lagrangian: it takes H apart into the cost's own
Hamiltonian, |p|^2 / 2 where H declares none, and a rest free of p. For any other H that is another problem, and it is
refused. That the solve is right is in `test_gfdm_exact_solutions.py`.
"""

from __future__ import annotations

import pytest
from test_gfdm_exact_solutions import DT, NT, T, _cloud, _grid_nodes, _on_the_interval

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.gfdm_components import JointSOCP
from mfgarchon.alg.numerical.hjb_solvers import HJBGFDMSolver, HJBHowardSolver
from mfgarchon.core.hamiltonian import (
    CongestionHamiltonian,
    HamiltonianBase,
    L1ControlCost,
    QuadraticControlCost,
    SeparableHamiltonian,
)
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import dirichlet_bc
from mfgarchon.utils.exceptions import ConvergenceError

pytestmark = pytest.mark.filterwarnings("ignore")

SIGMA = 0.6


class _Undeclared(HamiltonianBase):
    """H and dH/dp from two functions of (t, x, p, m), with no cost, potential or coupling to read."""

    def __init__(self, value, slope):
        super().__init__()
        self.value, self.slope = value, slope

    def __call__(self, t, x, p, m):
        return self.value(t, x, np.asarray(p, dtype=float), np.asarray(m, dtype=float))

    def dp(self, t, x, p, m):
        return self.slope(t, x, np.asarray(p, dtype=float), np.asarray(m, dtype=float))


def _problem(hamiltonian, d, value, sigma=SIGMA):
    walls = dirichlet_bc(dimension=d, value=value)
    return MFGProblem(
        model=Model(hamiltonian=hamiltonian, volatility=sigma),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)] * d, Nx_points=[7] * d, boundary_conditions=walls),
        conditions=Conditions(m_initial=lambda x: 1.0 + 0.0 * x[0], u_terminal=lambda x: 0.0, T=T),
        Nt=NT,
    )


def _square(p):
    return np.sum(p**2, axis=-1)


@pytest.mark.parametrize("inner", ["howard", "newton"])
def test_a_part_of_h_that_is_free_of_p_is_solved_though_h_does_not_declare_it(inner):
    """u = (1 + T - t) (0.7 x - 0.9 x^2) solves the equation with H = |p|^2 / 2 - (1 + t) cos(2 pi x) - log m and the source
    below; the stencils reproduce a quadratic. Howard once dropped such a part and solved with |p|^2 / 2 (#2011)."""

    def u(t, x):
        return (1 + T - t) * (0.7 * x[0] - 0.9 * x[0] ** 2)

    def rest(t, x, m):
        return -(1 + t) * np.cos(2 * np.pi * x[0]) - np.log(m)

    def density(t, x):
        return 1.0 + t + 0.5 * np.sin(2 * np.pi * x[0])

    def source(t, x):
        slope, curvature = (1 + T - t) * (0.7 - 1.8 * x[0]), -(1 + T - t) * 1.8
        return u(T, x) + slope**2 / 2 + rest(t, x, density(t + DT, x)) - SIGMA**2 / 2 * curvature

    hamiltonian = _Undeclared(lambda t, x, p, m: _square(p) / 2 + rest(t, x, m), lambda t, x, p, m: p)
    points = _grid_nodes(1, 7)
    x = (points[:, 0],)
    solver = HJBGFDMSolver(
        _problem(hamiltonian, 1, u), collocation_points=points, delta=0.5, inner_solver=inner, newton_tolerance=1e-10
    )
    given = np.stack([density(n * DT, x) for n in range(NT + 1)])
    solved = np.asarray(solver.solve_hjb_system(given, u(T, x), np.zeros_like(given), source_term=source))
    np.testing.assert_allclose(solved[0], u(0.0, x), rtol=0, atol=1e-6)


#: The largest slope of u_T = 6 x over the points, and so the momentum that the solve visits.
SLOPE = 6.0


def _bump(p):
    """A smooth bump on 0.75 < |p| / SLOPE < 1.25, and its slope in |p|^2."""
    q, low, high = _square(p) / SLOPE**2, 0.5625, 1.5625
    up, down = np.maximum(0.0, q - low), np.maximum(0.0, high - q)
    return up**2 * down**2, 2 * up * down * (down - up) / SLOPE**2


ANOTHER_COST = {
    "of another size": (lambda t, x, p, m: _square(p) / 4, lambda t, x, p, m: p / 2),
    "that the density divides": (lambda t, x, p, m: _square(p) / 2 / m, lambda t, x, p, m: p / m[..., None]),
    "of the direction": (
        lambda t, x, p, m: p[..., 0] ** 2 / 2 + 2 * p[..., 1] ** 2,
        lambda t, x, p, m: p * np.array([1.0, 4.0]),
    ),
    "that departs at the slopes of the solve only": (
        lambda t, x, p, m: _square(p) / 2 + _bump(p)[0],
        lambda t, x, p, m: p * (1 + 2 * _bump(p)[1])[..., None],
    ),
    "that is NaN at one slope": (
        lambda t, x, p, m: np.where(np.abs(_square(p) - 1.0) < 1e-9, np.nan, _square(p) / 2),
        lambda t, x, p, m: p,
    ),
}


def _doubled_at(level):
    """|p|^2 / 2, but twice that at one level of the grid."""

    def size(t):
        return 2.0 if abs(t - level * DT) < DT / 2 else 1.0

    return _Undeclared(lambda t, x, p, m: size(t) * _square(p) / 2, lambda t, x, p, m: size(t) * p)


def _refused_hamiltonians():
    for name, functions in ANOTHER_COST.items():
        yield pytest.param(_Undeclared(*functions), "_Undeclared", id=name)
    for level in range(NT):
        yield pytest.param(_doubled_at(level), "_Undeclared", id=f"of another size at level {level} only")
    congestion = CongestionHamiltonian(QuadraticControlCost(), congestion_factor=lambda m: 1.0 + m)
    yield pytest.param(congestion, "CongestionHamiltonian", id="a congestion")
    yield pytest.param(SeparableHamiltonian(L1ControlCost()), "L1ControlCost", id="an L1 cost")


@pytest.mark.parametrize(("hamiltonian", "named"), list(_refused_hamiltonians()))
def test_a_hamiltonian_with_another_control_cost_is_refused(hamiltonian, named):
    points = _grid_nodes(2, 7)
    problem = _problem(hamiltonian, 2, lambda t, x: SLOPE * x[0])
    solver = HJBGFDMSolver(problem, collocation_points=points, delta=0.4, inner_solver="howard")
    density = np.ones((NT + 1, len(points)))
    density[2] += points[:, 0]
    with pytest.raises(NotImplementedError, match=named):
        solver.solve_hjb_system(density, SLOPE * points[:, 0], np.zeros_like(density))


@pytest.mark.parametrize("advection", ["upwind_projection", "upwind_per_axis", "HJBGFDMSolver's"])
def test_one_sided_advection_keeps_u_above_its_data(advection):
    """H(0) = 0, so constants solve the equation. On `JointSOCP`'s rows inside Dirichlet walls every matrix of the one-sided
    iteration is an M-matrix, and u stays above the least of its data. With central advection it goes below."""
    pytest.importorskip("cvxpy", reason="JointSOCP needs cvxpy (the `numerical` extra)")
    points, boundary = _cloud(7)
    problem = _problem(SeparableHamiltonian(QuadraticControlCost()), 2, 0.0, sigma=0.05)
    solver = HJBGFDMSolver(
        problem,
        collocation_points=points,
        boundary_indices=boundary,
        delta=0.75,
        stencil=JointSOCP(),
        inner_solver="howard",
    )
    if advection != "HJBGFDMSolver's":
        solver = _howard(
            solver,
            discretisation=advection,
            control_lagrangian=lambda alpha: _square(alpha) / 2,
            use_provider_bc_rows=True,
            max_iter=100,
        )
    density = np.ones((NT + 1, len(points)))
    for seed in range(4):
        end = np.random.default_rng(seed).uniform(-0.1, 0.1, len(points))
        solved = np.asarray(solver.solve_hjb_system(density, end))
        assert solved.min() > end.min() - 1e-9, (seed, solved.min(), end.min())


def _howard(provider, **options):
    given = {"alpha_star": lambda t_idx, x, p, m: -p, **options}
    return HJBHowardSolver(provider.problem, provider, **given)


GUARDED = {"alpha_star": None, "discretisation": "guarded_fan", "control_cost": QuadraticControlCost()}
REFUSED = {
    "another discretisation": ({"discretisation": "upwind"}, ValueError, "discretisation"),
    "a cost beside a policy": ({"control_cost": QuadraticControlCost()}, ValueError, "control_cost"),
    "a policy beside the fan's": ({**GUARDED, "alpha_star": lambda t_idx, x, p, m: -p}, ValueError, "alpha_star"),
    "a Lagrangian beside the fan's": ({**GUARDED, "control_lagrangian": _square}, ValueError, "control_lagrangian"),
    "a tensor": ({"volatility": np.eye(1), "volatility_kind": "tensor"}, NotImplementedError, "tensor"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_an_input_that_howard_would_not_read_is_refused(case):
    options, error, named = REFUSED[case]
    provider, _ = _on_the_interval()
    with pytest.raises(error, match=named):
        _howard(provider, **options)


@pytest.mark.parametrize(
    ("given", "named"),
    [
        ({"cross_density": np.ones((1, NT + 1, 21))}, "cross-density"),
        ({"source_term": lambda t, x: 1.0 + 0.0 * x[0]}, "source_term"),
        ({"volatility": 0.5}, "volatility"),
    ],
    ids=lambda given: "" if isinstance(given, str) else next(iter(given)),
)
def test_an_input_that_howards_solve_would_not_read_is_refused(given, named):
    provider, points = _on_the_interval()
    with pytest.raises(NotImplementedError, match=named):
        _howard(provider).solve_hjb_system(None, points[:, 0], **given)


@pytest.mark.parametrize("case", ["a cost that is NaN at one level", "a wall whose row stays the equation's"])
def test_a_step_that_has_no_solution_is_refused(case):
    if case.startswith("a cost"):
        provider, points = _on_the_interval()
        howard = _howard(provider, running_cost=lambda t_idx: np.full(21, np.nan if t_idx == 2 else 0.0))
    else:
        # Under ghost nodes a wall's row is the equation's, which Howard has no stencil for.
        provider, points = _on_the_interval(use_ghost_nodes=True)
        howard = _howard(provider, use_provider_bc_rows=True)
    with pytest.raises(RuntimeError, match="HJBHowardSolver"):
        howard.solve_hjb_system(None, points[:, 0] ** 2)


def test_a_step_whose_policy_did_not_settle_is_refused_or_recorded():
    provider, points = _on_the_interval()
    with pytest.raises(ConvergenceError, match="HJBHowardSolver"):
        _howard(provider, max_iter=1).solve_hjb_system(None, points[:, 0] ** 2)
    recorder = _howard(provider, max_iter=1, on_inner_failure="record")
    recorder.solve_hjb_system(None, points[:, 0] ** 2)
    assert len(recorder.inner_solve_failures()) == NT
    # Within `HJBGFDMSolver`, at a small sigma and walls that u_T does not meet.
    given = {"inner_solver": "howard", "walls": dirichlet_bc(dimension=1, value=2.0)}
    ones = np.ones((NT + 1, 21))
    for policy in ("raise", "record"):
        solver, _ = _on_the_interval(**given, on_inner_failure=policy)
        if policy == "raise":
            with pytest.raises(ConvergenceError, match="HJBHowardSolver"):
                solver.solve_hjb_system(ones, points[:, 0] ** 2, 0 * ones, volatility=0.1)
        else:
            solver.solve_hjb_system(ones, points[:, 0] ** 2, 0 * ones, volatility=0.1)
            assert len(solver.inner_solve_failures()) > 0
