"""`HJBSemiLagrangianSolver` and `FPSLSolver` against exact solutions, on each way they take a step.

The HJB equation is ``-u_t + H(grad u, m) - V(t, x) - f(m) - tr(A Hess u) = S`` with ``u = (1 + T - t) v(x)`` chosen first
and ``S`` computed from it, so nothing compared was read from the library. Where the step takes no source, ``u = v`` and
``V`` is computed from it. All the terms are there at once, with lambda = 2 and a ``V`` and an ``m`` that move in time.

A step reproduces a linear ``v``: away from what the walls reach the error is round-off, on one coarse grid. With walls
and diffusion the error falls at first order. Diffusion alone and a shift along a periodic axis are exact on the grid.
"""

from __future__ import annotations

import warnings
from functools import partial
from itertools import product

import pytest

import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPSLSolver
from mfgarchon.alg.numerical.hjb_solvers import (
    HJBSemiLagrangianSolver,
    ImplicitDiffusion,
    NodeGradientFoot,
    SemiLagrangianStep,
)
from mfgarchon.core.hamiltonian import (
    BoundedControlCost,
    CongestionHamiltonian,
    ControlCostBase,
    HamiltonianBase,
    L1ControlCost,
    QuadraticControlCost,
    SeparableHamiltonian,
)
from mfgarchon.factory.scheme_factory import create_paired_solvers
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import (
    BCSegment,
    BCType,
    BoundaryConditions,
    dirichlet_bc,
    neumann_bc,
    no_flux_bc,
    robin_bc,
)
from mfgarchon.types import NumericalScheme
from mfgarchon.types.callable_protocols import CallableRefusedError
from mfgarchon.utils.adjoint_validation import DualityStatus, check_solver_duality

pytestmark = pytest.mark.filterwarnings("ignore")

HJB, FP = HJBSemiLagrangianSolver, FPSLSolver


def _diffused(scheme):
    return {"step": SemiLagrangianStep(diffusion=scheme)}


def _cut(**settings):
    return {"step": SemiLagrangianStep(foot=NodeGradientFoot(**settings))}


#: No step is cut; and the scheme that is not the default's.
WHOLE, CRANK_NICOLSON = _cut(cfl_target=None), _diffused("crank_nicolson")
LAM = 2.0
#: No axis starts at 0 or has length 1.
BOX = ((0.3, 1.4), (-0.2, 0.7), (0.5, 1.7))
START, LENGTH = [low for low, _ in BOX], [high - low for low, high in BOX]


#: The periodic axes of a grid; the others have walls.
WALLS, X, BOTH = (), (0,), (0, 1)


def _name(value):
    """A case's id."""
    if isinstance(value, type):
        return {HJB: "HJB", FP: "FP"}[value]
    for known, name in ((CRANK_NICOLSON, "Crank-Nicolson"), (OWN_FOOT, "own foot"), (OWN_SEARCH, "own search")):
        if value is known:
            return name
    if isinstance(value, dict):
        return " ".join(v if isinstance(v, str) else k for k, v in value.items()) or "default"
    if isinstance(value, np.ndarray):
        return "tensor"
    if isinstance(value, tuple):
        named = {WALLS: "walls", X: "periodic in x", BOTH: "periodic"}
        return named.get(value) or f"{'x'.join(map(str, value[0]))} nodes"
    return str(value)


def _axes(shape):
    return [np.linspace(*sides, n) for sides, n in zip(BOX, shape, strict=False)]


def _nodes(shape):
    return tuple(np.meshgrid(*_axes(shape), indexing="ij"))


def _grid(shape, periodic=()):
    """No flux on the walls of the axes that are not periodic."""
    d = len(shape)
    given = {"boundary_conditions": no_flux_bc(dimension=d)} if len(periodic) < d else {}
    given |= {"periodic_dims": periodic} if periodic else {}
    return TensorProductGrid(bounds=list(BOX[:d]), Nx_points=list(shape), **given)


class _Quartic(ControlCostBase):
    """``H = |p|^4 / 16``: smooth, and not homogeneous of degree 2."""

    def evaluate(self, p):
        return np.sum(p**2, axis=-1) ** 2 / 16

    def dp(self, p):
        return np.sum(p**2, axis=-1, keepdims=True) * p / 4

    def optimal_control(self, p):
        return -self.dp(p)

    def lagrangian(self, alpha):
        return 0.75 * (4 * np.sum(alpha**2, axis=-1) ** 2) ** (1 / 3)


class _Fare(L1ControlCost):
    """A cost with a kink that the caller wrote: the library knows no Lagrangian of it."""

    def evaluate(self, p):
        return super().evaluate(p)


#: On each component of the control; less than |p_i| / lambda of the linear solution.
BOUND = 0.2


def _quadratic(p, m):
    return np.sum(p**2, axis=0) / (2 * LAM)


def _bounded(p, m):
    """Each component of the control is bounded on its own."""
    size = np.abs(p)
    inside = size <= LAM * BOUND
    return np.sum(np.where(inside, size**2 / (2 * LAM), BOUND * size - LAM * BOUND**2 / 2), axis=0)


#: A Hamiltonian with ``V`` and ``f`` still to be given, and by hand what it makes of ``p``, whose axis 0 is the component.
CONTROLS = {
    "quadratic": (partial(SeparableHamiltonian, QuadraticControlCost(control_cost=LAM)), _quadratic),
    "quartic": (partial(SeparableHamiltonian, _Quartic()), lambda p, m: np.sum(p**2, axis=0) ** 2 / 16),
    "bounded": (partial(SeparableHamiltonian, BoundedControlCost(control_cost=LAM, max_control=BOUND)), _bounded),
    # Each component is 0 or at its bound 1.
    "L1": (
        partial(SeparableHamiltonian, L1ControlCost(control_cost=0.5)),
        lambda p, m: np.sum(np.maximum(np.abs(p) - 0.5, 0.0), axis=0),
    ),
    "a fare": (
        partial(SeparableHamiltonian, _Fare(control_cost=0.5)),
        lambda p, m: np.sum(np.maximum(np.abs(p) - 0.5, 0.0), axis=0),
    ),
    "congestion": (
        partial(CongestionHamiltonian, QuadraticControlCost(control_cost=LAM), lambda m: 1.0 + m),
        lambda p, m: _quadratic(p, m) / (1.0 + m),
    ),
}


#: Their H is not smooth, so the solver searches the control's box at each node.
KINKED = ("bounded", "L1", "a fare")


def _quartics_foot(at):
    """The control of ``|p|^4 / 16`` and its Lagrangian, by hand."""
    p = at.gradient()
    size = np.sum(p**2, axis=1)
    return -size[:, None] * p / 4, 3 / 16 * size**2


def _best_of_three(at):
    """The least value over the actions -1, 0 and 1 of each axis, at the cost 0.5 of the L1 control."""
    d = at.points.shape[1]
    actions = np.array(list(product((-1.0, 0.0, 1.0), repeat=d)))
    costs = 0.5 * np.abs(actions).sum(axis=1)
    values = [at.value(at.points + at.dt * a) + at.dt * c for a, c in zip(actions, costs, strict=True)]
    best = np.argmin(values, axis=0)
    return actions[best], costs[best]


#: A foot of a caller's own, by the gradient and by the value.
OWN_FOOT, OWN_SEARCH = ({"step": SemiLagrangianStep(foot=foot)} for foot in (_quartics_foot, _best_of_three))


def _turn(x):
    return 2 * np.pi * (x[0] - START[0]) / LENGTH[0]


def _density(t, x):
    return 1.0 + (0.5 + t) * np.sin(_turn(x))


def _wavy(t, x):
    return (1.0 + t) * np.cos(_turn(x))


def _solve(v, gradient, diffusion, *, control, final, shape, steps, volatility, periodic=(), **options):
    """The solution at t = 0 and the exact one, ``(1 + T - t) v``, or ``v`` on a path that takes no source."""
    make, h = CONTROLS[control]
    dt = final / steps
    sourced = options.get("diffusion_method", "adi") == "adi" and control not in KINKED

    def u(t, x):
        return (1 + final - t if sourced else 1.0) * v(x)

    def level(t):
        """The end, at or after t, of the step that t is in."""
        return dt * np.ceil(t / dt - 1e-6)

    def the_rest(t, x, m):
        """V + S, for a momentum read at t."""
        size = 1 + final - t if sourced else 1.0
        p = size * np.stack(gradient(x))
        return (v(x) if sourced else 0.0) + h(p, m) - m - size * diffusion(x)

    def source(t, x):
        # In a step and in its sub-steps V is read at the step's start and the density at its end.
        return the_rest(t, x, _density(level(t), x)) - _wavy(level(t) - dt, x)

    def potential(t, x):
        return _wavy(t, x) if sourced else the_rest(t + dt, x, _density(t + dt, x))

    problem = MFGProblem(
        model=Model(hamiltonian=make(potential=potential, coupling=lambda m: m), **volatility),
        domain=_grid(shape, periodic),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=final),
        Nt=steps,
    )
    x = _nodes(shape)
    density = np.stack([_density(k * dt, x) for k in range(steps + 1)])
    solver = HJBSemiLagrangianSolver(problem, **options)
    given = {"source_term": source} if sourced else {}
    solved = np.asarray(solver.solve_hjb_system(density, u(final, x), np.zeros_like(density), **given))
    return solved[0], u(0.0, x)


SLOPE = (1.0, -0.6)
STOCHASTIC, CANONICAL = {"diffusion_method": "stochastic"}, {"diffusion_method": "canonical_cs"}
CUBIC = {"interpolation_method": "cubic"}
#: The nodes per axis and the steps up to T = 0.2, and how the solver steps.
WHOLE_1D, CUT_1D, WHOLE_2D, CUT_2D = ((21,), 3), ((41,), 2), ((11, 11), 3), ((21, 21), 1)
LINEAR = [(WHOLE_1D, control, {}) for control in ("quadratic", "quartic", "congestion", "bounded", "L1")]
LINEAR += [(WHOLE_1D, "quartic", CUBIC), (WHOLE_1D, "quartic", STOCHASTIC), (WHOLE_1D, "quadratic", CANONICAL)]
LINEAR += [(CUT_1D, control, {}) for control in ("quartic", "congestion")]
LINEAR += [(CUT_1D, "quartic", CUBIC), (CUT_1D, "congestion", STOCHASTIC)]
LINEAR += [(WHOLE_2D, control, {}) for control in ("quartic", "congestion", "bounded", "L1")]
LINEAR += [(WHOLE_2D, "quartic", CUBIC), (WHOLE_2D, "congestion", STOCHASTIC), (WHOLE_2D, "quadratic", CANONICAL)]
LINEAR += [(CUT_2D, control, {}) for control in ("quartic", "congestion")]
LINEAR += [(grid, *own) for grid in (WHOLE_1D, WHOLE_2D) for own in (("quartic", OWN_FOOT), ("a fare", OWN_SEARCH))]
LINEAR += [(CUT_2D, "quartic", CUBIC), (CUT_2D, "quartic", STOCHASTIC)]


@pytest.mark.parametrize(("grid", "control", "options"), LINEAR, ids=_name)
def test_a_linear_solution_is_reproduced_away_from_the_walls(grid, control, options):
    shape, steps = grid
    d = len(shape)
    # Both ways, so that each wall is once the one that the feet do not leave.
    for slope in (SLOPE, [-c for c in SLOPE]):
        solved, exact = _solve(
            lambda x, slope=slope: sum(c * y for c, y in zip(slope, x, strict=False)),
            lambda x, slope=slope: [c + 0.0 * x[0] for c in slope[:d]],
            lambda x: 0.0,
            control=control,
            final=0.2,
            shape=shape,
            steps=steps,
            volatility={"volatility": 0.0},
            **options,
        )
        # The feet leave the wall that u decreases towards. At the other one they are inside.
        inside = tuple(
            slice(n // 2 - 1, None) if c > 0 else slice(0, n // 2 + 2) for c, n in zip(slope, shape, strict=False)
        )
        # In 2-D the cubic spline reads every node, those beside the walls too.
        np.testing.assert_allclose(
            solved[inside], exact[inside], rtol=0, atol=1e-3 if d == 2 and options is CUBIC else 1e-7
        )


#: ``sigma``: an isotropic one, and a constant tensor with a cross term.
ISOTROPIC, TENSOR = 0.3, np.array([[0.3, 0.1], [0.1, 0.25]])


def _wave(d, periodic, sigma):
    """``sum a_i s_i + c s_0 s_1``, ``s_i`` a sine of ``k_i x_i``: its value, its gradient and ``tr(A Hess)`` of it. Its
    normal derivative is 0 on the walls, and it has the period of a periodic axis."""
    a, c = (0.4, 0.25)[:d], 0.15 if d == 2 else 0.0
    k = [(2 if i in periodic else 1) * np.pi / LENGTH[i] for i in range(d)]
    b = [(1.6, 1.7)[i] if i in periodic else np.pi / 2 for i in range(d)]
    A = sigma @ sigma.T / 2 if np.ndim(sigma) else sigma**2 / 2 * np.eye(d)

    def s(i, x):
        return np.sin(k[i] * (x[i] - START[i]) + b[i]) if i < d else 0.0

    def ds(i, x):
        return k[i] * np.cos(k[i] * (x[i] - START[i]) + b[i])

    def v(x):
        return sum(a[i] * s(i, x) for i in range(d)) + c * s(0, x) * s(1, x)

    def gradient(x):
        return [ds(i, x) * (a[i] + c * s(1 - i, x)) for i in range(d)]

    def diffusion(x):
        along = sum(-A[i, i] * k[i] ** 2 * s(i, x) * (a[i] + c * s(1 - i, x)) for i in range(d))
        return along + (2 * A[0, 1] * c * ds(0, x) * ds(1, x) if d == 2 else 0.0)

    return v, gradient, diffusion


#: T, the coarse grid's nodes per axis and its steps; the fine one halves both. A step is taken whole or cut, or its
#: control is searched for at each node.
STEPS = {(1, "whole"): (0.5, (21,), 10), (1, "cut"): (1.0, (21,), 4), (1, "searched"): (0.5, (21,), 10)}
STEPS |= {
    (2, "whole"): (0.4, (9, 7), 4),
    (2, "cut"): (0.8, (9, 7), 1),
    (2, "searched"): (0.4, (9, 7), 2),
}
#: The dimension; the periodic axes; the step; sigma; the control; the solver's options.
FIRST_ORDER = [(1, axes, how, ISOTROPIC, "quadratic", {}) for axes in (WALLS, X) for how in ("whole", "cut")]
FIRST_ORDER += [(1, axes, "whole", ISOTROPIC, "quadratic", CUBIC) for axes in (WALLS, X)]
FIRST_ORDER += [(1, axes, how, ISOTROPIC, "quadratic", STOCHASTIC) for axes in (WALLS, X) for how in ("whole", "cut")]
FIRST_ORDER += [(2, axes, how, TENSOR, "quadratic", {}) for axes in (WALLS, X, BOTH) for how in ("whole", "cut")]
FIRST_ORDER += [(2, axes, how, ISOTROPIC, "quadratic", STOCHASTIC) for axes in (WALLS, X) for how in ("whole", "cut")]
FIRST_ORDER += [(2, X, "whole", ISOTROPIC, "quadratic", CUBIC)]
FIRST_ORDER += [(d, axes, "searched", ISOTROPIC, "quadratic", CANONICAL) for d in (1, 2) for axes in (WALLS, X)]
FIRST_ORDER += [(d, axes, "searched", ISOTROPIC, "bounded", {}) for d in (1, 2) for axes in (WALLS, X)]


@pytest.mark.parametrize(("d", "periodic", "how", "sigma", "control", "options"), FIRST_ORDER, ids=_name)
def test_the_error_falls_at_first_order(d, periodic, how, sigma, control, options):
    final, coarse, steps = STEPS[d, how]
    errors = []
    for k in (1, 2):
        solved, exact = _solve(
            *_wave(d, periodic, sigma),
            control=control,
            final=final,
            shape=[k * (n - 1) + 1 for n in coarse],
            steps=k * steps,
            periodic=periodic,
            volatility={"volatility": sigma} | ({"volatility_kind": "tensor"} if np.ndim(sigma) else {}),
            **options,
        )
        errors.append(np.abs(solved - exact).max() / np.ptp(exact))
        for axis in periodic:
            np.testing.assert_allclose(solved.take(0, axis), solved.take(-1, axis), rtol=0, atol=1e-6)
    # In 2-D the search for a bounded control stops above the least cost at some nodes (#2501).
    least = 0.4 if (d, control) == (2, "bounded") else 0.7
    assert np.log2(errors[0] / errors[1]) > least, errors


class _Drifting(HamiltonianBase):
    """``H = |p|^2 / 2 - b(t, x) m p_k - V(x)``: the control and a drift ``b m`` along the axis ``k``."""

    def __init__(self, k, b, V):
        super().__init__()
        self.k, self.b, self.V = k, b, V

    def __call__(self, t, x, p, m):
        return np.sum(p**2, axis=-1) / 2 - self.b(t, x) * m * p[..., self.k] - self.V(x)

    def dp(self, t, x, p, m):
        return p - np.multiply.outer(self.b(t, x) * m, np.eye(p.shape[-1])[self.k])


@pytest.mark.parametrize("low", [True, False], ids=["low wall", "high wall"])
@pytest.mark.parametrize("options", [{}, STOCHASTIC], ids=_name)
@pytest.mark.parametrize("driven_by", ["cost", "drift"])
@pytest.mark.parametrize("d", [1, 2])
def test_a_step_that_is_cut_holds_the_wall_that_the_state_is_driven_to(d, driven_by, options, low):
    """No noise, ``s`` the distance to a wall, and no cost is negative. With ``V = 5 s`` and ``u_T = 0`` standing still
    costs ``5 s T``. With ``V = 0``, ``u_T = 4 (1 - s + y)`` and a drift to the wall, 3 in the half beside it and none
    in the first step, the drift holds the state at the wall, where it pays ``u_T`` at most. The slope there points
    inwards."""
    final, drift = 0.5, driven_by == "drift"
    k, wall = (d - 1, 0) if low else (0, -1)  # the axis, each wall on another one
    shape = [21 if axis == k else 4 for axis in range(d)]

    def s(x):
        return x[k] if low else 1.0 - x[k]

    def push(t, x):
        return drift * (-3.0 if low else 3.0) * (s(x) < 0.5) * (t > 0.0)

    def cost(x):
        return (not drift) * 5.0 * s(x)

    def end(x):
        return drift * 4.0 * (1.0 - s(x) + sum(x) - x[k])

    problem = MFGProblem(
        model=Model(hamiltonian=_Drifting(k, push, cost), volatility=0.0),
        domain=TensorProductGrid(
            bounds=[(0.0, 1.0)] * d, Nx_points=list(shape), boundary_conditions=no_flux_bc(dimension=d)
        ),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=end, T=final),
        Nt=2,
    )
    still, x = np.zeros((3, *shape)), np.meshgrid(*[np.linspace(0.0, 1.0, n) for n in shape], indexing="ij")
    u = np.asarray(HJB(problem, **options).solve_hjb_system(1 + still, end(x), still))
    assert np.min(u) >= -1e-9
    above = (u - end(x)).take(wall, axis=1 + k) if drift else u - 5.0 * final
    assert np.max(above) <= 1e-9
    if d == 2:  # H and u_T are sums over the axes, and so is u
        assert np.max(np.ptp(u - u.take([wall], axis=1 + k), axis=2 - k)) <= 1e-9


TILT = (0.9, -0.6)


def _transported(d, periodic, sigma):
    """A value ``(1 + t) (L + w)``, linear plus waves, and a density ``(1 + t) exp(-(1 + t) L / (lambda D)) g``: against
    the walls ``L`` drives it, and its own gradient holds it there, so that no mass crosses them."""
    tilt = [0.0 if i in periodic or sigma == 0 else TILT[i] for i in range(d)]
    D = sigma**2 / 2
    w, dw, half_ddw = _wave(d, periodic, 1.0)
    g, dg, diffused = _wave(d, periodic, sigma)

    def value(t, x):
        return (1 + t) * (sum(c * y for c, y in zip(tilt, x, strict=True)) + w(x))

    def shares(t, x):
        rate = 1 / (LAM * D) if sigma else 0.0
        level = sum(c * y for c, y in zip(tilt, x, strict=True))
        return rate, level, (1 + t) * np.exp(-(1 + t) * rate * level)

    def density(t, x):
        return shares(t, x)[2] * (2 + g(x))

    def source(t, x):
        """m_t + div(m alpha) - D Lap m, with alpha = -(1 + t) (grad L + grad w) / lambda."""
        rate, level, size = shares(t, x)
        growth = 1 / (1 + t) - rate * level
        of_m = [size * (dgi - (1 + t) * rate * c * (2 + g(x))) for c, dgi in zip(tilt, dg(x), strict=True)]
        by_waves = (
            -(1 + t) / LAM * (sum(a * b for a, b in zip(of_m, dw(x), strict=True)) + density(t, x) * 2 * half_ddw(x))
        )
        held = size * (diffused(x) - D * (1 + t) * rate * sum(c * dgi for c, dgi in zip(tilt, dg(x), strict=True)))
        return density(t, x) * growth + by_waves - held

    return value, density, source


def _carry(value, density, source, *, final, shape, steps, periodic, sigma, **options):
    dt = final / steps
    problem = MFGProblem(
        model=Model(hamiltonian=CONTROLS["quadratic"][0](coupling=lambda m: m), volatility=sigma),
        domain=_grid(shape, periodic),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=final),
        Nt=steps,
    )
    x = _nodes(shape)
    potential = np.stack([value(k * dt, x) for k in range(steps + 1)])
    given = {} if source is None else {"source_term": source}
    carried = FPSLSolver(problem, **options).solve_fp_system(density(0.0, x), potential_field=potential, **given)
    return np.asarray(carried), x


#: T, the coarse grid's nodes per axis and its steps; the fine one halves both.
CARRIED = {(1, "whole"): (0.5, (41,), 20), (1, "cut"): (0.4, (41,), 4)}
CARRIED |= {(2, "whole"): (0.5, (21, 17), 10), (2, "cut"): (0.4, (21, 17), 4)}
SIGMA = 0.6
DENSITIES = [(d, axes, "whole", SIGMA, {}) for d in (1, 2) for axes in (WALLS, X)]
DENSITIES += [(d, axes, "cut", SIGMA, {}) for d in (1, 2) for axes in (WALLS, X)]
DENSITIES += [(1, axes, "whole", SIGMA, CUBIC) for axes in (WALLS, X)]
DENSITIES += [(1, axes, "whole", SIGMA, {"interpolation_method": "quintic"}) for axes in (WALLS, X)]
DENSITIES += [(2, BOTH, "whole", SIGMA, {})]
DENSITIES += [(1, WALLS, "whole", 0.0, {})]


def _mass(m):
    """By the trapezoid rule, for a box of volume 1: only ratios are read."""
    for n in m.shape:
        m = (m.sum(axis=0) - (m[0] + m[-1]) / 2) / (n - 1)
    return m


def _drawn(draws, shape, periodic, low, high):
    """Uniform draws at the nodes, the two ends of a periodic axis one node."""
    drawn = draws.uniform(low, high, shape)
    for i in periodic:
        drawn = _closed(drawn.take(range(shape[i] - 1), i), i)
    return drawn


def _closed(a, axis):
    return np.concatenate([a, a.take([0], axis)], axis=axis)


@pytest.mark.parametrize(("d", "periodic", "how", "sigma", "options"), DENSITIES, ids=_name)
def test_a_density_is_carried_at_first_order_and_its_mass_kept(d, periodic, how, sigma, options):
    final, coarse, steps = CARRIED[d, how]
    value, density, source = _transported(d, periodic, sigma)
    errors = []
    for k in (1, 2):
        setting = {"shape": [k * (n - 1) + 1 for n in coarse], "steps": k * steps, "periodic": periodic, "sigma": sigma}
        carried, x = _carry(value, density, source, final=final, **setting, **options)
        exact = density(final, x)
        errors.append(_mass(np.abs(carried[-1] - exact)) / _mass(exact))
    assert np.log2(errors[0] / errors[1]) > 0.6, errors
    alone, _ = _carry(value, density, None, final=final, **setting, **options)
    np.testing.assert_allclose([_mass(m) for m in alone], _mass(alone[0]), rtol=1e-11)


class _Transport(HamiltonianBase):
    """``H = -alpha(x) . p``, whose control is ``alpha`` whatever u is."""

    def __init__(self, alpha):
        super().__init__()
        self.alpha = alpha

    def __call__(self, t, x, p, m):
        return np.sum(self.dp(t, x, p, m) * p, axis=-1)

    def dp(self, t, x, p, m):
        return -np.stack(np.broadcast_arrays(*self.alpha(x)), axis=-1)


#: The dimension, the periodic axes, the step and the interpolation. A step of 0.02 is whole, one of 0.1 is cut, and
#: one of 20 goes past the upper walls by more than ten times the box.
FEET = [(d, axes, 0.02, "linear") for d in (1, 2) for axes in (WALLS, X)] + [(1, X, 0.1, "linear")]
FEET += [(d, WALLS, 20.0, "linear") for d in (1, 2)]
FEET += [(1, WALLS, 0.02, "cubic"), (2, WALLS, 0.02, "cubic"), (1, WALLS, 0.1, "cubic")]


@pytest.mark.parametrize(("d", "periodic", "dt", "method"), FEET, ids=_name)
def test_the_two_halves_step_along_the_same_feet(d, periodic, dt, method):
    """The HJB half reads u at ``x + dt alpha``, folded into the box, by the interpolation asked for. The FP half's linear
    step is the adjoint in the grid's measure, ``<m^1, phi> = <m^0, phi at the feet> + dt <S, phi>``, for any ``m^0`` and
    ``phi``. Its drift is a control, which rests at a wall that it points out of; the HJB half's here is H's own."""
    shape = (41, 31)[:d]
    axes = [axis - start for axis, start in zip(_axes(shape), START, strict=False)]
    h = [axis[1] for axis in axes]

    def part(i, x):
        y = (x - START[i]) / LENGTH[i]
        return 0.2 * np.sin(2 * np.pi * y + 0.7) if i in periodic else 0.8 * y - 1.25 * y**2

    def alpha(x):
        """``-(d part / dx) / lambda`` by the central difference, which is the FP half's."""
        return [-(part(i, y + h[i]) - part(i, y - h[i])) / (2 * h[i]) / LAM for i, y in enumerate(x)]

    draws, x = np.random.default_rng(5), _nodes(shape)
    m, phi = _drawn(draws, shape, periodic, 0.5, 1.5), _drawn(draws, shape, periodic, -1.0, 1.0)
    speed = alpha(x)
    cells = dt * np.sqrt(sum(a**2 for a in speed)).max() / min(h)
    whole = WHOLE if dt > 1 else {}
    cuts = 1 if cells <= 1 or whole else int(np.ceil(cells / 0.9))
    assert (cuts > 1) == (dt == 0.1), cells
    for i, (y, a) in enumerate(zip(x, speed, strict=True)):
        foot = y - START[i] + dt / cuts * a
        assert np.any((foot < 0) | (foot > LENGTH[i])), "no foot leaves the box"

    def at_the_feet(speed):
        feet = []
        for i, (y, a) in enumerate(zip(x, speed, strict=True)):
            foot = y - START[i] + dt / cuts * a
            feet.append(foot % LENGTH[i] if i in periodic else LENGTH[i] - np.abs(foot % (2 * LENGTH[i]) - LENGTH[i]))
        read = phi
        for _ in range(cuts):
            if (d, method) == (1, "cubic"):
                read = PchipInterpolator(axes[0], read)(feet[0])
            else:
                read = RegularGridInterpolator(axes, read, method=method)(np.stack(feet, axis=-1))
        return read

    problem = MFGProblem(
        model=Model(hamiltonian=_Transport(alpha), volatility=0.0),
        domain=_grid(shape, periodic),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=dt),
        Nt=1,
    )
    still = np.ones((2, *shape))
    paths = ({}, STOCHASTIC) if d == 1 and cuts == 1 else ({},)
    stepped = [
        HJBSemiLagrangianSolver(problem, interpolation_method=method, **path, **whole).solve_hjb_system(
            still, phi, still
        )[0]
        for path in paths
    ]
    for u in stepped:
        np.testing.assert_allclose(u, at_the_feet(speed), rtol=0, atol=1e-12)
    if method == "linear":
        # The step reads U at its start and S at its end.
        def value(t, x):
            return (1 + t / dt) * sum(part(i, y) for i, y in enumerate(x))

        setting = {"final": dt, "shape": shape, "steps": 1, "periodic": periodic, "sigma": 0.0}
        carried, _ = _carry(value, lambda t, x: m, lambda t, x: t / dt * (1 + np.cos(_turn(x))), **setting, **whole)
        speed = [a.copy() for a in speed]
        for i, a in enumerate(speed):
            if i not in periodic:
                ends = np.moveaxis(a, i, 0)
                ends[0], ends[-1] = np.maximum(ends[0], 0.0), np.minimum(ends[-1], 0.0)
        # Given the drift itself it moves the density with it, at a wall too
        given = np.stack([np.stack(alpha(x), axis=-1)] * 2)
        moved = np.asarray(FPSLSolver(problem, **whole).solve_fp_system(m, drift_field=given))[1]
        np.testing.assert_allclose(_mass(moved * phi), _mass(m * at_the_feet(alpha(x))), rtol=0, atol=1e-12)
        expected = _mass(m * at_the_feet(speed)) + dt * _mass((1 + np.cos(_turn(x))) * phi)
        np.testing.assert_allclose(_mass(carried[1] * phi), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(("method", "degree"), [("linear", 1), ("cubic", 2), ("quintic", 5)])
def test_a_moved_density_keeps_the_moments_that_its_splat_reproduces(method, degree):
    """``sum m^1 x^k = sum m^0 (x + dt alpha)^k`` up to the degree of the polynomials that the interpolation reproduces.
    The density moved is the difference of two, since on its own it is negative beside its support."""
    dt, alpha = 0.02, 0.4 * LENGTH[0] / 40 / 0.02
    middle = np.zeros(41)
    middle[12:29] = np.random.default_rng(5).uniform(0.0, 1.0, 17)

    def moved(density):
        setting = {"final": dt, "shape": (41,), "steps": 1, "periodic": WALLS, "sigma": 0.0}
        carried, (x,) = _carry(
            lambda t, x: -LAM * alpha * x[0], lambda t, x: density, None, interpolation_method=method, **setting
        )
        return carried[1], x

    one, (both, x) = moved(np.ones(41))[0], moved(1.0 + middle)
    for k in range(degree + 1):
        np.testing.assert_allclose(np.sum((both - one) * x**k), np.sum(middle * (x + dt * alpha) ** k), rtol=1e-12)


_G = 1 - 1 / np.sqrt(2)
#: A scheme, the factor R(z) of a wave by hand, and the largest D dt / h^2 at which no wave grows. Here it is 0.66 on
#: axis 0, and for the density 0.76 on axis 1.
SCHEMES = {
    "backward_euler": ("backward_euler", lambda z: 1 / (1 - z), np.inf),
    "crank_nicolson": ("crank_nicolson", lambda z: (1 + z / 2) / (1 - z / 2), np.inf),
    "sdirk2": ("sdirk2", lambda z: (1 + (1 - 2 * _G) * z) / (1 - _G * z) ** 2, np.inf),
    "two solves": (
        ImplicitDiffusion(solves=(1, 0.5), weights=(0.25, 0.25, 0.5)),
        lambda z: 0.25 + 0.25 / (1 - z) + 0.5 / ((1 - z) * (1 - z / 2)),
        np.inf,
    ),
    "theta 1/7": (ImplicitDiffusion.theta(1 / 7), lambda z: (1 + 6 * z / 7) / (1 - z / 7), 0.7),
    "theta 0.1": (ImplicitDiffusion.theta(0.1), lambda z: (1 + 0.9 * z) / (1 - 0.1 * z), 0.625),
}


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("periodic", [WALLS, X, BOTH], ids=_name)
@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("half", [HJB, FP], ids=_name)
def test_diffusion_alone_multiplies_a_mode_by_its_factor(half, d, periodic, scheme):
    """A cosine between walls, and a sine of the period, are eigenvectors of the three-point Laplacian on the grid, and so is
    the sign that changes from node to node along an axis. In 3-D the last axis is two walls and no node between them. Where
    a wave grows the step is the scheme's too, and said once."""
    (scheme, R, largest), numbers = SCHEMES[scheme], []
    periodic, shape, steps, dt = periodic[:d], (9, 8, 2)[:d], 3, 0.1
    sigma = np.diag([0.5, 0.3, 0.4][:d]) if half is HJB and d > 1 else 0.5
    problem = MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1e12)),
            volatility=sigma,
            **({"volatility_kind": "tensor"} if np.ndim(sigma) else {}),
        ),
        domain=_grid(shape, periodic),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=steps * dt),
        Nt=steps,
    )
    mode, factor = 1.0, 1.0
    for i, x in enumerate(_nodes(shape)):
        angle = (4 if i in periodic else 1) * np.pi / LENGTH[i]
        mode = mode * np.sin(angle * (x - START[i]) + (0.4 if i in periodic else np.pi / 2))
        h = LENGTH[i] / (shape[i] - 1)
        numbers.append((sigma[i, i] if np.ndim(sigma) else sigma) ** 2 / 2 * dt / h**2)
        factor *= R(-numbers[i] * (2 - 2 * np.cos(angle * h)))
    shortest = (-1.0) ** np.indices(shape)[0]
    solver, still = half(problem, **_diffused(scheme)), np.zeros((steps + 1, *shape))
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        if half is HJB:
            solved = np.asarray(solver.solve_hjb_system(np.ones_like(still), 3 + mode + shortest, still))[0]
        else:
            solved = np.asarray(solver.solve_fp_system(3 + mode + shortest, potential_field=still))[-1]
    expected = 3 + factor**steps * mode + R(-4 * numbers[0]) ** steps * shortest
    np.testing.assert_allclose(solved, expected, rtol=0, atol=1e-10)
    assert [(w.category, w.filename) for w in said] == [(RuntimeWarning, __file__)] * int(max(numbers) > largest)


@pytest.mark.parametrize("scheme", ["backward_euler", "crank_nicolson"])
def test_a_wave_that_grows_beside_the_explicit_cross_terms_is_said(scheme):
    """Implicit along the axes alone is stable beside them for the one scheme and not for the other (#3276)."""
    strong = {"volatility": np.array([[0.6, 0.55], [0.55, 0.6]]), "kind": "tensor"}
    solver = _solver(HJB, shape=(17, 17), cost=QuadraticControlCost(control_cost=1e12), **strong, **_diffused(scheme))
    still, rough = np.zeros((3, 17, 17)), np.random.default_rng(3).uniform(-1.0, 1.0, (17, 17))
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        for _ in range(20):
            rough = np.asarray(solver.solve_hjb_system(still + 1, rough, still))[0]
    grows = np.abs(rough).max() > 1
    assert grows == (scheme == "crank_nicolson")
    assert [w.category for w in said] == [RuntimeWarning] * int(grows)


RISES = [(d, *row) for d in (1, 2, 3) for row in (("stochastic", "cubic", 1), ("none", "linear", 0))]
RISES += [(2, "canonical_cs", "quintic", 0.5)]


@pytest.mark.parametrize(("d", "method", "read", "cells"), RISES)
def test_a_parabola_rises_by_the_diffusion_away_from_the_walls(d, method, read, cells):
    """In a step ``|x|^2`` rises by ``d sigma^2 dt``: here a cell squared, so the feet that carry it land on the nodes and
    on the walls, past which the cubic interpolant in 1-D has no value. The length of this box rounds up. Half a cell from a
    node a spline has the parabola, and linear interpolation does not."""
    shape, dt, low, high = (9,) * d, 0.05, -0.3, 0.1
    h = (high - low) / 8
    grid = TensorProductGrid(
        bounds=[(low, high)] * d, Nx_points=list(shape), boundary_conditions=no_flux_bc(dimension=d)
    )
    given = {
        "cost": QuadraticControlCost(control_cost=1e12),
        "volatility": (cells or 1) * h / np.sqrt(d * dt),
        "grid": grid,
    }
    solver = _solver(HJB, shape=shape, diffusion_method=method, interpolation_method=read, **given)
    parabola = sum(x**2 for x in np.meshgrid(*[np.linspace(low, high, 9)] * d, indexing="ij"))
    stepped = np.asarray(solver.solve_hjb_system(np.ones((3, *shape)), parabola, np.zeros((3, *shape))))[-2]
    middle = (slice(2, -2),) * d
    np.testing.assert_allclose(stepped[middle], parabola[middle] + (cells * h) ** 2, rtol=0, atol=1e-10)


PLANE = {"volatility": TENSOR, "kind": "tensor"}
#: The half, the dimension, the periodic axes, the size of the value and the options. The step is whole at 0.02, cut at 0.5.
SHIFTED = [
    (half, d, axes, size, {}) for half in (HJB, FP) for d, axes in ((1, X), (2, X), (2, BOTH)) for size in (0.02, 0.5)
]
SHIFTED += [(HJB, d, X, size, STOCHASTIC) for d in (1, 2) for size in (0.02, 0.5)]
SEARCHED = {"cost": BoundedControlCost(control_cost=LAM, max_control=BOUND)}
SHIFTED += [(HJB, d, X, 0.5, SEARCHED) for d in (1, 2)]
READ_AS_WALLS = [(HJB, 1, X, 0.02, CUBIC), (HJB, 2, BOTH, 0.02, PLANE), (FP, 1, X, 0.02, CUBIC)]
KNOWN = pytest.mark.xfail(strict=True, raises=AssertionError, reason="#2504: a step that reads the seam as two walls")
SHIFTED += [pytest.param(*row, marks=KNOWN) for row in READ_AS_WALLS]


def _solved(solver, size, levels):
    """The end of a solve of two steps on three levels of the value and three of the density."""
    values, densities = size * np.stack(levels[:3]), 1 + np.stack(levels[3:])
    if isinstance(solver, HJB):
        return np.asarray(solver.solve_hjb_system(densities, values[-1], values))[0]
    return np.asarray(solver.solve_fp_system(densities[0], potential_field=values))[-1]


@pytest.mark.parametrize(("half", "d", "periodic", "size", "options"), SHIFTED, ids=_name)
def test_a_periodic_axis_has_no_first_node(half, d, periodic, size, options):
    """Any data moved by a few nodes along the axis move the solution by as many."""
    shape, draws = (13, 11)[:d], np.random.default_rng(7)
    levels = [_drawn(draws, shape, periodic, 0.0, 1.0) for _ in range(6)]
    solver = _solver(half, grid=_grid(shape, periodic), **options)

    def solved(move):
        moved = []
        for level in levels:
            for i in periodic:
                level = _closed(np.roll(level.take(range(shape[i] - 1), i), move * (i + 2), i), i)
            moved.append(level)
        return _solved(solver, size, moved)

    back = solved(1)
    for i in periodic:
        back = _closed(np.roll(back.take(range(shape[i] - 1), i), -(i + 2), i), i)
    # The search in 2-D ends beside the least cost, and where it ends depends on rounding (#2501).
    atol = {1: 1e-8, 2: 1e-5}[d] if options is SEARCHED else 1e-11
    np.testing.assert_allclose(back, solved(0), rtol=0, atol=atol)


#: The step is cut at the size 3 of the value, and whole at 0.02.
FLAT = [(HJB, 1, 3.0), (HJB, 1, 0.02), (HJB, 2, 3.0), (HJB, 2, 0.02), (FP, 1, 3.0), (FP, 2, 3.0)]


@pytest.mark.parametrize(("half", "d", "size"), FLAT, ids=_name)
def test_a_wall_of_slope_zero_is_the_no_flux_wall(half, d, size):
    """In 2-D also where only the faces of y are given a slope."""
    shape, draws = (13, 11)[:d], np.random.default_rng(7)
    levels = [draws.uniform(0.0, 1.0, shape) for _ in range(6)]
    flat = [neumann_bc(dimension=d, value=0.0)]
    if d == 2:
        kinds = {"x_min": BCType.NO_FLUX, "x_max": BCType.NO_FLUX, "y_min": BCType.NEUMANN, "y_max": BCType.NEUMANN}
        faces = [BCSegment(name=face, bc_type=kind, value=0.0, boundary=face) for face, kind in kinds.items()]
        flat.append(BoundaryConditions(dimension=2, segments=faces))
    closed = _solved(_solver(half, shape=shape, walls=no_flux_bc(dimension=d)), size, levels)
    for walls in flat:
        solved = _solved(_solver(half, shape=shape, walls=walls), size, levels)
        np.testing.assert_allclose(solved, closed, rtol=0, atol=1e-13)


def _pair(problem, **hjb_config):
    return create_paired_solvers(problem, NumericalScheme.SL_LINEAR, hjb_config=hjb_config)


@pytest.mark.parametrize(("d", "periodic"), [(1, WALLS), (1, X), (2, WALLS), (2, X)], ids=_name)
def test_the_default_step_keeps_the_sign_on_both_halves(d, periodic):
    """The costs are not negative, so neither is u, nor a density; Crank-Nicolson makes a spike negative in a long step."""
    shape = (9, 9)[:d]
    hjb, fp = _pair(_solver(HJB, grid=_grid(shape, periodic), volatility=3.0).problem)
    spike, still = np.zeros(shape), np.zeros((3, *shape))
    spike[(4,) * d] = 1.0
    assert np.min(hjb.solve_hjb_system(np.ones_like(still), 1e-3 * spike, still)) >= 0
    assert np.min(fp.solve_fp_system(spike, potential_field=still)) >= 0


def test_a_seeded_asymmetry_decays_over_the_iterations_of_a_pair():
    """The problem is symmetric about the middle, and the feet cross many cells in a step. Where one half alone cuts
    the step, each iteration makes the asymmetry several times larger (#1880)."""

    def asymmetry(iterations):
        grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1))
        attraction = SeparableHamiltonian(
            QuadraticControlCost(control_cost=1.0), coupling=lambda m: -m, coupling_dm=lambda m: -1.0
        )
        problem = MFGProblem(
            model=Model(hamiltonian=attraction, volatility=0.0),
            domain=grid,
            conditions=Conditions(
                m_initial=lambda x: 1.8 * np.exp(-10 * (x[0] - 0.5) ** 2) * (1 + 1e-6 * (x[0] - 0.5)),
                u_terminal=lambda x: 0.0,
                T=1.0,
            ),
            Nt=10,
        )
        m = problem.solve(scheme=NumericalScheme.SL_LINEAR, max_iterations=iterations, tolerance=1e-30, verbose=False).M
        return np.linalg.norm(m - m[:, ::-1]) / np.linalg.norm(m)

    assert 0 < asymmetry(8) < asymmetry(4)


def test_a_pair_whose_halves_take_different_steps_is_not_dual():
    problem = _solver(HJB).problem
    for one, other in (({}, WHOLE), ({}, CRANK_NICOLSON), (WHOLE, OWN_FOOT)):
        assert check_solver_duality(HJB(problem, **other), FP(problem, **one)).status == DualityStatus.NOT_DUAL
        assert check_solver_duality(HJB(problem, **one), FP(problem, **other)).status == DualityStatus.NOT_DUAL
        assert check_solver_duality(*_pair(problem, **other)).status == DualityStatus.DISCRETE_DUAL


def test_both_halves_of_a_pair_take_the_steps_that_the_pair_was_asked_to_take():
    """The speed grows along the foot, so that the foot of a whole step is not that of a step cut in parts."""
    problem, asked = _solver(HJB).problem, _cut(cfl_target=0.25)
    spike, value, one = np.eye(9)[2], np.tile(-5.0 * np.linspace(0.0, 1.0, 9) ** 2, (3, 1)), np.ones((3, 9))
    hjb, fp = _pair(problem, **asked)

    def solved(solver):
        if isinstance(solver, HJB):
            return solver.solve_hjb_system(one, value[0], value)
        return solver.solve_fp_system(spike, potential_field=value)

    for of_the_pair, alone, by_default in (
        (hjb, HJB(problem, **asked), HJB(problem)),
        (fp, FP(problem, **asked), FP(problem)),
    ):
        np.testing.assert_array_equal(solved(of_the_pair), solved(alone))
        assert np.abs(solved(alone) - solved(by_default)).max() > 0.01


def test_a_coupled_solve_moves_both_halves_with_the_foot_it_was_given():
    """Where a foot moves by whole cells both fields shift by them, and the value grows by the foot's cost. This one moves by
    one cell, by one more past t = 0, and by one more where the value that it reads is the terminal one. In the last sweep
    the density half asks it for what the value half did."""
    final, shape, steps, cells = 0.1, (9, 7), 2, (1, 3)

    def profile(x):
        return 1 + 0.5 * np.sin(_turn(x)) * np.cos(np.pi * (x[1] - START[1]) / LENGTH[1])

    problem = MFGProblem(
        model=Model(hamiltonian=CONTROLS["L1"][0](), volatility=0.0),
        domain=_grid(shape, X),
        conditions=Conditions(m_initial=profile, u_terminal=profile, T=final),
        Nt=steps,
    )

    asked = []

    def foot(at):
        asked.append(np.column_stack([at.value(at.points), at.density, at.gradient()]))
        moves = 1 + (at.time > 0) + np.isclose(asked[-1][:, 0].max(), 1.5)
        velocity = np.array([moves * LENGTH[0] / 8 / at.dt, 0.0])
        return np.tile(velocity, (len(at.points), 1)), np.full(len(at.points), 0.7)

    hjb, fp = _pair(problem, step=SemiLagrangianStep(foot=foot))
    solved, start = problem.solve(hjb_solver=hjb, fp_solver=fp, verbose=False), profile(_nodes(shape))[:-1]
    assert solved.converged
    for n in range(steps + 1):
        np.testing.assert_allclose(solved.M[n], _closed(np.roll(start, sum(cells[:n]), 0), 0), rtol=0, atol=1e-10)
        later = _closed(np.roll(start, -sum(cells[n:]), 0), 0) + 0.7 * (steps - n) * final / steps
        np.testing.assert_allclose(solved.U[n], later, rtol=0, atol=1e-10)
    np.testing.assert_allclose(asked[-2:], asked[-3:-5:-1], rtol=0, atol=1e-10)


def _solver(half, *, shape=(9,), walls=None, cost=None, volatility=0.3, kind=None, rate=0.0, grid=None, **options):
    d = len(shape)
    given = {"volatility": volatility, "discount_rate": rate} | ({"volatility_kind": kind} if kind else {})
    if grid is None:
        walls = walls or no_flux_bc(dimension=d)
        grid = TensorProductGrid(bounds=[(0.0, 1.0)] * d, Nx_points=list(shape), boundary_conditions=walls)
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(cost or QuadraticControlCost(control_cost=LAM)), **given),
        domain=grid,
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.1),
        Nt=2,
    )
    return half(problem, **options)


GRADED = TensorProductGrid(
    bounds=[(0.0, 1.0)],
    Nx_points=[9],
    spacing_type="custom",
    custom_coordinates=[np.linspace(0.0, 1.0, 9) ** 2],
    boundary_conditions=no_flux_bc(dimension=1),
)
REFUSED = {
    "HJB, Dirichlet": (HJB, {"walls": dirichlet_bc(dimension=1, value=0.0)}, "DIRICHLET"),
    "HJB, Robin": (HJB, {"walls": robin_bc(0.0, alpha=1.0, beta=1.0, dimension=1)}, "ROBIN"),
    "HJB, a slope": (HJB, {"walls": neumann_bc(dimension=1, value=0.5)}, "NEUMANN"),
    "HJB, a slope in 2-D": (HJB, {"walls": neumann_bc(dimension=2, value=0.5), "shape": (9, 7)}, "NEUMANN"),
    "HJB, a graded grid": (HJB, {"grid": GRADED}, "uniform"),
    "HJB, sigma a field": (HJB, {"volatility": np.full(9, 0.3), "kind": "field"}, "volatility"),
    "HJB, sigma a function": (HJB, {"volatility": lambda x: 0.3 + 0.0 * x[0]}, "volatility"),
    "HJB, a discount": (HJB, {"rate": 0.5}, "discount_rate"),
    "HJB, a method of 2-D in 1-D": (HJB, {"interpolation_method": "quintic"}, "quintic"),
    "HJB, too few nodes for the method": (HJB, {"shape": (9, 3), "interpolation_method": "cubic"}, "cubic"),
    "HJB, an unknown diffusion": (HJB, {"diffusion_method": "ADI"}, "diffusion_method"),
    "HJB, a scheme beside feet that carry the diffusion": (HJB, STOCHASTIC | CRANK_NICOLSON, "diffusion"),
    "HJB, a foot beside a search": (HJB, CANONICAL | OWN_FOOT, "foot"),
    "HJB, a search with a bounded cost": (HJB, CANONICAL | {"cost": BoundedControlCost()}, "canonical_cs"),
    "a step of no name": (HJB, {"step": "strang"}, "step"),
    "a diffusion of no name": (HJB, lambda: _diffused("implicit"), "diffusion"),
    "a CFL target below 0": (HJB, lambda: _cut(cfl_target=-1.0), "cfl_target"),
    "no sub-step": (HJB, lambda: _cut(max_substeps=0), "max_substeps"),
    "weights that move a constant": (HJB, lambda: _diffused(ImplicitDiffusion((1.0,), (0.0, 0.9))), "0.9"),
    "numbers of another diffusion": (HJB, lambda: _diffused(ImplicitDiffusion((0.8,), (0.0, 1.0))), "0.8"),
    "a weight too few": (HJB, lambda: _diffused(ImplicitDiffusion((0.5, 0.5), (0.0, 1.0))), "weight"),
    "FP, Dirichlet": (FP, {"walls": dirichlet_bc(dimension=1, value=0.0)}, "DIRICHLET"),
    "FP, Robin": (FP, {"walls": robin_bc(0.0, alpha=1.0, beta=1.0, dimension=1)}, "ROBIN"),
    "FP, a slope in 2-D": (FP, {"walls": neumann_bc(dimension=2, value=0.5), "shape": (9, 7)}, "NEUMANN"),
    "FP, a slope of its own in 2-D": (FP, {"boundary_conditions": neumann_bc(dimension=2), "shape": (9, 7)}, "NEUMANN"),
    "FP, a graded grid": (FP, {"grid": GRADED}, "uniform"),
    "FP, a cubic method in 2-D": (FP, {"shape": (9, 7), "interpolation_method": "cubic"}, "cubic"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_solver_that_would_solve_another_problem_is_refused(case):
    half, options, named = REFUSED[case]
    with pytest.raises((NotImplementedError, ValueError, TypeError), match=named):
        _solver(half, **(options() if callable(options) else options))


def _solve_hjb(solver, slope=0.0, shape=None, **given):
    shape = (3, *(shape or solver.problem.geometry.get_grid_shape()))
    return solver.solve_hjb_system(np.ones(shape), slope * np.indices(shape[1:])[0] / 8, np.zeros(shape), **given)


def _solve_fp(solver, slope=0.0, m=None, **given):
    shape = (3, *solver.problem.geometry.get_grid_shape())
    u = np.broadcast_to(slope * np.linspace(0.0, 1.0, shape[1]).reshape(-1, *(1,) * (len(shape) - 2)), shape)
    value = {} if "drift_field" in given else {"potential_field": u}
    return solver.solve_fp_system(np.ones(shape[1:]) if m is None else m, **value, **given)


def _writes_into(read, at):
    there = read(at)
    there *= 2
    return at.points, at.density


#: The first one's velocity is a row short of an axis.
FLAT_FOOT, FLAT_READ, *WRITERS = (
    {"step": SemiLagrangianStep(foot=foot)}
    for foot in (
        lambda at: (at.points[:, 0], at.density),
        lambda at: (at.points, at.value(at.points[:, 0]) + at.density),
        *(
            partial(_writes_into, read)
            for read in (lambda at: at.points, lambda at: at.density, lambda at: at.gradient())
        ),
    )
)
SOURCE = {"source_term": lambda t, x: 0.0 * x[0]}
SKEWED = {"shape": (9, 7), "volatility": np.array([[0.3, 0.1], [0.0, 0.25]]), "kind": "tensor"}
REFUSED_BY_THE_SOLVE = {
    "HJB, sigma not symmetric": (HJB, SKEWED, {}, "symmetric"),
    "HJB, another sigma": (HJB, {}, {"volatility": 0.2}, "volatility"),
    "HJB, feet that carry a sigma with a cross term": (
        HJB,
        STOCHASTIC | {"shape": (9, 7), "volatility": TENSOR, "kind": "tensor"},
        {},
        "sigma",
    ),
    "HJB, a source with feet that carry the diffusion": (HJB, STOCHASTIC, SOURCE, "source_term"),
    "HJB, a source with a search": (HJB, CANONICAL, SOURCE, "source_term"),
    "HJB, feet that carry the diffusion with a bounded control": (
        HJB,
        STOCHASTIC | {"cost": BoundedControlCost()},
        {},
        "stochastic",
    ),
    "HJB, a source with a bounded control": (HJB, {"cost": BoundedControlCost()}, SOURCE, "source_term"),
    "FP, sigma a field": (FP, {}, {"volatility": np.full(9, 0.3), "volatility_kind": "field"}, "volatility"),
    "FP, sigma a function": (FP, {}, {"volatility": lambda x: 0.3 + 0.0 * x[0]}, "volatility"),
    "HJB, fields that are transposed": (HJB, {"shape": (9, 7)}, {"shape": (7, 9)}, "9 points"),
    "FP, a density that is transposed": (FP, {"shape": (9, 7)}, {"m": np.ones((7, 9))}, "M_initial"),
    "FP, a density that is negative at a node": (FP, {}, {"m": 1 - 1.1 * np.eye(9)[4]}, "M_initial"),
    "HJB, more cuts than allowed": (HJB, _cut(max_substeps=3), {"slope": 40.0}, "max_substeps"),
    "FP, more cuts than allowed": (FP, _cut(max_substeps=3), {"slope": 40.0}, "max_substeps"),
    "FP, a density that a long step turns negative": (
        FP,
        {"volatility": 3.0} | CRANK_NICOLSON,
        {"m": np.eye(9)[4]},
        "backward_euler",
    ),
    "FP, the same on a periodic axis": (
        FP,
        {"grid": _grid((9,), X), "volatility": 3.0} | CRANK_NICOLSON,
        {"m": np.eye(9)[4]},
        "backward_euler",
    ),
    "HJB, a foot of another shape": (HJB, FLAT_FOOT, {}, "shape"),
    "HJB, a foot that reads u at points of another shape": (HJB, FLAT_READ, {}, "shape"),
    **{
        f"HJB, a foot that writes into its {what}": (HJB, foot, {}, "read-only")
        for what, foot in zip(("points", "density", "gradient"), WRITERS, strict=True)
    },
    "FP, a value function for a foot of one's own": (FP, OWN_FOOT, {}, "drift_field"),
    "FP, a value function as a drift": (FP, {}, {"drift_field": np.zeros((3, 9))}, "potential_field"),
}


@pytest.mark.parametrize("case", REFUSED_BY_THE_SOLVE)
def test_a_solve_of_another_problem_is_refused(case):
    half, options, given, named = REFUSED_BY_THE_SOLVE[case]
    solver = _solver(half, **options)
    with pytest.raises((NotImplementedError, ValueError, CallableRefusedError), match=named):
        (_solve_hjb if half is HJB else _solve_fp)(solver, **given)
