"""`HJBFDMSolver` against exact solutions, what it reads from its inputs, and the inputs it refuses.

The equation is ``-u_t + rho(t, x) u + H(grad u, m) - V(t, x) - f(m) - sum_i sigma_i^2 / 2 u_ii = S``, with a discount
rho where a case says so. ``u = (1 + T - t) v(x)`` is chosen first and ``S`` computed from it. Implicit Euler reproduces
a ``u`` that is affine in time. In space ``S`` is computed with the one-sided differences
``a_i = (v(x) - v(x - h_i)) / h_i`` and ``b_i = (v(x + h_i) - v(x)) / h_i`` of the function ``v``, which goes on
beyond the walls as their conditions say. So the solution is ``u`` to round-off, on one coarse grid, for the scheme with
these differences and for no other, and nothing compared was read from the library.

All the terms are there at once, with a ``V``, an ``m``, a ``sigma`` and wall data that move in time.
"""

from __future__ import annotations

import pytest
from test_sl_exact_solutions import BOX, LENGTH, START, _density, _nodes, _turn, _wavy

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve_triangular

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import (
    ConvergenceError,
    HJBFDMSolver,
    InnerFixedPoint,
    InnerNewton,
    InnerPolicyIteration,
)
from mfgarchon.core.hamiltonian import (
    CongestionHamiltonian,
    ControlCostBase,
    HamiltonianBase,
    QuadraticControlCost,
    SeparableHamiltonian,
)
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
from mfgarchon.geometry.boundary.constraints import BilateralConstraint, ObstacleConstraint
from mfgarchon.types.callable_protocols import CallableRefusedError
from mfgarchon.utils.non_finite_read import NonFiniteReadError

pytestmark = pytest.mark.filterwarnings("ignore")

VALUE, SLOPE, FLAT, PERIODIC = BCType.DIRICHLET, BCType.NEUMANN, BCType.NO_FLUX, "periodic"
ROBIN = BCType.ROBIN
#: Per axis, the condition of its lower and of its upper face.
WALLS = {
    "Dirichlet": [(VALUE, VALUE)] * 3,
    "Neumann": [(SLOPE, SLOPE)] * 3,
    "no flux": [(FLAT, FLAT)] * 3,
    "periodic": [(PERIODIC, PERIODIC)] * 3,
    "two values": [(VALUE, VALUE), (FLAT, FLAT), (FLAT, FLAT)],
    "a value, a slope": [(VALUE, SLOPE), (FLAT, FLAT), (FLAT, FLAT)],
    "a slope, a value": [(SLOPE, VALUE), (FLAT, FLAT), (PERIODIC, PERIODIC)],
    "slopes that differ": [(SLOPE, FLAT), (SLOPE, SLOPE), (FLAT, SLOPE)],
    "periodic in x, two values": [(PERIODIC, PERIODIC), (VALUE, VALUE), (FLAT, FLAT)],
    "Robin": [(ROBIN, ROBIN)] * 3,
    "a value, Robin": [(VALUE, ROBIN), (FLAT, FLAT), (FLAT, FLAT)],
    "two Robin conditions": [(FLAT, FLAT), (ROBIN, ROBIN), (PERIODIC, PERIODIC)],
}
LEVEL, RATE = 0.35, 0.4
#: ``alpha`` and ``beta`` of ``alpha u + beta du/dn = g`` on the lower and on the upper face of an axis.
OF_ROBIN = ((2.0, 0.5), (0.7, 1.6))


class _Cost(ControlCostBase):
    """``sum_i w_i p_i^2 / 2 + c_i p_i``: no two components count alike, and with ``c`` it is not even. In a unit of ``u``
    that is ``unit`` times smaller it is the same control problem."""

    def __init__(self, tilt=0.0, unit=1.0):
        self.tilt, self.unit = tilt, unit

    def _parts(self, p):
        d = np.shape(p)[-1]
        return np.array([1.0, 2.0, 0.5])[:d] / self.unit, self.tilt * np.array([0.8, -0.5, 0.3])[:d]

    def evaluate(self, p):
        w, c = self._parts(p)
        return np.sum(w * p**2 / 2 + c * p, axis=-1)

    def dp(self, p):
        w, c = self._parts(p)
        return w * p + c

    def optimal_control(self, p):
        return -self.dp(p)

    def lagrangian(self, alpha):
        w, c = self._parts(alpha)
        return np.sum((alpha + c) ** 2 / (2 * w), axis=-1)


def _hamiltonian(control, unit, **terms):
    """The Hamiltonian with its ``V`` and ``f``, and what it is without them."""
    cost = _Cost(tilt=1.0 * (control == "tilted"), unit=unit)
    if control == "congestion":
        return CongestionHamiltonian(cost, lambda m: 1.0 + m, **terms), lambda p, m: cost.evaluate(p) / (1.0 + m)
    return SeparableHamiltonian(cost, **terms), lambda p, m: cost.evaluate(p)


def _thickness(x):
    """Per node and axis, and so large that no control here has a rate below 0."""
    return np.stack([25.0 + 3 * (i + 1) * np.sin(_turn(x)) for i in range(len(x))], axis=-1)


class _LaxFriedrichs:
    """``H((a + b) / 2) - sum_i theta_i (b_i - a_i) / 2``, a caller's own, which reads an H that is not even too."""

    def __init__(self, theta):
        self.theta = theta

    def __call__(self, H, a, b):
        return H((a + b) / 2) - np.sum(self.theta * (b - a), axis=1) / 2

    def derivatives(self, H, a, b):
        slope = H.dp((a + b) / 2)
        return (slope + self.theta) / 2, (slope - self.theta) / 2

    def running_cost(self, L, left, right):
        return L(right - left)


#: The momentum the scheme reads, from the two one-sided differences of an axis.
CENTRAL, OSHER = {"advection_scheme": "gradient_centered"}, {}
ROUY = {"numerical_hamiltonian": "rouy_tourin"}
#: The object is made in `_solve`, which has the nodes.
LAX = {"numerical_hamiltonian": "Lax-Friedrichs"}


def _momentum(a, b, options):
    if options in (CENTRAL, LAX):
        return (a + b) / 2
    a, b = np.maximum(a, 0.0), np.maximum(-b, 0.0)
    return np.maximum(a, b) if "numerical_hamiltonian" in options else np.hypot(a, b)


def _sigma(t, x, m):
    return 0.3 + 0.1 * np.sin(_turn(x)) + 0.2 * t + 0.05 * m


def _rate(t, x):
    """Of either sign. The step at t discounts the u of the next level."""
    return 0.5 + 2.0 * t + np.sin(_turn(x))


def _shape(walls, d):
    """``v``. A sine or a cosine per axis meets the condition of its two faces with zero data, and goes on beyond them; what
    the data are is added to one of them."""
    kinds = WALLS[walls][:d]

    def wave(i, x, shift=0.7):
        y = np.pi * (x[i] - START[i]) / LENGTH[i]
        lower, upper = (VALUE if kind == VALUE else kind if kind == PERIODIC else SLOPE for kind in kinds[i])
        if lower == PERIODIC:
            return np.sin(2 * y + shift)
        turn = y if lower == upper else y / 2
        # On a Robin face both the value and the slope are 0
        fades = np.prod(
            [(1 - sign * np.cos(y)) / 2 for sign, kind in zip((1, -1), kinds[i], strict=True) if kind == ROBIN], axis=0
        )
        return fades * (np.sin(turn) if lower == VALUE else np.cos(turn) + 0.2 * (ROBIN in kinds[i]))

    def data(i, x):
        """The part of ``v`` along an axis that has the walls' data: ``LEVEL`` below, and an outward slope of ``RATE``, or of
        ``-RATE`` across from a value: an upwind momentum reads the wall's own datum only where v falls outward."""
        y, (lower, upper) = x[i] - START[i], kinds[i]
        if lower == upper == ROBIN:
            return LEVEL + RATE * (y - y**2 / LENGTH[i])
        if VALUE in (lower, upper):
            rise = 0.0 if walls == "Dirichlet" else -RATE if lower == VALUE else RATE
            return LEVEL + rise * y
        s, r = (RATE * (kind == SLOPE) for kind in (lower, upper))
        return -s * y + (r + s) * y**2 / (2 * LENGTH[i])

    held = [i for i in range(d) if VALUE in kinds[i] or ROBIN in kinds[i]]
    if walls == "Dirichlet" or (walls == "Robin" and d > 1):  # One slope on every wall, so 0 where v varies along them
        return lambda x: LEVEL + 0.5 * np.prod([wave(i, x) for i in range(d)], axis=0)
    if held:  # v is one number on a face that holds a value, and so is its slope on a Robin face
        (c,) = held
        return lambda x: data(c, x) + wave(c, x) * (0.4 + 0.3 * sum(wave(i, x) for i in range(d) if i != c))
    return lambda x: (
        sum(data(i, x) + (0.4, 0.25, 0.3)[i] * wave(i, x, 0.7 + i) for i in range(d))
        + 0.2 * np.prod([wave(i, x) for i in range(d)], axis=0)
    )


def _conditions(walls, d, u, final, unit):
    """What the walls hold at t, which is one number per face."""
    kinds = WALLS[walls]

    def of(corner):
        return lambda t: float(u(t, corner))

    if walls == "no flux":
        return no_flux_bc(dimension=d)
    if walls == "Dirichlet":
        return dirichlet_bc(dimension=d, value=of([np.array(low) for low in START[:d]]))
    if walls == "Neumann":
        return neumann_bc(dimension=d, value=lambda t: unit * RATE * (1 + final - t))
    if walls == "Robin":
        alpha, beta = OF_ROBIN[1]
        level, slope = of([np.array(low) for low in START[:d]]), -unit * RATE * (d == 1)
        return robin_bc(lambda t: alpha * level(t) + beta * slope * (1 + final - t), alpha, beta, dimension=d)
    segments = []
    for i, name in enumerate("xyz"[:d]):
        for side, kind in zip(("min", "max"), kinds[i], strict=True):
            if kind == PERIODIC:
                continue
            corner = [np.array(START[j] if j != i else BOX[i][side == "max"]) for j in range(d)]
            slope = unit * (-RATE if VALUE in kinds[i] or kind == ROBIN else RATE) * (kind in (SLOPE, ROBIN))
            value = of(corner) if kind == VALUE else (lambda t, slope=slope: slope * (1 + final - t)) if slope else 0.0
            face, weights = f"{name}_{side}", {}
            if kind == ROBIN:
                alpha, beta = OF_ROBIN[side == "max"]
                weights = {"alpha": alpha, "beta": beta}
                value = lambda t, a=alpha, b=beta, u=of(corner), s=value: a * u(t) + b * s(t)  # noqa: E731
            segments.append(BCSegment(name=face, bc_type=kind, value=value, boundary=face, **weights))
    return BoundaryConditions(dimension=d, segments=segments)


def _others(t, x):
    return 2.0 + (0.3 + t) * np.cos(_turn(x))


def _solve(
    walls,
    d,
    options,
    *,
    control="even",
    shape=None,
    final=0.5,
    steps=5,
    sigma=_sigma,
    given="function",
    unit=1.0,
    constant=0.0,
    derivatives=False,
    **of_solver,
):
    """The solution at every time level, the exact one, both less ``constant`` and in ``unit``, and the solver.

    - ``given`` is how the solver has ``sigma``: as a function of ``(t, x, m)``, as its values on the grid, at one time or
      at every level, or, for one number per axis, as a diagonal matrix, or as a number if they are equal; and as the
      solve's own, in place of the problem's, if it says so.
    - ``u`` is ``unit (1 + T - t) v + constant``.
    - With ``derivatives``, ``S`` has the derivatives of ``v`` and not the scheme's differences.
    """
    shape = (9, 7, 6)[:d] if shape is None else shape
    dt, v = final / steps, _shape(walls, d)

    def u(t, x):
        return unit * (1 + final - t) * v(x) + constant

    crowd, discounted = control == "crowd", control == "discounted"
    density_terms = (lambda m, cross_density: unit * (m + cross_density[-1])) if crowd else lambda m: unit * m
    hamiltonian, h = _hamiltonian(control, unit, potential=lambda t, x: unit * _wavy(t, x), coupling=density_terms)
    periodic = tuple(i for i in range(d) if WALLS[walls][i][0] == PERIODIC)
    grid = TensorProductGrid(
        bounds=list(BOX[:d]),
        Nx_points=list(shape),
        **({"boundary_conditions": _conditions(walls, d, u, final, unit)} if len(periodic) < d else {}),
        **({"periodic_dims": periodic} if periodic else {}),
    )
    widths = [1e-3 if derivatives else side / (n - 1) for side, n in zip(LENGTH, shape, strict=False)]

    def on_a_value(x):
        """1 on a Dirichlet wall, whose row holds its value: what S is there must not matter."""
        faces = [x[i] == BOX[i][k] for i in range(d) for k in range(2) if WALLS[walls][i][k] == VALUE]
        return 1.0 * np.any(faces or [0.0 * x[0]], axis=0)

    def source(t, x):
        size, m = unit * (1 + final - t), _density(t + dt, x)  # the step at t reads the density of the next level
        momenta, spread = [], 0.0
        thickness = _thickness(x) if options == LAX else np.zeros(d)
        for i, width in enumerate(widths):
            behind, ahead = ([y + sign * width * (j == i) for j, y in enumerate(x)] for sign in (-1, 1))
            a, b = size * (v(x) - v(behind)) / width, size * (v(ahead) - v(x)) / width
            momenta.append(_momentum(a, b, options))
            spread = spread + (sigma(t, x, m) if callable(sigma) else sigma[i]) ** 2 / 2 * (b - a) / width
            spread = spread + thickness[..., i] * (b - a) / 2
        running = _wavy(t, x) + m + _others(t + dt, x) * crowd
        rest = h(np.stack(momenta, axis=-1), m) - spread + discounted * _rate(t, x) * u(t + dt, x)
        return unit * (v(x) - running + on_a_value(x)) + rest

    nodes = _nodes(shape)
    volatility = {"volatility": sigma}
    if "field" in given:
        levels = [sigma(n * dt, nodes, 0.0) for n in range(steps + 1)]
        volatility = {"volatility": np.stack(levels) if "fields" in given else levels[0], "volatility_kind": "field"}
    elif "number" in given:
        volatility = {"volatility": sigma[0]}
    elif "matrix" in given:
        volatility = {"volatility": np.diag(sigma), "volatility_kind": "tensor"}
    of_problem, of_solve = ({"volatility": 9.0}, volatility) if "solve" in given else (volatility, {})
    problem = MFGProblem(
        model=Model(hamiltonian=hamiltonian, discount_rate=_rate if discounted else None, **of_problem),
        domain=grid,
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=final),
        Nt=steps,
    )
    density, others = (np.stack([of(n * dt, nodes) for n in range(steps + 1)]) for of in (_density, _others))
    if crowd:
        of_solve["cross_density"] = np.concatenate([density, others], axis=1)
    if options == LAX:
        of_solver["numerical_hamiltonian"] = _LaxFriedrichs(_thickness([y.ravel() for y in nodes]))
    solver = HJBFDMSolver(problem, **({"newton_tolerance": 1e-10} | options | of_solver))
    guess = np.full_like(density, constant)
    solved = solver.solve_hjb_system(density, u(final, nodes), guess, source_term=source, **of_solve)
    exact = np.stack([(1 + final - n * dt) * v(nodes) for n in range(steps + 1)])
    return (np.asarray(solved) - constant) / unit, exact, solver


def _name(value):
    if isinstance(value, dict):
        return " ".join(map(str, value.values())) or "default"
    return str(value)


#: A central difference reads an H that is not even; an upwind one must refuse it.
CASES = [(walls, d, CENTRAL, "tilted") for walls in WALLS for d in (1, 2, 3)]
CASES += [(walls, d, OSHER, "even") for walls in WALLS for d in (1, 2, 3)]
CASES += [(walls, d, ROUY, "even") for walls in ("Dirichlet", "periodic") for d in (1, 2)]
CASES += [("slopes that differ", d, options, "congestion") for d in (1, 2) for options in (CENTRAL, OSHER, ROUY)]
CASES += [("a value, a slope", 1, OSHER, "crowd")]
CASES += [
    (walls, d, OSHER, "discounted") for walls in ("two values", "two Robin conditions", "periodic") for d in (1, 2)
]
CASES += [(walls, d, LAX, "tilted") for walls in ("two values", "slopes that differ", "periodic") for d in (1, 2)]


@pytest.mark.parametrize(("walls", "d", "options", "control"), CASES, ids=_name)
def test_the_solution_is_reproduced(walls, d, options, control):
    """Within seven steps of Newton's, which a matrix that is not the derivative does not reach."""
    solved, exact, _ = _solve(walls, d, options, control=control, inner_solver=InnerNewton(max_iterations=7))
    np.testing.assert_allclose(solved, exact, rtol=0, atol=1e-9)


def _still(t, x, m):
    return _sigma(0.0, x, 0.0)


def _moving(t, x, m):
    return _sigma(t, x, 0.0)


GIVEN = [(d, _sigma, "the solve's function", None) for d in (1, 2)]
GIVEN += [(d, (s, s)[:d], "the solve's number", None) for d in (1, 2) for s in (0.4, 0.0)]
GIVEN += [(d, _still, f"the {whose}'s field", None) for d in (1, 2) for whose in ("problem", "solve")]
GIVEN += [(d, _moving, "the problem's fields", None) for d in (1, 2)]
GIVEN += [(d, (0.3, 0.5, 0.4)[:d], f"the {whose}'s matrix", None) for d in (2, 3) for whose in ("problem", "solve")]
#: As many nodes as a matrix has entries.
GIVEN += [(2, _still, f"the {whose}'s field", (2, 2)) for whose in ("problem", "solve")]


@pytest.mark.parametrize(
    ("d", "sigma", "given", "shape"), GIVEN, ids=lambda value: getattr(value, "__name__", str(value))
)
def test_sigma_is_read_as_it_is_declared(d, sigma, given, shape):
    solved, exact, _ = _solve("slopes that differ", d, OSHER, sigma=sigma, given=given, shape=shape)
    np.testing.assert_allclose(solved, exact, rtol=0, atol=1e-9)


def _a_step_of_newtons_and_then_sweeps(step):
    """The sweeps write into one array."""
    u = np.array(InnerNewton(max_iterations=1)(step))
    for _ in range(60):
        if step.solved(u):
            break
        u -= np.where(step.walls, 1.0, step.dt) * step.residual(u)
    return u


def _three_sweeps(A, b, x):
    lower = sparse.tril(A, format="csr")
    for _ in range(3):
        x = x + spsolve_triangular(lower, b - A @ x)
    return x


def _the_best_of_three(step, u, control):
    """At each node the control under which the step's equation asks most of ``u``: the minimising one, or it with some
    motion to the other neighbour, or the round's before."""
    best = step.control(u)
    offered = np.stack([best, best + best[..., ::-1] / 2, control])
    asked = [A @ u.ravel() - b for A, b in map(step.equation, offered)]
    return offered[np.argmax(asked, axis=0), np.arange(u.size)]


#: What solves a step, and the horizon of its two steps: value iteration needs a short one.
PATHS = {
    "over-relaxed": (InnerFixedPoint(max_iterations=60, relaxation=1.2), 0.001),
    "damped": (InnerFixedPoint(max_iterations=300, relaxation=0.4), 0.06),
    "a caller's": (_a_step_of_newtons_and_then_sweeps, 0.001),
    "Howard's": (InnerPolicyIteration(max_iterations=7), 0.2),
    "modified": (InnerPolicyIteration(max_iterations=100, linear_solve=_three_sweeps), 0.2),
    "the best of three": (InnerPolicyIteration(max_iterations=7, improve=_the_best_of_three), 0.2),
}
ON_EVERY_SCHEME = [(path, options) for path in list(PATHS)[:3] for options in (CENTRAL, OSHER, ROUY)]
WITH_CONTROLS = [(path, options) for path in list(PATHS)[3:] for options in (OSHER, ROUY)] + [("Howard's", LAX)]


@pytest.mark.parametrize("walls", ["two values", "slopes that differ", "periodic"])
@pytest.mark.parametrize(("path", "options"), ON_EVERY_SCHEME + WITH_CONTROLS, ids=_name)
def test_every_inner_solver_solves_the_same_step(path, options, walls):
    """Value iteration, over-relaxed and over a step at which it only converges if it is damped, a caller's own, and policy
    iteration, with each control's equation solved or only swept, and with the minimising control taken or found among
    others. An offered control wins if `upwind_speed` is not the dual of `upwind_momentum`."""
    how, final = PATHS[path]
    solved, exact, solver = _solve(walls, 2, options, final=final, steps=2, inner_solver=how)
    np.testing.assert_allclose(solved, exact, rtol=0, atol=1e-9)
    assert not solver.inner_solve_failures()


@pytest.mark.parametrize(("options", "order"), [(OSHER, 1), (CENTRAL, 2)], ids=_name)
@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("walls", ["a value, a slope", "slopes that differ", "periodic"])
def test_the_error_falls_at_the_schemes_order(walls, d, options, order):
    """The differences are the derivatives' to that order, so the scheme they define is one for the equation itself."""
    errors = []
    for n in (21, 41):
        solved, exact, _ = _solve(walls, d, options, shape=(n, n - 4)[:d], final=0.2, steps=1, derivatives=True)
        errors.append(np.abs(solved - exact).max())
    assert np.log2(errors[0] / errors[1]) > order - 0.2


@pytest.mark.parametrize(("d", "path"), [(1, "newton"), (2, "newton"), (2, "fixed_point")])
@pytest.mark.parametrize("unit", [1e-6, 1e3])
def test_the_unit_of_u_is_the_callers(unit, d, path):
    time = {"final": 0.001, "steps": 2} if path == "fixed_point" else {}
    solved, exact, _ = _solve("a value, a slope", d, OSHER, unit=unit, inner_solver=path, **time)
    np.testing.assert_allclose(solved, exact, rtol=0, atol=1e-9)


@pytest.mark.parametrize("walls", ["slopes that differ", "periodic"])
@pytest.mark.parametrize("d", [1, 2])
def test_a_constant_in_u_only_adds_itself(d, walls):
    solved, exact, _ = _solve(walls, d, OSHER, constant=1e6)
    np.testing.assert_allclose(solved, exact, rtol=0, atol=5e-9)


def _plain(shape, conditions=None, *, final=1.0, steps=2, volatility=0.3, volatility_kind=None, rate=None, **terms):
    """The box with one condition, no flux unless another is given, and ``H = |p|^2 / 2`` unless one is given."""
    d = len(shape)
    hamiltonian = terms.pop("hamiltonian", None) or SeparableHamiltonian(QuadraticControlCost(1.0), **terms)
    return MFGProblem(
        model=Model(
            hamiltonian=hamiltonian, volatility=volatility, volatility_kind=volatility_kind, discount_rate=rate
        ),
        domain=TensorProductGrid(
            bounds=list(BOX[:d]), Nx_points=list(shape), boundary_conditions=conditions or no_flux_bc(dimension=d)
        ),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=final),
        Nt=steps,
    )


def _backward(solver, terminal, **options):
    """The value function from ``terminal``, which is every step's first guess, with a density of 1."""
    levels = solver.problem.Nt + 1
    return solver.solve_hjb_system(
        np.ones((levels, *terminal.shape)), terminal, np.stack([terminal] * levels), **options
    )


@pytest.mark.parametrize("rtol", [1e-6, 1e-300])
@pytest.mark.parametrize("value", [None, 0.4], ids=["no flux", "Dirichlet"])
@pytest.mark.parametrize(("d", "path"), [(1, "newton"), (2, "newton"), (2, "fixed_point")])
def test_a_step_left_unfinished_reports_its_residual_and_its_bound(d, path, value, rtol):
    """Both as CONVENTIONS.md, *What a tolerance bounds*, writes them, computed here by hand, with central differences. The
    smaller tolerance leaves the bound its rounding part alone."""
    shape, final, steps = (9, 7)[:d], 0.5, 2
    walls = value is not None
    conditions = dirichlet_bc(dimension=d, value=value) if walls else None
    problem = _plain(shape, conditions, final=final, steps=steps, potential=_wavy)
    solver = HJBFDMSolver(
        problem,
        {"newton": InnerNewton, "fixed_point": InnerFixedPoint}[path](max_iterations=1),
        newton_tolerance=rtol,
        on_inner_failure="record",
        **CENTRAL,
    )
    x, dt = _nodes(shape), final / steps
    after = np.cos(np.pi * (x[0] - START[0]) / LENGTH[0]) + 0.3 * x[-1]
    returned = _backward(solver, after)[1]
    failure = next(failure for failure in solver.inner_solve_failures() if failure.t_idx == 1)

    weights, wall = np.ones(shape), np.zeros(shape, dtype=bool)
    for i, n in enumerate(shape):
        share = np.full(n, LENGTH[i] / (n - 1))
        share[[0, -1]] /= 2
        weights = weights * share.reshape([-1 if j == i else 1 for j in range(d)])
        wall |= walls & ((x[i] == BOX[i][0]) | (x[i] == BOX[i][1]))

    def norm(f, rows=1.0):
        return np.sqrt(np.sum(weights * rows * f**2))

    def spread(f, rows=1.0):
        return norm(f - np.sum(weights * rows * f) / np.sum(weights * rows), rows)

    def residual(u):
        value_of_h = -_wavy(dt, x)
        for i, n in enumerate(shape):
            around, h = np.pad(u, [(1, 1) if j == i else (0, 0) for j in range(d)], mode="reflect"), LENGTH[i] / (n - 1)
            behind, ahead = (np.take(around, np.arange(n) + shift, axis=i) for shift in (0, 2))
            value_of_h = (
                value_of_h + ((ahead - behind) / (2 * h)) ** 2 / 2 - 0.3**2 / 2 * (ahead - 2 * u + behind) / h**2
            )
        return np.where(wall, u - (value or 0.0), (u - after) / dt + value_of_h)

    # The step's level: the mean of what a constant value function would become, which a Dirichlet wall fixes instead.
    level = 0.0 if walls else np.mean(after + dt * _wavy(dt, x))
    start = residual(after)
    bound = rtol * (spread(after) + dt * spread(start, ~wall)) / final
    bound += 100 * np.finfo(float).eps * (norm(after - level) + dt * norm(start)) / dt
    assert failure.tolerance == pytest.approx(bound, rel=1e-9, abs=0)
    assert failure.residual == pytest.approx(norm(residual(returned)), rel=1e-9, abs=0)


def test_a_step_that_is_not_solved_is_an_error_unless_it_is_asked_to_be_recorded():
    """The library judges what the inner solver returns, and does not ask it. A linear solve that returns its start leaves
    each method there, and a control that is not improved is not the minimising one."""
    still = [solver(linear_solve=lambda A, b, x0: x0) for solver in (InnerNewton, InnerPolicyIteration)]
    still += [InnerPolicyIteration(improve=lambda step, u, control: control), InnerPolicyIteration(max_iterations=1)]
    for shape in ((9,), (9, 7)):
        for inner_solver in (InnerNewton(max_iterations=1), lambda step: step.guess, *still):
            solver = HJBFDMSolver(_plain(shape), inner_solver)
            with pytest.raises(ConvergenceError, match="t_idx=1"):
                _backward(solver, _nodes(shape)[0] ** 2)


@pytest.mark.parametrize(("shape", "constant"), [((41,), 0.0), ((41, 7), 0.0), ((1001,), 1e7)], ids=str)
def test_a_step_from_a_constant_to_a_walls_value_is_solved(shape, constant):
    """The first step's bound is its rounding part, from a u that is constant, and no iterate meets it over the rounding of
    u's diffusion (#3259). By Cole and Hopf ``w = exp(-u / sigma^2)`` solves the heat equation, 1 at T and
    ``exp(-1 / sigma^2)`` on the exit. The constant's rounding is above the tolerance, so its steps are reported, but u is
    the same: a stop that reads the rounding alone takes the start for the answer."""
    d, steps, final = len(shape), 20, 1.0
    exit_ = BCSegment(name="exit", bc_type=VALUE, value=constant + 1.0, boundary="x_max")
    conditions = BoundaryConditions(dimension=d, segments=[exit_], default_bc=FLAT)
    solver = HJBFDMSolver(
        _plain(shape, conditions, final=final, steps=steps, volatility=1.0), on_inner_failure="record"
    )
    solved = _backward(solver, np.full(shape, constant))[0].reshape(shape[0], -1) - constant
    assert constant or not solver.inner_solve_failures()
    k = np.arange(60)
    mu = (k + 0.5) * np.pi / LENGTH[0]
    modes = 2 * (-1.0) ** k / (mu * LENGTH[0]) * np.exp(-(mu**2) / 2 * final)
    along = np.linspace(0.0, LENGTH[0], shape[0])
    w = np.exp(-1.0) + (1 - np.exp(-1.0)) * np.cos(np.outer(along, mu)) @ modes
    np.testing.assert_allclose(solved, np.broadcast_to(-np.log(w)[:, None], solved.shape), rtol=0, atol=0.03)


@pytest.mark.parametrize("path", ["newton", "fixed_point"])
def test_over_a_short_horizon_a_step_that_is_accepted_has_the_walls_value(path):
    """The bound is one of a rate and grows like 1 / T, so at this T the start is within it (#3286, which is open in 1-D)."""
    problem = _plain((9, 9), dirichlet_bc(dimension=2, value=0.5), final=1e-8, steps=1)
    solver = HJBFDMSolver(problem, InnerFixedPoint(relaxation=0.8) if path == "fixed_point" else path)
    solved = _backward(solver, 0.1 * np.cos(np.pi * _nodes((9, 9))[0]))[0]
    walls = np.concatenate([solved[0], solved[-1], solved[:, 0], solved[:, -1]])
    np.testing.assert_allclose(walls, 0.5, rtol=0, atol=1e-5)


@pytest.mark.parametrize(("d", "walls"), [(1, "two values"), (1, "periodic"), (2, "a value, a slope"), (2, "periodic")])
def test_a_callers_matrix_is_read_in_place_of_the_solvers(d, walls):
    """A diagonal one, with which the step is a Jacobi sweep. Its rows on a Dirichlet wall are not read. It is handed u and
    not the unknown the step solves for, which is less than u by the step's level."""
    seen = {}

    def jacobian(t, u, m):
        seen[t] = u, m
        rows = np.full(u.size, 1 / 0.002 + 20.0)
        x = _nodes((9, 7)[:d])[0].ravel()
        if walls != "periodic":
            rows[x == BOX[0][0]] = np.nan
        return np.diag(rows)

    newton = InnerNewton(jacobian=jacobian, max_iterations=60)
    solved, exact, _ = _solve(walls, d, OSHER, final=0.01, steps=5, inner_solver=newton)
    np.testing.assert_allclose(solved, exact, rtol=0, atol=1e-9)
    assert sorted(seen) == pytest.approx([0.0, 0.002, 0.004, 0.006, 0.008])
    u, m = seen[0.0]
    np.testing.assert_allclose(np.reshape(u, exact[0].shape), exact[0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(np.ravel(m), np.ravel(_density(0.002, _nodes(exact[0].shape))), rtol=0, atol=1e-12)


class _NoCost(_Cost):
    """``H = 0``, so with no diffusion every node has an ordinary differential equation of its own."""

    def _parts(self, p):
        w, c = super()._parts(p)
        return 0.0 * w, 0.0 * c


@pytest.mark.parametrize("sides", ["below", "above", "both"])
@pytest.mark.parametrize("d", [1, 2])
def test_an_obstacle_holds_at_every_step(d, sides):
    """The source first presses u against the obstacle and then takes it off, or, between two, presses it against the other
    until the last step: projected at the end alone u is another."""
    shape, steps, dt = (9, 7)[:d], 10, 0.1
    x = _nodes(shape)
    low, high = -0.2 - 0.1 * x[0] * x[-1] ** 2, 0.2 + 0.1 * x[0] ** 2 * x[-1]
    if sides == "both":
        obstacle = BilateralConstraint(low, high)
    else:
        obstacle = ObstacleConstraint(low if sides == "below" else high, "lower" if sides == "below" else "upper")

    def source(t, x):
        return (-3.0 if sides == "above" else 3.0) * np.sin(2 * np.pi * (t + dt / 2)) * (1.0 + x[0])

    problem = _plain(shape, final=steps * dt, steps=steps, volatility=0.0, hamiltonian=SeparableHamiltonian(_NoCost()))
    solved = _backward(HJBFDMSolver(problem, constraint=obstacle), np.zeros(shape), source_term=source)
    u, held = np.zeros(shape), 0
    for n in reversed(range(steps)):
        free = u = u + dt * source(n * dt, x)
        u = u if sides == "above" else np.maximum(u, low)
        u = u if sides == "below" else np.minimum(u, high)
        held += np.any(u != free)
        np.testing.assert_allclose(solved[n], u, rtol=0, atol=1e-10)
    assert 0 < held < steps


class _Uneven(HamiltonianBase):
    """A congestion that also varies with t and x."""

    def __call__(self, t, x, p, m):
        return (1.0 + t + x[0]) * _Cost().evaluate(p) / (1.0 + m)


@pytest.mark.parametrize("options", [OSHER, ROUY, CENTRAL], ids=_name)
@pytest.mark.parametrize("shape", [(41,), (17, 15)], ids=str)
def test_the_linearised_operator_is_the_derivative_and_the_transport_of_the_density(shape, options):
    """On the nodes inside, of ``H`` at the scheme's momentum. Under Engquist and Osher's its transpose is the operator that
    `FPFDMSolver` moves the density with; under Rouy and Tourin's it is not, at a local maximum of u, and under the central
    difference it is nowhere."""
    d, rng = len(shape), np.random.default_rng(5)
    hamiltonian, x = _Uneven(), _nodes(shape)
    problem = _plain(shape, hamiltonian=hamiltonian)
    u, m, along = rng.normal(size=shape), 1.0 + rng.random(shape), rng.normal(size=shape)
    inside = (slice(1, -1),) * d

    def scheme(u):
        momenta = []
        for i, n in enumerate(shape):
            step = np.diff(u, axis=i) * (n - 1) / LENGTH[i]
            a, b = (np.take(step, range(k, n - 2 + k), axis=i) for k in (0, 1))
            others = tuple(slice(None) if j == i else slice(1, -1) for j in range(d))
            momenta.append(_momentum(a[others], b[others], options))
        return hamiltonian(0.3, [y[inside] for y in x], np.stack(momenta, axis=-1), m[inside])

    operator = HJBFDMSolver(problem, **options).build_linearized_operator(u, m, time=0.3)
    slope = (scheme(u + 1e-7 * along) - scheme(u - 1e-7 * along)) / 2e-7
    np.testing.assert_allclose((operator @ along.ravel()).reshape(shape)[inside], slope, rtol=1e-5)
    nodes = np.arange(u.size).reshape(shape)
    assert abs(operator[np.setdiff1d(nodes, nodes[inside])]).max() == 0

    problem = _plain(shape)
    operator = HJBFDMSolver(problem, **options).build_linearized_operator(u, m, time=0.0)
    transport = FPFDMSolver(problem).build_advection_operator(u)
    block = np.ix_(nodes[inside].ravel(), nodes[inside].ravel())
    apart = np.abs(operator.toarray().T[block] - transport.toarray()[block]).max()
    assert apart < 1e-9 if options == OSHER else apart > 1.0


class _Tilted(HamiltonianBase):
    """``|p|^2 / 2`` and a part whose sign goes with that of ``p``."""

    def __init__(self, part):
        super().__init__()
        self.part = part

    def __call__(self, t, x, p, m):
        return 0.5 * np.sum(p**2, axis=-1) + self.part(x, p, m)


#: Each is even in p wherever a probe looks that leaves out one of its loops: over the axes, over the other components of
#: p, over the points and over the densities.
TILTED = {
    "in y alone": lambda x, p, m: 0.7 * p[..., 1],
    "off the axes alone": lambda x, p, m: 0.7 * p[..., 0] * p[..., 1] ** 2,
    "but at the first point": lambda x, p, m: 0.7 * (x[0] - START[0]) * p[..., 0],
    "but at one density": lambda x, p, m: 0.7 * (m - 0.5) * p[..., 0],
}


def test_a_hamiltonian_that_is_not_convex_stays_below_its_walls():
    """Where u is largest the upwind momentum is 0, and H(0) = 0, so the scheme's u is nowhere above its walls and its start.
    The steps that a convex H takes in full end at 9.7 here, with no error."""
    hamiltonian = _Tilted(lambda x, p, m: -np.sum(p**4, axis=-1) / 256)
    walls = dirichlet_bc(dimension=2, value=6.0)
    solver = HJBFDMSolver(_plain((11, 11), walls, hamiltonian=hamiltonian, final=0.5, volatility=0.2))
    x = _nodes((11, 11))
    assert np.max(_backward(solver, 0.1 * (np.cos(np.pi * x[0]) + np.cos(np.pi * x[1])))) <= 6.0 + 1e-6


@pytest.mark.parametrize("where", TILTED)
def test_an_upwind_momentum_is_refused_where_h_is_not_even(where):
    with pytest.raises(NotImplementedError, match="not even"):
        HJBFDMSolver(_plain((9, 7), hamiltonian=_Tilted(TILTED[where])))


class _Doubled(_LaxFriedrichs):
    def __call__(self, H, a, b):
        return super().__call__(H, 2 * a, 2 * b)


def _falling():
    return CongestionHamiltonian(QuadraticControlCost(1.0), lambda m: -(1.0 + m), congestion_factor_dm=lambda m: -1.0)


def _graded():
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0)],
        Nx_points=[5],
        spacing_type="custom",
        custom_coordinates=[np.array([0.0, 0.1, 0.3, 0.6, 1.0])],
        boundary_conditions=no_flux_bc(dimension=1),
    )
    return MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0)), volatility=0.3),
        domain=grid,
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=1.0),
        Nt=2,
    )


REFUSED_AT_CONSTRUCTION = {
    "an H that falls with |p|": (
        lambda: {"problem": _plain((9,), hamiltonian=_falling())},
        NotImplementedError,
        "decreas",
    ),
    "steps that differ": (lambda: {"problem": _graded()}, ValueError, "TensorProductGrid"),
    "Robin": (
        lambda: {"problem": _plain((9,), robin_bc(1.0, alpha=1.0, beta=0.0, dimension=1))},
        NotImplementedError,
        "beta",
    ),
    "Robin with an array": (
        lambda: {"problem": _plain((9,), robin_bc(1.0, alpha=1.0, beta=np.array([0.0]), dimension=1))},
        NotImplementedError,
        "beta",
    ),
    "an advection scheme": (lambda: {"advection_scheme": "divergence_upwind"}, ValueError, "advection_scheme"),
    "a numerical Hamiltonian": (lambda: {"numerical_hamiltonian": "godunov"}, ValueError, "numerical_hamiltonian"),
    "a numerical Hamiltonian beside a central difference": (lambda: CENTRAL | ROUY, ValueError, "gradient_centered"),
    "a numerical Hamiltonian of another H": (
        lambda: {"numerical_hamiltonian": _Doubled(1.0)},
        ValueError,
        "not consistent",
    ),
    "a viscosity that broadcasts to N columns": (
        lambda: {"numerical_hamiltonian": _LaxFriedrichs(np.ones(9))},
        CallableRefusedError,
        "derivatives",
    ),
    "an inner solver": (lambda: {"inner_solver": "howard"}, ValueError, "inner_solver"),
    "no relaxation": (lambda: {"inner_solver": InnerFixedPoint(relaxation=0.0)}, ValueError, "relaxation"),
    "an infinite relaxation": (lambda: {"inner_solver": InnerFixedPoint(relaxation=np.inf)}, ValueError, "relaxation"),
    "no step": (lambda: {"inner_solver": InnerNewton(max_iterations=0)}, ValueError, "max_iterations"),
    "part of a step": (lambda: {"inner_solver": InnerNewton(max_iterations=2.5)}, TypeError, "max_iterations"),
    "a tolerance of 0": (lambda: {"newton_tolerance": 0.0}, ValueError, "newton_tolerance"),
    "a tolerance of infinity": (lambda: {"newton_tolerance": np.inf}, ValueError, "newton_tolerance"),
    "a failure policy": (lambda: {"on_inner_failure": "warn"}, ValueError, "on_inner_failure"),
    "another backend": (lambda: {"backend": "torch"}, NotImplementedError, "backend"),
}


@pytest.mark.parametrize("case", REFUSED_AT_CONSTRUCTION)
def test_a_solver_that_would_solve_another_problem_is_refused(case):
    given, error, name = REFUSED_AT_CONSTRUCTION[case]
    with pytest.raises(error, match=name):
        HJBFDMSolver(**({"problem": _plain((9,))} | given()))


def _half_an_exit():
    half = BCSegment(name="half", bc_type=VALUE, value=0.5, boundary="x_max", region={1: (-0.2, 0.3)})
    return BoundaryConditions(dimension=2, segments=[half], default_bc=FLAT)


def _with_a_matrix(matrix):
    return HJBFDMSolver(_plain((9,)), InnerNewton(jacobian=lambda t, u, m: matrix))


def _under(obstacle):
    return HJBFDMSolver(_plain((9,)), constraint=ObstacleConstraint(np.full(9, obstacle), "lower"))


FLOWS, TENSOR = np.ones((3, 9, 7)), {"volatility_kind": "tensor"}
SHEARED = np.array([[0.3, 0.1], [0.0, 0.3]])
REFUSED_BY_THE_SOLVE = {
    "part of a face": (lambda: _backward(HJBFDMSolver(_plain((9, 7), _half_an_exit())), FLOWS[0]), ValueError, "x_max"),
    "a density of another shape": (
        lambda: HJBFDMSolver(_plain((9, 7))).solve_hjb_system(np.ones((3, 7, 9)), FLOWS[0], FLOWS),
        ValueError,
        "M_density",
    ),
    "a terminal value of another shape": (
        lambda: HJBFDMSolver(_plain((9, 7))).solve_hjb_system(FLOWS, np.ones((7, 9)), FLOWS),
        ValueError,
        "U_final",
    ),
    "a matrix that is not diagonal": (
        lambda: _backward(HJBFDMSolver(_plain((9, 7))), FLOWS[0], volatility=SHEARED, **TENSOR),
        NotImplementedError,
        "non-diagonal",
    ),
    "a problem's matrix that is not diagonal": (
        lambda: _backward(HJBFDMSolver(_plain((9, 7), volatility=SHEARED, **TENSOR)), FLOWS[0]),
        NotImplementedError,
        "non-diagonal",
    ),
    "a matrix per point": (
        lambda: _backward(HJBFDMSolver(_plain((9, 7))), FLOWS[0], volatility=np.ones((9, 7, 2, 2)), **TENSOR),
        NotImplementedError,
        "per point",
    ),
    "a function that returns a matrix": (
        lambda: _backward(HJBFDMSolver(_plain((9, 7))), FLOWS[0], volatility=lambda t, x, m: np.eye(2), **TENSOR),
        NotImplementedError,
        "callable",
    ),
    "a matrix in 1-D": (
        lambda: _backward(HJBFDMSolver(_plain((9,))), np.ones(9), volatility=np.eye(1), **TENSOR),
        (ValueError, NotImplementedError),
        "volatility",
    ),
    "another population in 2-D": (
        lambda: _backward(HJBFDMSolver(_plain((9, 7))), FLOWS[0], cross_density=FLOWS),
        NotImplementedError,
        "cross_density",
    ),
    "a discount with no weight left on the next level": (
        # 3 at the second of three steps of 1/3, and below 0 at the others
        lambda: _backward(HJBFDMSolver(_plain((9,), steps=3, rate=lambda t: 3 - 60 * (t - 1 / 3) ** 2)), np.ones(9)),
        ValueError,
        r"discount_rate .* Nt above .* = 3\.0\b",
    ),
    "a discount that is NaN at a node": (
        lambda: _backward(HJBFDMSolver(_plain((9,), rate=lambda t, x: 0 / (x[0] - START[0]))), np.ones(9)),
        NonFiniteReadError,
        "discount_rate",
    ),
    "a start outside its obstacle": (lambda: _backward(_under(1.0), np.full(9, 1.0 - 1e-9)), ValueError, "U_terminal"),
    "a caller's matrix of another size": (
        lambda: _backward(_with_a_matrix(np.eye(8)), np.arange(9.0)),
        CallableRefusedError,
        "jacobian",
    ),
    "a caller's matrix with a NaN": (
        lambda: _backward(_with_a_matrix(np.full((9, 9), np.nan)), np.arange(9.0)),
        NonFiniteReadError,
        "jacobian",
    ),
    "the controls of a central difference": (
        lambda: _backward(HJBFDMSolver(_plain((9, 7)), "policy_iteration", "gradient_centered"), FLOWS[0]),
        NotImplementedError,
        "gradient_centered",
    ),
    "the controls of an H that is not its cost": (
        lambda: _backward(HJBFDMSolver(_plain((9, 7), hamiltonian=_congested()), "policy_iteration"), FLOWS[0]),
        NotImplementedError,
        "CongestionHamiltonian",
    ),
    "a velocity for a control": (
        lambda: _backward(
            HJBFDMSolver(_plain((9,)), InnerPolicyIteration(improve=lambda step, u, control: -control)), np.arange(9.0)
        ),
        CallableRefusedError,
        "below 0",
    ),
    "a linearised operator across a seam": (
        lambda: HJBFDMSolver(_periodic()).build_linearized_operator(np.ones(9), np.ones(9), time=0.0),
        NotImplementedError,
        "periodic",
    ),
    "a linearised operator at an exit": (
        lambda: HJBFDMSolver(_plain((9,), dirichlet_bc(dimension=1, value=0.0))).build_linearized_operator(
            np.ones(9), np.ones(9), time=0.0
        ),
        NotImplementedError,
        "dirichlet",
    ),
}


def _congested():
    return CongestionHamiltonian(QuadraticControlCost(1.0), lambda m: 1.0 + m)


def _periodic():
    return MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0)), volatility=0.3),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[9], periodic_dims=(0,)),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=1.0),
        Nt=2,
    )


@pytest.mark.parametrize("case", REFUSED_BY_THE_SOLVE)
def test_a_solve_of_another_problem_is_refused(case):
    solve, error, name = REFUSED_BY_THE_SOLVE[case]
    with pytest.raises(error, match=name):
        solve()


def test_a_start_that_is_off_its_obstacle_by_rounding_is_accepted():
    solved = _backward(_under(1.0), np.full(9, 1.0 - 1e-13))
    np.testing.assert_allclose(solved, 1.0, rtol=0, atol=1e-9)
