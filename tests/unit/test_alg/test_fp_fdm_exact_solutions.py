"""`FPFDMSolver` against exact densities, what it reads from its inputs, and the inputs it refuses.

The equation is ``m_t + div(alpha m) - sum_ij d_i d_j(A_ij m) = S``, ``A = Sigma Sigma^T / 2``, with a density ``m(t, x)``
chosen first and ``S`` computed from it: the difference of ``m`` over a step, and the balance of a node's cell, which is what
flows out of it through its faces, each by the scheme's formula, over its size. The cell of a node on a wall is half as
wide, and what leaves through the wall is ``J.n = q``. All of it is written here, on functions that go on beyond the
walls. So the solution is ``m`` to round-off, on one coarse grid, for the scheme with these fluxes and for no other.

The value function, ``sigma``, the velocity and the walls' data all move in time, so a term read at another level shows.
"""

from __future__ import annotations

import warnings
from functools import partial

import pytest
from test_sl_exact_solutions import BOX, LENGTH, START, _nodes

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import spsolve, spsolve_triangular

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling.fictitious_play import FictitiousPlayIterator
from mfgarchon.alg.numerical.coupling.fixed_point_iterator import FixedPointIterator
from mfgarchon.alg.numerical.coupling.graph_coupling import AdjacencyCoupling
from mfgarchon.alg.numerical.coupling.graph_mfg_solver import GraphMFGSolver
from mfgarchon.alg.numerical.coupling.mfg_residual import MFGResidual
from mfgarchon.alg.numerical.coupling.multi_population_iterator import MultiPopulationIterator
from mfgarchon.alg.numerical.coupling.newton_mfg_solver import NewtonMFGSolver
from mfgarchon.alg.numerical.coupling.regime_switching_iterator import RegimeSwitchingIterator
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import ConvergenceError, HJBFDMSolver
from mfgarchon.core.hamiltonian import L1ControlCost, QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.multi_population import MultiPopulationProblem
from mfgarchon.core.regime_switching import RegimeSwitchingConfig
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import (
    BCSegment,
    BCType,
    BoundaryConditions,
    dirichlet_bc,
    flux_bc,
    neumann_bc,
    no_flux_bc,
    robin_bc,
)

pytestmark = pytest.mark.filterwarnings("ignore")

LAM = 2.0
VALUE, FLUX, FLAT, PERIODIC, CAPPED = BCType.DIRICHLET, BCType.FLUX, BCType.NO_FLUX, "periodic", "capped"
ROBIN = BCType.ROBIN
#: The faces of each axis. A shared Dirichlet wall is an exit, where m = 0; the FP's own holds the density it gives.
WALLS = {
    "no flux": ((FLAT, FLAT),) * 3,
    "exit": ((VALUE, VALUE),) * 3,
    "an exit beside walls": ((FLAT, VALUE), (FLAT, FLAT), (FLAT, FLAT)),
    "density": ((VALUE, VALUE),) * 3,
    "flux": ((FLUX, FLUX),) * 3,
    "a density, a flux": ((VALUE, FLUX), (FLUX, VALUE), (FLAT, FLUX)),
    "periodic": ((PERIODIC, PERIODIC),) * 3,
    "a capped exit": ((FLAT, FLAT), (FLAT, CAPPED), (FLAT, FLAT)),
    "a capped exit, a flux": ((FLUX, CAPPED),),
    "an exit at a rate": ((ROBIN, ROBIN),) * 3,
    "Robin": ((ROBIN, FLUX), (VALUE, ROBIN), (FLAT, ROBIN)),
}
CAP = 0.15


def _angle(i, x):
    return 2 * np.pi * (x[i] - START[i]) / LENGTH[i]


def _wave(t, x, shift, size):
    """Of every axis's period, with no symmetry about a wall."""
    d = len(x)
    waves = [np.cos(_angle(i, x) + shift + i + (1 + i) * t) for i in range(d)]
    return size * (sum((1.0, 0.8, 0.6)[i] * waves[i] for i in range(d)) / d + 0.4 * np.prod(waves, axis=0))


def _density(t, x):
    return 1.0 + _wave(t, x, 0.7, 0.4)


def _value(t, x):
    return _wave(2 * t, x, 2.1, 0.5)


def _velocity(i, t, x, m=0.0):
    return _wave(3 * t, x, 0.3 + 1.3 * i, 0.7) * (1 + 0.2 * m)


def _through(t, x):
    """``q``, the mass that leaves per unit time and area."""
    return 0.1 + _wave(t, x, 4.0, 0.1)


def _through_a_face(i, k):
    """One that differs from face to face."""
    return lambda t, x: (1 + i + k / 2) * _through(t, x)


def _robin(walls, k):
    """``alpha`` and ``beta`` of ``J.n = (D / beta) (alpha m - g)``, and ``g``, which is 0 on an exit at a rate."""
    if walls == "Robin":
        return (0.7, 1.6) if k else (2.0, 0.5), lambda t, x: 0.3 + _wave(t, x, 1.1, 0.2)
    return (2.0, 0.5), lambda t, x: 0.0


def _sigma(t, x, m):
    return 0.3 + 0.1 * np.sin(_angle(0, x)) + 0.2 * t + 0.05 * m


def _matrix(t, x, m, across=0.12):
    """Symmetric, no two entries alike. Off the diagonal they are 0 at the first node, and in 2-D never above 0."""
    d, s, across = len(x), _sigma(t, x, m), across * np.sin(_angle(0, x) / 2) ** 2

    def entry(i, j):
        return s * ((1.0, 0.7, 0.8)[i] if i == j else across * (i + j) * (-1) ** (i + j))

    return [[entry(i, j) for j in range(d)] for i in range(d)]


def _moved(x, i, h):
    return [y + h * (j == i) for j, y in enumerate(x)]


class _Scheme:
    """The balance of a node's cell on a grid with these widths, for the functions of ``x`` that it is handed."""

    def __init__(self, walls, widths):
        self.kinds, self.widths = WALLS[walls], widths

    def ends(self, i, x):
        return [(np.abs(x[i] - BOX[i][k]) < 1e-9) & (self.kinds[i][k] != PERIODIC) for k in (0, 1)]

    def on(self, kinds, x):
        """Is it a node of a wall of one of these kinds?"""
        ends = [(self.kinds[i][k] in kinds) & self.ends(i, x)[k] for i in range(len(x)) for k in (0, 1)]
        return np.any(np.broadcast_arrays(*ends), axis=0)

    def outflow(self, flux, x, q=lambda i, k, x: 0.0):
        """With ``q(i, k, x)`` through the wall at the end ``k`` of axis ``i``."""
        total = 0.0
        for i, h in enumerate(self.widths):
            low, high = self.ends(i, x)
            given = [q(i, k, x) if self.kinds[i][k] in (FLUX, CAPPED, ROBIN) else 0.0 for k in (0, 1)]
            out, into = np.where(high, given[1], flux(i, x)), np.where(low, -given[0], flux(i, _moved(x, i, -h)))
            total = total + (out - into) / (h * np.where(low | high, 0.5, 1.0))
        return total

    def spread(self, spreads):
        """The flux of ``-sum_j d_j(A_ij m)`` through the face after ``x``, with ``spreads(i, j, x)`` for ``A_ij m``."""

        def flux(i, x):
            h, after = self.widths[i], _moved(x, i, self.widths[i])
            total = -(spreads(i, i, after) - spreads(i, i, x)) / h
            for j, k in enumerate(self.widths):
                if j != i:
                    across = [spreads(i, j, _moved(y, j, k)) - spreads(i, j, _moved(y, j, -k)) for y in (x, after)]
                    total = total - (across[0] + across[1]) / (4 * k)
            return total

        return flux

    def at_nodes(self, u):
        """``-grad u / LAM`` by central differences, one-sided on a wall."""

        def velocity(i, x):
            low, high = self.ends(i, x)
            h = self.widths[i]
            rise = np.where(high, u(x), u(_moved(x, i, h))) - np.where(low, u(x), u(_moved(x, i, -h)))
            return -rise / (h * np.where(low | high, 1, 2)) / LAM

        return velocity

    def donor(self, velocity, m, *, faces=False):
        """The upwind flux, at the velocity of the face or at the mean of its two nodes'."""

        def flux(i, x):
            after = _moved(x, i, self.widths[i])
            v = velocity(i, x) if faces else (velocity(i, x) + velocity(i, after)) / 2
            return np.maximum(v, 0) * m(x) + np.minimum(v, 0) * m(after)

        return flux

    def advection(self, how, t, m, held):
        """Through the face after ``x``, at the time ``t`` of the step's start; ``held`` is the density then."""

        def u(x):
            return _value(t, x)

        if how == "centered":
            v = self.at_nodes(u)
            return lambda i, x: sum(v(i, y) * m(y) for y in (x, _moved(x, i, self.widths[i]))) / 2
        if how == "of a node's velocity":
            return self.donor(self.at_nodes(u), m)
        if how == "a function":
            return self.donor(lambda i, x: _velocity(i, t, x, held(x)), m)
        if how == "velocity":
            return self.donor(lambda i, x: _velocity(i, t, x), m, faces=True)
        slope = lambda i, x: -(u(_moved(x, i, self.widths[i])) - u(x)) / self.widths[i] / LAM  # noqa: E731
        return self.donor(slope, m, faces=True)


def _plus(*fluxes):
    return lambda i, x: sum(flux(i, x) for flux in fluxes)


def _conditions(walls, d, unit=1.0, density=_density, through=_through_a_face):
    """The shared conditions, and the solver's own if it has some."""
    kinds = WALLS[walls]
    if walls == "periodic":
        return None, {}
    if walls == "no flux":
        return no_flux_bc(dimension=d), {}
    if walls == "exit":  # The number is the value function's, not the density's.
        return dirichlet_bc(dimension=d, value=0.7), {}
    if walls == "an exit beside walls":
        way_out = BCSegment(name="exit", boundary="x_max", bc_type=VALUE, value=0.7)
        return BoundaryConditions(dimension=d, segments=[way_out], default_bc=FLAT), {}

    def a_density(t, x):
        return unit * density(t, x)

    def a_flux(i, k):
        return lambda t, x: unit * through(i, k)(t, x)

    if walls == "density":
        own = dirichlet_bc(dimension=d, value=a_density)
    elif walls == "flux":
        own = flux_bc(dimension=d, value=lambda t, x: unit * _through(t, x))
    elif walls == "an exit at a rate":
        own = robin_bc(0.0, *_robin(walls, 0)[0], dimension=d)
    else:
        # In 1-D no segment names the wall that holds a density. At a corner, a segment would go before it.
        segments, rest = [], {"default_bc": VALUE, "default_value": a_density} if d == 1 else {}
        for i in range(d):
            for k, kind in enumerate(kinds[i]):
                if kind == VALUE and rest:
                    continue
                face = f"{'xyz'[i]}_{('min', 'max')[k]}"
                given = {
                    VALUE: {"bc_type": VALUE, "value": a_density},
                    FLUX: {"bc_type": FLUX, "value": a_flux(i, k)},
                    FLAT: {"bc_type": FLAT},
                    CAPPED: {"bc_type": VALUE, "value": 0.0, "flux_capacity": unit * CAP},
                    ROBIN: {"bc_type": ROBIN, "value": lambda t, x, g=_robin(walls, k)[1]: unit * g(t, x)}
                    | dict(zip(("alpha", "beta"), _robin(walls, k)[0], strict=True)),
                }[kind]
                segments.append(BCSegment(name="exit" if kind == CAPPED else face, boundary=face, **given))
        own = BoundaryConditions(dimension=d, segments=segments, **rest)
    return no_flux_bc(dimension=d), {"boundary_conditions": own}


def _problem(shape, shared=None, *, final=1.0, steps=2, volatility=0.3, cost=None, **kind):
    """On a grid that is periodic on every axis if it has no conditions."""
    d = len(shape)
    box = {"boundary_conditions": shared} if shared is not None else {"periodic_dims": tuple(range(d))}
    hamiltonian = SeparableHamiltonian(QuadraticControlCost(control_cost=LAM) if cost is None else cost)
    return MFGProblem(
        model=Model(hamiltonian=hamiltonian, volatility=volatility, **kind),
        domain=TensorProductGrid(bounds=list(BOX[:d]), Nx_points=list(shape), **box),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=final),
        Nt=steps,
    )


def _one(components):
    """In 1-D a velocity has no axis of components."""
    return components[0] if len(components) == 1 else np.stack(components)


#: How each volatility is handed over. A tensor is stepped explicitly, and so is a diagonal one beside a drift that is a
#: function.
TENSORS = ("a tensor", "a tensor for each node", "a diagonal for each node", "a tensor, a function of m")


def _reads(sigma, t, x, m):
    """``Sigma``, as rows, that it gives at the time ``t`` of the step's start."""
    d = len(x)
    if sigma == "a number":
        return np.diag([0.3] * d)
    if sigma == "a diagonal":
        return np.diag((0.3, 0.5, 0.4)[:d])
    t, m = (t if "function" in sigma or "each level" in sigma else 0.0), m if "of m" in sigma else 0.0
    if sigma == "a tensor":
        return _matrix(t, [np.array(low + 0.2) for low in START[:d]], m)
    if "tensor" in sigma or sigma == "a diagonal for each node":
        return _matrix(t, x, m, across=0.12 * ("tensor" in sigma))
    s = 0.3 + 0.2 * t if sigma == "a function of t" else _sigma(t, x, m)
    return [[(i == j) * s for j in range(d)] for i in range(d)]


def _handed(sigma, nodes, levels, unit):
    """The keywords that hand it over."""

    def rows(t, x, m):
        return np.stack([np.stack(np.broadcast_arrays(*row), axis=-1) for row in _reads(sigma, t, x, m)], axis=-2)

    if sigma == "a number":
        return {"volatility": 0.3}
    if sigma == "a function of m":
        return {"volatility": lambda t, x, m: _sigma(t, x, m / unit)}
    if sigma == "a function":
        return {"volatility": lambda t, x: _sigma(t, x, 0.0)}
    if sigma == "a function of t":
        return {"volatility": lambda t: 0.3 + 0.2 * t}
    if sigma == "a tensor, a function of m":
        return {"volatility": lambda t, x, m: rows(t, x, m / unit), "volatility_kind": "tensor"}
    if sigma == "a field for each level":
        return {"volatility": np.stack([_sigma(t, nodes, 0.0) for t in levels]), "volatility_kind": "field"}
    if sigma == "a field":
        return {"volatility": _sigma(0.0, nodes, 0.0), "volatility_kind": "field"}
    return {"volatility": rows(0.0, nodes, 0.0), "volatility_kind": "tensor"}


def _drift(how, nodes, levels, unit):
    if how == "a function":
        return {"drift_field": lambda t, x, m: _one([_velocity(i, t, x, m / unit) for i in range(len(x))])}
    if how == "velocity":
        # The last entry of an axis is past its last face. On a wall it is not read.
        return {"drift_field": np.stack([_one([_velocity(i, t, nodes) for i in range(len(nodes))]) for t in levels])}
    return {"potential_field": np.stack([_value(t, nodes) for t in levels])}


def _solve(walls, d, how="upwind", *, sigma="a function of m", whose="solve", unit=1.0, steps=5, final=0.2, **options):
    """The solver, the density at every time level, and the exact one."""
    shape = (6, 5, 4) if d == 3 else (9, 7)[:d]
    dt, nodes, levels = final / steps, _nodes(shape), [k * final / steps for k in range(steps + 1)]
    scheme = _Scheme(walls, [side / (n - 1) for side, n in zip(LENGTH, shape, strict=False)])
    explicit = sigma in TENSORS or (sigma == "a diagonal" and how == "a function")
    split = how == "a function" and not explicit
    advection = "of a node's velocity" if explicit and how == "upwind" else how

    def leaves_freely(t, x):
        """On a capped exit, where and when less than the cap leaves: there m = 0."""
        when = np.cos(_angle(0, x) + 30 * t) > 0 if d > 1 else round(t / dt) % 2 == 1
        return scheme.on([CAPPED], x) & when

    def chosen(t, x):
        if walls == "exit":
            zero = np.prod([np.sin(_angle(i, x) / 2) for i in range(d)], axis=0)
        else:
            zero = np.cos(_angle(0, x) / 4) if walls == "an exit beside walls" else 1.0
        return unit * _density(t, x) * np.where(leaves_freely(t, x), 0.0, zero)

    def diffusion(t, m, held):
        def spread(i, j, x):
            s = _reads(sigma, t, x, held(x) / unit)
            return sum(s[i][k] * s[j][k] for k in range(d)) / 2 * m(x)

        return scheme.spread(spread)

    def exact(t, x):
        """A step that is split takes ``m`` to ``chosen`` by its implicit diffusion, then moves it explicitly."""
        if not split:
            return chosen(t, x)

        def m(y):
            return chosen(t, y)

        return m(x) + dt * scheme.outflow(diffusion(t, m, m), x)

    def leaves(t, m):
        def q(i, k, x):
            if WALLS[walls][i][k] == CAPPED:
                return unit * CAP * np.where(leaves_freely(t, x), 0.5, 1.0)
            if WALLS[walls][i][k] == ROBIN:
                (alpha, beta), g = _robin(walls, k)
                spread = sum(s**2 for s in _reads(sigma, t - dt, x, m(x) / unit)[i]) / 2
                return spread / beta * (alpha * m(x) - unit * g(t, x))
            return unit * (_through if walls == "flux" else _through_a_face(i, k))(t, x)

        return q

    def source(t, x):
        s = t - dt

        def before(y):
            return exact(s, y)

        def between(y):
            return chosen(s, y)

        def after(y):
            return chosen(t, y)

        if split:
            moved = scheme.advection(how, s, between, lambda y: before(y) / unit)
            return (exact(t, x) - between(x)) / dt + scheme.outflow(moved, x)
        m = before if explicit else after
        spread, moved = diffusion(s, m, m), scheme.advection(advection, s, m, lambda y: before(y) / unit)
        balance = scheme.outflow(lambda i, y: spread(i, y) + moved(i, y), x, leaves(t, m))
        # A node that holds a density does not read the source.
        return (after(x) - before(x)) / dt + balance + unit * scheme.on([VALUE], x)

    volatility, drift = _handed(sigma, nodes, levels, unit), _drift(how, nodes, levels, unit)
    of_problem, of_solve = ({"volatility": 9.0}, volatility) if whose == "solve" else (volatility, {})
    shared, own = _conditions(walls, d, unit)
    # A velocity is moved with as it is, under a cost from which none is formed from the value function.
    cost = L1ControlCost(control_cost=1.0) if "potential_field" not in drift else None
    problem = _problem(shape, shared, final=final, steps=steps, cost=cost, **of_problem)
    options |= {"advection_scheme": "divergence_centered"} if how == "centered" else {}
    solver = FPFDMSolver(problem, **own, **options)
    densities = np.stack([exact(t, nodes) for t in levels])
    # The caller's initial density is kept, where a wall holds another one too.
    densities[0] += unit * scheme.on([VALUE], nodes)
    solved = solver.solve_fp_system(densities[0], source_term=source, **drift, **of_solve)
    return solver, np.asarray(solved), densities


#: On a wall that is capped in 1-D the cap is reached in every other step, and in 2-D on a part of the wall that moves.
CASES = [(walls, d) for walls in WALLS for d in (1, 2, 3) if ("capped" not in walls) or (d == 1) == ("flux" in walls)]
CASES = [case for case in CASES if case[0] != "Robin"]  # Its g is not 0, which a sigma that reads m does not go with.


def _sweeps(A, b, x0):
    """The solution, but for the nodes whose density a row gives: a wall's, and the repeated end of a periodic axis. It
    writes into its start."""
    lower, upper = sparse.tril(A, format="csr"), sparse.triu(A, 1, format="csr")
    x = x0
    for _ in range(200):
        x[:] = spsolve_triangular(lower, b - upper @ x)
    return x + ((np.diff(A.indptr) == 1) | (A.diagonal() == 1.0))


@pytest.mark.parametrize(
    ("walls", "d", "how"),
    [
        (walls, d, how)
        for walls, d in CASES
        for how in ("upwind", "centered", "velocity")
        if how != "centered" or "capped" not in walls
    ]
    + [(walls, d, "upwind, by sweeps") for walls, d in CASES if d < 3]
    + [(walls, d, "a function, by sweeps") for walls in ("no flux", "periodic") for d in (1, 2)],
)
def test_the_density_is_reproduced(walls, d, how):
    how, by, _ = how.partition(", by sweeps")
    _, solved, exact = _solve(walls, d, how, linear_solve=_sweeps if by else None)
    np.testing.assert_allclose(solved, exact, rtol=0, atol=1e-9)


SCALARS = ["a number", "a function", "a function of t", "a field", "a field for each level"]


@pytest.mark.parametrize("walls", ["a density, a flux", "Robin"])
@pytest.mark.parametrize("whose", ["problem", "solve"])
@pytest.mark.parametrize(
    ("d", "sigma", "how"),
    [(d, sigma, "upwind") for d in (1, 2) for sigma in SCALARS]
    + [(2, "a diagonal", how) for how in ("upwind", "centered", "velocity")]
    + [(3, "a diagonal", "upwind")],
)
def test_sigma_is_read_as_it_is_declared(d, sigma, how, whose, walls):
    _, solved, exact = _solve(walls, d, how, sigma=sigma, whose=whose)
    np.testing.assert_allclose(solved, exact, rtol=0, atol=1e-9)


@pytest.mark.parametrize("sigma", ["a number", "a field", "a function of m"])
@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("walls", ["no flux", "periodic"])
def test_a_drift_that_is_a_function_is_read_at_the_density_it_moves(walls, d, sigma):
    _, solved, exact = _solve(walls, d, "a function", sigma=sigma, steps=2)
    np.testing.assert_allclose(solved, exact, rtol=0, atol=1e-9)


TENSOR_CASES = [("periodic", "upwind", sigma) for sigma in TENSORS]
TENSOR_CASES += [("no flux", how, "a diagonal for each node") for how in ("upwind", "a function")]
TENSOR_CASES += [(walls, "a function", "a diagonal") for walls in ("no flux", "periodic")]
TENSOR_CASES += [("periodic", "a function", "a tensor, a function of m")]


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize(("walls", "how", "sigma"), TENSOR_CASES)
def test_a_tensor_is_stepped_from_the_density_before(walls, how, sigma, d):
    """With steps near the longest that is taken, so a limit that is too short refuses them."""
    _, solved, exact = _solve(walls, d, how, sigma=sigma, steps={2: 6, 3: 4}[d])
    np.testing.assert_allclose(solved, exact, rtol=0, atol=1e-9)


@pytest.mark.parametrize("unit", [1e-9, 1e9])
@pytest.mark.parametrize(
    ("walls", "d", "how", "sigma"),
    [
        ("a density, a flux", 2, "upwind", "a function of m"),
        ("a density, a flux", 2, "centered", "a function of m"),
        ("a capped exit", 2, "upwind", "a function of m"),
        ("no flux", 2, "a function", "a function of m"),
        ("periodic", 2, "upwind", "a tensor, a function of m"),
    ],
)
def test_the_unit_of_m_is_the_callers(walls, d, how, sigma, unit):
    _, solved, exact = _solve(walls, d, how, sigma=sigma, unit=unit, steps=20 if "tensor" in sigma else 5)
    np.testing.assert_allclose(solved / unit, exact / unit, rtol=0, atol=1e-9)


def _slope(f, i, x, width=1e-3):
    return (f(_moved(x, i, width)) - f(_moved(x, i, -width))) / (2 * width)


@pytest.mark.parametrize(
    ("walls", "d", "how", "sigma", "order"),
    [("a density, a flux", 1, "centered", "a function of m", 2)]
    + [("a density, a flux", d, "upwind", "a function of m", 1) for d in (1, 2)]
    + [("periodic", d, "a function", "a function of m", 1) for d in (1, 2)]
    + [("periodic", 2, "upwind", "a tensor, a function of m", 1)],
)
def test_the_error_falls_at_the_schemes_order(walls, d, how, sigma, order):
    """Here the source is the equation's, and not the scheme's: the exact flux is differentiated numerically."""

    def through(i, t, x):
        """``J_i``."""

        def spread(j):
            def product(y):
                s = _reads(sigma, t, y, _density(t, y))
                return sum(s[i][k] * s[j][k] for k in range(d)) / 2 * _density(t, y)

            return product

        m = _density(t, x)
        drift = _velocity(i, t, x, m) if how == "a function" else -_slope(lambda y: _value(t, y), i, x) / LAM
        return drift * m - sum(_slope(spread(j), j, x) for j in range(d))

    def source(t, x):
        rate = (_density(t + 1e-3, x) - _density(t - 1e-3, x)) / 2e-3
        return rate + sum(_slope(lambda y, i=i: through(i, t, y), i, x) for i in range(d))

    def leaves(i, k):
        return lambda t, x: (-1) ** (1 - k) * through(i, t, x)

    errors, final = [], 0.05
    for cells in (64, 128) if d == 1 else (16, 32):
        shape, steps = (cells + 1,) * d, 10 * (cells // (64 if d == 1 else 16)) ** 2
        nodes, levels = _nodes(shape), [k * final / steps for k in range(steps + 1)]
        shared, own = _conditions(walls, d, through=leaves)
        problem = _problem(shape, shared, final=final, steps=steps, **_handed(sigma, nodes, levels, 1.0))
        scheme = {"advection_scheme": "divergence_centered"} if how == "centered" else {}
        solved = FPFDMSolver(problem, **own, **scheme).solve_fp_system(
            _density(0.0, nodes), source_term=source, **_drift(how, nodes, levels, 1.0)
        )
        errors.append(np.abs(solved[-1] - _density(final, nodes)).max())
    assert np.log2(errors[0] / errors[1]) > order - 0.2, errors


@pytest.mark.parametrize("d", [2, 3])
def test_a_tensor_keeps_the_mass_between_walls_that_let_nothing_through(d):
    """Beside a wall the density of a tensor that couples the axes is not compared (#2680)."""
    shape = (9, 7, 6)[:d]
    problem = _problem(shape, no_flux_bc(dimension=d), final=0.2, steps=20)
    nodes, levels = _nodes(shape), np.linspace(0, 0.2, 21)
    volatility = _handed("a tensor, a function of m", nodes, levels, 1.0)
    solved = FPFDMSolver(problem).solve_fp_system(
        _density(0.0, nodes), **_drift("a function", nodes, levels, 1.0), **volatility
    )
    mass = np.sum(solved * problem.geometry.measure_weights(), axis=tuple(range(1, d + 1)))
    np.testing.assert_allclose(mass, mass[0], rtol=1e-13)
    assert np.abs(solved[-1] - solved[0]).max() > 0.1


@pytest.mark.parametrize("walls", ["a capped exit, a flux", "a capped exit"])
def test_a_solve_records_what_leaves_through_a_capped_exit(walls):
    d, steps, final = (1, 5, 0.2) if "flux" in walls else (2, 5, 0.2)
    solver, solved, _ = _solve(walls, d, steps=steps, final=final)
    held = solved[1:, -1] if d == 1 else solved[1:, :, -1]
    rate = CAP * np.where(held > 0, 1.0, 0.5)
    along = np.array([1.0]) if d == 1 else np.array([0.5] + [1.0] * 7 + [0.5]) * LENGTH[0] / 8
    leaves = final / steps * (rate.reshape(steps, -1) @ along)
    np.testing.assert_allclose(np.diff(solver._boundary_outflow["exit"]), leaves, rtol=0, atol=1e-10)
    assert 0 < np.count_nonzero(held) < held.size


def test_each_exit_has_its_own_record():
    """A free exit beside a capped one, whose cap binds: together they hold the mass that has left."""
    solver = FPFDMSolver(
        _problem((9,), no_flux_bc(dimension=1), final=0.2),
        boundary_conditions=_segments(1, x_min={"bc_type": VALUE, "value": 0.0}, x_max=_capped()),
    )
    solved = solver.solve_fp_system(np.ones(9), potential_field=_steep(1.0))
    record = solver._boundary_outflow
    np.testing.assert_allclose(record["x_max"], CAP * np.array([0.0, 0.1, 0.2]), rtol=1e-12)
    np.testing.assert_allclose(solved @ solver.problem.geometry.measure_weights() + sum(record.values()), LENGTH[0])


@pytest.mark.parametrize("level", [0.0, 1e-20])
def test_a_flux_fills_an_empty_box(level):
    """The step's rounding makes some of the empty nodes negative, and is no reason to refuse it."""
    problem = _problem((41, 41), no_flux_bc(dimension=2), final=0.2, steps=2, volatility=0.05)
    solver = FPFDMSolver(problem, boundary_conditions=flux_bc(dimension=2, value=-1.0))
    away = 2.0 * _nodes((41, 41))[0]
    solved = solver.solve_fp_system(np.full((41, 41), level), potential_field=np.stack([away] * 3))
    mass = np.sum(solved * problem.geometry.measure_weights(), axis=(1, 2))
    np.testing.assert_allclose(mass, [0, 0.2 * (LENGTH[0] + LENGTH[1]), 0.4 * (LENGTH[0] + LENGTH[1])], atol=1e-12)
    assert solved.min() >= 0


@pytest.mark.parametrize("walls", ["density", "exit", "a density, a flux", "a capped exit", "no flux"])
def test_a_solver_says_which_nodes_hold_a_density(walls):
    shape, scheme = (9, 7), _Scheme(walls, (1.0, 1.0))
    shared, own = _conditions(walls, 2)
    solver = FPFDMSolver(_problem(shape, shared), **own)
    nodes, held = _nodes(shape), solver.prescribed_density(1)
    there = np.flatnonzero(scheme.on([VALUE], nodes))
    if there.size == 0:
        assert held is None
        return
    np.testing.assert_array_equal(np.sort(held[0]), there)
    value = 0.0 * nodes[0] if walls == "exit" else _density(0.5, nodes)
    np.testing.assert_allclose(held[1], value.ravel()[held[0]], rtol=1e-14)


@pytest.mark.parametrize("how", ["upwind", "centered"])
@pytest.mark.parametrize("walls", ["no flux", "periodic"])
def test_the_advection_operator_is_the_solves(walls, how):
    """The rows of the walls are left empty."""
    shape = (9, 7)
    shared, _ = _conditions(walls, 2)
    solver = FPFDMSolver(_problem(shape, shared), advection_scheme=f"divergence_{'upwind' if how == 'upwind' else how}")
    x = _nodes(shape)
    scheme = _Scheme(walls, [side / (n - 1) for side, n in zip(LENGTH, shape, strict=False)])
    outflow = scheme.outflow(scheme.advection(how, 0.0, lambda y: _density(0.0, y), None), x)
    applied = solver.build_advection_operator(_value(0.0, x)) @ _density(0.0, x).ravel()
    np.testing.assert_allclose(applied.reshape(shape), np.where(scheme.on([FLAT], x), 0.0, outflow), atol=1e-12)


def test_a_volatility_that_grows_with_the_density_gives_barenblatts_solution():
    """The time step is far above dx^2 / sigma^2, where a step that reads sigma at the density it starts from is
    unstable: it returns a wrong density of the right mass, at an L1 distance of 0.4 from the exact one (#3252)."""
    start, end = 0.25, 0.42

    def barenblatt(x, r):
        """The solution of mass 1 of m_t = (c^2/2) (m^3)_xx, where r^4 grows at the rate 24 c^2 / pi^2."""
        return 2.0 / (np.pi * r) * np.sqrt(np.maximum(1.0 - (x - 0.5) ** 2 / r**2, 0.0))

    c = np.pi * np.sqrt((end**4 - start**4) / 24.0)
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[51], boundary_conditions=no_flux_bc(dimension=1))
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0)), volatility=lambda t, x, m: c * m),
        domain=grid,
        conditions=Conditions(m_initial=lambda x: barenblatt(x[0], start), u_terminal=lambda x: 0.0 * x[0], T=1.0),
        Nt=25,
    )
    x = np.linspace(0.0, 1.0, 51)
    at_end = FPFDMSolver(problem).solve_fp_system(barenblatt(x, start))[-1]
    assert np.abs(at_end - barenblatt(x, end)).sum() / 50 < 0.05


def _the_start(A, b, x0):
    return x0


def _bump(shape, height=1.0):
    return 0.2 + height * np.exp(-20 * sum((x - np.mean(x)) ** 2 for x in _nodes(shape)))


def test_a_step_that_does_not_reach_its_density_is_an_error_unless_it_is_asked_to_be_recorded():
    """No density solves the first: sigma is large where m is above 1, and there m falls below it. The second has a linear
    solve that solves nothing."""
    for shape in ((9,), (9, 7)):
        solver = FPFDMSolver(_problem(shape, no_flux_bc(dimension=len(shape)), final=0.1, steps=1))
        jumps = {"volatility": lambda t, x, m: np.where(m > 1.0, 3.0, 0.01)}
        with pytest.raises(ConvergenceError, match="t_idx=1"):
            solver.solve_fp_system(_bump(shape), **jumps)
        solver.on_inner_failure = "record"
        solved = solver.solve_fp_system(_bump(shape), **jumps)
        assert np.all(np.isfinite(solved))
        assert [failure.t_idx for failure in solver.inner_solve_failures()] == [1]
    solver = _own(None, linear_solve=_the_start)
    solver.on_inner_failure = "record"
    solver.solve_fp_system(_bump((9,)))
    assert [failure.t_idx for failure in solver.inner_solve_failures()] == [1, 2]


BESIDE = np.array([[0.0, 0.1], [0.1, 0.0]])
BACKWARD = {
    # sigma(m) where sigma^2 m falls as m grows, and one that reads m and where it does not
    "field": (lambda m: 0.1 / m, lambda m: 0.1 * m),
    "tensor": (lambda m: 0.1 * np.eye(2) / _entries(m), lambda m: 0.1 * np.eye(2) * _entries(m)),
    # in the direction (1, -1) alone, where neither diagonal entry falls
    "tensor, beside its diagonal": (
        lambda m: 0.3 * np.eye(2) + BESIDE * _entries(m) ** 3,
        lambda m: 0.3 * np.eye(2) + BESIDE * np.sqrt(_entries(m)),
    ),
}


def _entries(m):
    return np.asarray(m, dtype=float)[..., None, None]


@pytest.mark.filterwarnings("default")
@pytest.mark.parametrize("name", BACKWARD)
def test_a_backward_diffusion_is_said_once(name):
    def said(sigma):
        solver = FPFDMSolver(_problem((9, 7), no_flux_bc(dimension=2), final=0.01, steps=2))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(2):
                solver.solve_fp_system(
                    _bump((9, 7)), volatility=lambda t, x, m: sigma(m), volatility_kind=name.split(",")[0]
                )
        return sum("backward diffusion" in str(w.message) for w in caught)

    falls, does_not = BACKWARD[name]
    assert said(falls) == 1
    assert said(does_not) == 0


def _segments(d, **faces):
    """No flux, but on these faces."""
    segments = [BCSegment(name=face, boundary=face, **given) for face, given in faces.items()]
    return BoundaryConditions(dimension=d, segments=segments, default_bc=FLAT)


def _capped(cap=CAP, value=0.0):
    return {"bc_type": VALUE, "value": value, "flux_capacity": cap}


SHAPE = (9, 7, 6)


def _own(conditions, d=1, cost=None, **options):
    problem = _problem(SHAPE[:d], no_flux_bc(dimension=d), cost=cost)
    return FPFDMSolver(problem, boundary_conditions=conditions, **options)


def _shared(conditions, d=1, **setting):
    return FPFDMSolver(_problem(SHAPE[:d], conditions, **setting))


def _graded():
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0)],
        Nx_points=[5],
        spacing_type="custom",
        custom_coordinates=[np.array([0.0, 0.1, 0.3, 0.6, 1.0])],
        boundary_conditions=no_flux_bc(dimension=1),
    )
    return FPFDMSolver(
        MFGProblem(
            model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0)), volatility=0.3),
            domain=grid,
            conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=1.0),
            Nt=2,
        )
    )


def _channel(d=2):
    """With walls across its last axis alone."""
    walls = _segments(d, **{f"{'xyz'[d - 1]}_{end}": {"bc_type": FLAT} for end in ("min", "max")})
    around = {"periodic_dims": tuple(range(d - 1)), "boundary_conditions": walls}
    grid = TensorProductGrid(bounds=list(BOX[:d]), Nx_points=list(SHAPE[:d]), **around)
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0)), volatility=0.3),
        domain=grid,
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=1.0),
        Nt=2,
    )
    return FPFDMSolver(problem)


REFUSED_AT_CONSTRUCTION = {
    "steps that differ": (_graded, ValueError, "TensorProductGrid"),
    "a grid periodic along one axis": (_channel, NotImplementedError, "periodic"),
    "a grid periodic along two axes of three": (lambda: _channel(3), NotImplementedError, "periodic"),
    "a scheme": (lambda: _own(None, advection_scheme="gradient_upwind"), ValueError, "gradient_upwind"),
    "a flux that is shared": (lambda: _shared(flux_bc(dimension=1, value=0.1)), ValueError, "FLUX|flux_bc"),
    "a slope that is shared": (lambda: _shared(neumann_bc(dimension=1, value=0.5)), NotImplementedError, "NEUMANN"),
    "a slope": (lambda: _own(neumann_bc(dimension=1)), NotImplementedError, "NEUMANN"),
    "Robin with no flux in it": (lambda: _own(robin_bc(0.0, 1.0, 0.0, dimension=1)), NotImplementedError, "beta"),
    "a cap that is shared": (
        lambda: _shared(_segments(1, x_max=_capped())),
        NotImplementedError,
        "flux_capacity",
    ),
    "a cap on a wall": (
        lambda: _own(_segments(1, x_max={"bc_type": FLAT, "flux_capacity": CAP})),
        NotImplementedError,
        "flux_capacity",
    ),
    "a cap on a density": (lambda: _own(_segments(1, x_max=_capped(value=0.5))), NotImplementedError, "flux_capacity"),
    "a cap below 0": (lambda: _own(_segments(1, x_max=_capped(-1.0))), ValueError, "flux_capacity"),
    "a cap of infinity": (lambda: _own(_segments(1, x_max=_capped(np.inf))), ValueError, "flux_capacity"),
    "a cap under the centered scheme": (
        lambda: _own(_segments(1, x_max=_capped()), advection_scheme="divergence_centered"),
        NotImplementedError,
        "flux_capacity",
    ),
}


@pytest.mark.parametrize("case", REFUSED_AT_CONSTRUCTION)
def test_a_solver_that_would_solve_another_problem_is_refused(case):
    build, error, name = REFUSED_AT_CONSTRUCTION[case]
    with pytest.raises(error, match=name):
        build()


def _run(solver=None, d=1, start=None, **given):
    """A solve from a density of 1, with no drift if it is given none."""
    solver = _own(None, d) if solver is None else solver
    return solver.solve_fp_system(np.ones(SHAPE[:d]) if start is None else start, **given)


def _wind(t, x, m):
    return 0.1 + 0.0 * m


def _steep(slope, shape=(9,)):
    """A value function that falls along x."""
    return np.stack([-slope * LAM * _nodes(shape)[0]] * 3)


def _growing_tensor(t, x, m):
    """It is COUPLED's at the density 1 of `_run`, where ``A + m dA/dm`` has a negative eigenvalue."""
    beside = 0.1 * np.asarray(m, dtype=float)[..., None] ** 3
    return np.stack(
        [np.concatenate([0 * beside + 0.3, beside], -1), np.concatenate([beside, 0 * beside + 0.3], -1)], -2
    )


def _growing_tensor_in_3d(t, x, m):
    at_1 = np.array([[0.22, 0.2, -0.2], [0.2, 0.22, -0.2], [-0.2, -0.2, 0.22]])
    return at_1 * np.asarray(m, dtype=float)[..., None, None] ** 3


COUPLED = {"volatility": np.array([[0.3, 0.1], [0.1, 0.3]]), "volatility_kind": "tensor"}
MOVING = np.ones((3, 2, 9, 7))


def _two_populations(fp):
    problems = [fp.problem] * 2
    return MultiPopulationIterator(MultiPopulationProblem(problems), [HJBFDMSolver(p) for p in problems], [fp, fp])


def _of_a_wall_at_1(A, b, x0):
    """The other rows hold for a density of 1 at the exit, where the exit's own row gives 0."""
    return spsolve(A, b + (np.diff(A.indptr) == 1) * A.diagonal())


REFUSED_BY_THE_SOLVE = {
    "a linear solve that is 1e-9 off": (
        lambda: _run(_own(None, linear_solve=lambda A, b, x0: (1 + 1e-9) * spsolve(A, b))),
        ConvergenceError,
        "linear_solve",
    ),
    "one solver with a linear solve for two populations": (
        lambda: _two_populations(_own(None, linear_solve=_the_start)).solve(max_iterations=1),
        ValueError,
        "FP solver",
    ),
    "a linear solve that returns its start, beside a drift that is a function": (
        lambda: _run(_own(None, linear_solve=_the_start), start=_bump((9,)), drift_field=_wind),
        ConvergenceError,
        "linear_solve",
    ),
    "a linear solve for another density at the exit": (
        lambda: _run(_own(_segments(1, x_max={"bc_type": VALUE, "value": 0.0}), linear_solve=_of_a_wall_at_1)),
        ConvergenceError,
        "linear_solve",
    ),
    "a value function under a cost that gives it no drift": (
        lambda: _run(_own(None, cost=L1ControlCost(control_cost=1.0)), potential_field=_steep(0.1)),
        NotImplementedError,
        "L1ControlCost",
    ),
    "a function of another size": (lambda: _run(volatility=lambda t, x, m: np.ones(4)), ValueError, "volatility"),
    **{
        name: (partial(_run, **given), ValueError, token)
        for name, given, token in (
            ("a value function that ends early", {"potential_field": np.ones((2, 9))}, "potential_field"),
            ("a value function that goes on", {"potential_field": np.ones((4, 9))}, "potential_field"),
            ("a value function on other nodes", {"potential_field": np.ones((3, 10))}, "potential_field"),
            ("a velocity that ends early", {"drift_field": np.ones((2, 9))}, "drift_field"),
            ("a velocity that goes on", {"drift_field": np.ones((4, 8))}, "drift_field"),
            ("a velocity on more nodes", {"drift_field": np.ones((3, 10))}, "drift_field"),
            ("a velocity without its components", {"d": 2, "drift_field": np.ones((3, 9, 7))}, "drift_field"),
            ("a velocity with one component more", {"d": 2, "drift_field": np.ones((3, 3, 9, 7))}, "drift_field"),
            ("a function that gives one component of two", {"d": 2, "drift_field": _wind}, "drift callable"),
            ("an initial density on one axis of two", {"d": 2, "start": np.ones(7)}, "M_initial"),
        )
    },
    "two drifts": (lambda: _run(drift_field=_wind, potential_field=_steep(0.1)), ValueError, "potential_field"),
    "an initial density below 0": (lambda: _run(start=np.linspace(-0.1, 1.0, 9)), ValueError, "m_initial"),
    "a velocity under the centered scheme": (
        lambda: _run(_own(None, advection_scheme="divergence_centered"), drift_field=np.ones((3, 9))),
        NotImplementedError,
        "velocity_field",
    ),
    "a velocity beside a tensor": (lambda: _run(d=2, drift_field=MOVING, **COUPLED), NotImplementedError, "velocity"),
    "a tensor in 1-D": (
        lambda: _run(volatility=np.eye(1), volatility_kind="tensor"),
        NotImplementedError,
        "[vV]olatility",
    ),
    "a tensor of another size": (
        lambda: _run(d=2, volatility=np.eye(3), volatility_kind="tensor"),
        ValueError,
        "volatility",
    ),
    "a matrix that is not semidefinite": (
        lambda: _run(d=2, volatility=np.diag([0.3, -0.3]), volatility_kind="tensor"),
        ValueError,
        "volatility",
    ),
    "a function with such a matrix": (
        lambda: _run(
            _shared(no_flux_bc(dimension=2), 2, final=0.01),
            d=2,
            volatility=lambda t, x, m: np.diag([0.3, -0.3 if abs(x[1] - np.mean(BOX[1])) < 0.01 else 0.3]),  # midway
            volatility_kind="tensor",
        ),
        ValueError,
        "semi-?definite|eigenvalue",
    ),
    # Each is 2 to 5% longer than the longest step, and inside a limit that lacks one of its terms.
    "a step past the tensor's limit": (
        lambda: _run(_shared(no_flux_bc(dimension=2), 2, final=0.21), d=2, **COUPLED),
        ValueError,
        "past the step's limit",
    ),
    "a step past the tensor's limit in 3-D": (
        lambda: _run(
            _shared(no_flux_bc(dimension=3), 3, final=0.046),
            d=3,
            volatility=0.05 * np.eye(3) + 0.3,
            volatility_kind="tensor",
        ),
        ValueError,
        "past the step's limit",
    ),
    "a step past the limit of a weakly correlated tensor in 3-D": (
        lambda: _run(
            _shared(no_flux_bc(dimension=3), 3, final=0.189),
            d=3,
            volatility=0.25 * np.eye(3) + 0.05,
            volatility_kind="tensor",
        ),
        ValueError,
        "past the step's limit",
    ),
    "a step past the limit of a 3-D tensor with negative entries that grow with m": (
        lambda: _run(
            _shared(no_flux_bc(dimension=3), 3, final=0.0156),
            d=3,
            volatility=_growing_tensor_in_3d,
            volatility_kind="tensor",
        ),
        ValueError,
        "past the step's limit",
    ),
    "a step past the limit of the drift beside a tensor": (
        lambda: _run(
            _shared(no_flux_bc(dimension=2), 2, final=0.01), d=2, potential_field=_steep(13.4, (9, 7)), **COUPLED
        ),
        ValueError,
        "past the step's limit",
    ),
    "a step past the limit of a tensor that grows with m": (
        lambda: _run(
            _shared(no_flux_bc(dimension=2), 2, final=0.106), d=2, volatility=_growing_tensor, volatility_kind="tensor"
        ),
        ValueError,
        "past the step's limit",
    ),
    "a step past the limit of a tensor that grows with m on a periodic grid": (
        lambda: _run(_shared(None, 2, final=0.106), d=2, volatility=_growing_tensor, volatility_kind="tensor"),
        ValueError,
        "past the step's limit",
    ),
    "the centered scheme beside a drift that is a function": (
        lambda: _run(_own(None, advection_scheme="divergence_centered"), drift_field=_wind),
        NotImplementedError,
        "divergence_centered",
    ),
    "the centered scheme beside a tensor": (
        lambda: _run(
            FPFDMSolver(
                _problem(SHAPE[:2], no_flux_bc(dimension=2), final=0.01), advection_scheme="divergence_centered"
            ),
            d=2,
            potential_field=_steep(0.1, (9, 7)),
            **COUPLED,
        ),
        NotImplementedError,
        "divergence_centered",
    ),
    "a flux beside a drift that is a function": (
        lambda: _run(_own(flux_bc(dimension=1, value=0.1)), drift_field=_wind),
        NotImplementedError,
        "FLUX",
    ),
    "a flux beside a tensor": (
        lambda: _run(_own(flux_bc(dimension=2, value=0.1), 2), d=2, **COUPLED),
        NotImplementedError,
        "FLUX",
    ),
    "an exit at a rate beside a drift that is a function": (
        lambda: _run(_own(robin_bc(0.0, dimension=1)), drift_field=_wind),
        NotImplementedError,
        "ROBIN",
    ),
    "the datum of a Robin wall beside a volatility that reads m": (
        lambda: _run(_own(robin_bc(0.1, dimension=1)), volatility=lambda m: 0.3 + 0.1 * m),
        NotImplementedError,
        "ROBIN",
    ),
    "a cap beside a drift that is a function": (
        lambda: _run(_own(_segments(1, x_max=_capped())), drift_field=_wind),
        NotImplementedError,
        "flux_capacity",
    ),
    "a cap beside a tensor": (
        lambda: _run(_own(_segments(2, x_max=_capped()), 2), d=2, **COUPLED),
        NotImplementedError,
        "flux_capacity",
    ),
    "an exit beside a drift that is a function": (
        lambda: _run(_shared(dirichlet_bc(dimension=1, value=0.0)), drift_field=_wind),
        NotImplementedError,
        "DIRICHLET|[dD]irichlet",
    ),
    "an exit beside a tensor": (
        lambda: _run(_shared(dirichlet_bc(dimension=2, value=0.0), 2, final=0.01), d=2, **COUPLED),
        NotImplementedError,
        "DIRICHLET|[dD]irichlet",
    ),
    "walls that differ beside a drift that is a function": (
        lambda: _run(_shared(_segments(1, x_max={"bc_type": VALUE, "value": 0.0})), drift_field=_wind),
        NotImplementedError,
        "callable drift",
    ),
    "a capped exit that meets another": (
        lambda: _run(_own(_segments(2, x_max=_capped(), y_max={"bc_type": VALUE, "value": 0.0}), 2), d=2),
        NotImplementedError,
        "x_max",
    ),
    "a flux that takes more than there is": (
        lambda: _run(_own(_segments(1, x_max={"bc_type": FLUX, "value": 50.0}))),
        ValueError,
        "flux",
    ),
    "a centered step that goes below 0": (
        lambda: _run(
            _own(None, advection_scheme="divergence_centered"), start=np.eye(9)[4], potential_field=_steep(5.0)
        ),
        ValueError,
        "divergence_centered",
    ),
}


@pytest.mark.parametrize("case", REFUSED_BY_THE_SOLVE)
def test_a_solve_of_another_problem_is_refused(case):
    solve, error, name = REFUSED_BY_THE_SOLVE[case]
    with pytest.raises(error, match=name):
        solve()


def _pairs(k, solve):
    """``solve`` of ``k`` problems and their solvers, of which the last has a capped exit."""
    problems = [_problem((9,), no_flux_bc(dimension=1)) for _ in range(k)]
    capped = FPFDMSolver(problems[-1], boundary_conditions=_segments(1, x_max=_capped()))
    return solve(problems, [HJBFDMSolver(p) for p in problems], [*(FPFDMSolver(p) for p in problems[:-1]), capped])


def _alone(solve):
    return lambda: _pairs(1, lambda p, h, f: solve(p[0], h[0], f[0]))


def _together(solve):
    return lambda: _pairs(2, solve)


ONCE = {"max_iterations": 1, "tolerance": 1e-12, "verbose": False}
TO_AND_FRO = RegimeSwitchingConfig(transition_matrix=np.array([[-0.1, 0.1], [0.2, -0.2]]))
JOINED = AdjacencyCoupling(np.ones((2, 2)) - np.eye(2), alpha=0.05, beta=0.02)
COUPLED_SOLVES = {
    "fixed point": _alone(lambda p, h, f: FixedPointIterator(p, hjb_solver=h, fp_solver=f).solve(**ONCE)),
    "fictitious play": _alone(lambda p, h, f: FictitiousPlayIterator(p, hjb_solver=h, fp_solver=f).solve(**ONCE)),
    "Newton": _alone(lambda p, h, f: NewtonMFGSolver(p, h, f).solve(**ONCE)),
    "a residual": _alone(lambda p, h, f: MFGResidual(p, h, f).compute_fp_output(np.zeros((3, 9)))),
    "populations": _together(
        lambda p, h, f: MultiPopulationIterator(
            MultiPopulationProblem(populations=p, population_names=["a", "b"]), h, f
        ).solve(max_iterations=1, tolerance=1e-12)
    ),
    "regimes": _together(lambda p, h, f: RegimeSwitchingIterator(p, TO_AND_FRO, h, f, max_iterations=1).solve()),
    "a graph": _together(lambda p, h, f: GraphMFGSolver(p, JOINED, h, f, max_iterations=1).solve()),
}


@pytest.mark.parametrize("solve", COUPLED_SOLVES)
def test_a_coupled_solve_refuses_a_capped_exit(solve):
    """The value function would read an exit where, as the cap goes to 0, the density meets a wall (#2581)."""
    with pytest.raises(NotImplementedError, match="flux_capacity"):
        COUPLED_SOLVES[solve]()
