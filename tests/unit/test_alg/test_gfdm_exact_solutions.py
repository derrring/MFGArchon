"""`HJBGFDMSolver` against exact solutions, what it reads from its inputs, and the inputs it refuses.

The equation is ``-u_t + |grad u|^2 / (2 lambda) - V(t, x) - f(m) - sigma(x)^2 / 2 Lap u = S`` with ``u = (1 + T - t) v(x)``
chosen first and ``S`` computed from it, so nothing compared was read from the library. Implicit Euler reproduces a ``u``
that is affine in time, so the error is the spatial one. All the terms are there at once, with lambda = 2, a ``V`` and
an ``m`` that move in time, a ``sigma`` that varies in space, and walls whose data move too: a term that is dropped, has
the wrong sign or is read at another point or time gives another solution.

A least-squares stencil of second order reproduces a quadratic ``v``, and a one-sided one a linear ``v``: there the
error is round-off, on one coarse cloud. Where a wall admits neither, the error falls at the stencil's order.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

import numpy as np
from scipy.sparse import csr_matrix, eye
from scipy.stats import qmc

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.gfdm_components import Fans, JointSOCP, PositiveQPFan, StencilRows
from mfgarchon.alg.numerical.gfdm_components.gfdm_strategies import create_operator
from mfgarchon.alg.numerical.hjb_solvers import HJBGFDMSolver, HJBHowardSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import Hyperrectangle, TensorProductGrid
from mfgarchon.geometry.boundary import (
    BCSegment,
    BCType,
    BoundaryConditions,
    dirichlet_bc,
    neumann_bc,
    no_flux_bc,
    robin_bc,
)
from mfgarchon.utils.exceptions import ConvergenceError

pytestmark = pytest.mark.filterwarnings("ignore")

T, NT, LAM = 0.5, 5, 2.0
DT = T / NT
FACES = {"x_min": (0, -1), "x_max": (0, 1), "y_min": (1, -1), "y_max": (1, 1)}
SLOPE = 0.4
#: Of the disc about (1/2, 1/2).
RADIUS = 0.45


def _sigma(x):
    return 0.6 + 0.3 * np.sin(2 * np.pi * x[0])


def _potential(t, x):
    return (1.0 + t) * np.cos(2 * np.pi * x[0])


def _density(t, x):
    return 1.0 + (0.5 + t) * np.sin(2 * np.pi * x[0])


def _waves(*waves):
    """The sum of ``a sin(k y + p)`` over the axes: its value, its gradient and its Laplacian."""
    return (
        lambda x: sum(a * np.sin(k * y + p) for (a, k, p), y in zip(waves, x, strict=True)),
        lambda x: [a * k * np.cos(k * y + p) for (a, k, p), y in zip(waves, x, strict=True)],
        lambda x: -sum(a * k**2 * np.sin(k * y + p) for (a, k, p), y in zip(waves, x, strict=True)),
    )


def _quadratic(b, q, xy=0.0):
    """``sum b_i x_i + q_i x_i^2``, and ``xy x_0 x_1``."""
    d = len(b)

    def v(x):
        return sum(b[i] * x[i] + q[i] * x[i] ** 2 for i in range(d)) + (xy * x[0] * x[1] if xy else 0.0)

    return (
        v,
        lambda x: [b[i] + 2 * q[i] * x[i] + (xy * x[1 - i] if xy else 0.0) for i in range(d)],
        lambda x: 2 * sum(q),
    )


def _on_the_disc():
    """``xi (1 - r^2 / (3 R^2))`` with ``xi = X + Y / 2``: its normal derivative is 0 on the circle, its tangential one is
    not."""
    c, k = (1.0, 0.5), 1 / (3 * RADIUS**2)

    def parts(x):
        X = [y - 0.5 for y in x]
        return X, c[0] * X[0] + c[1] * X[1], X[0] ** 2 + X[1] ** 2

    def v(x):
        _, xi, s = parts(x)
        return xi * (1 - k * s)

    def gradient(x):
        X, xi, s = parts(x)
        return [c[i] * (1 - k * s) - 2 * k * xi * X[i] for i in range(2)]

    return v, gradient, lambda x: -8 * k * parts(x)[1]


HALF_WAVES = (0.4, np.pi, np.pi / 2), (0.25, np.pi, np.pi / 2)
WHOLE_WAVES = (0.4, 2 * np.pi, 0.7), (0.25, 2 * np.pi, 1.7)
#: What ``v`` is, by the walls and the dimension.
SHAPES = {
    "Dirichlet": {1: _quadratic([0.7], [-0.9]), 2: _quadratic([0.7, -0.4], [-0.9, 0.6], xy=0.5)},
    "Neumann": {1: _quadratic([0.7], [-0.9]), 2: _quadratic([0.7, -0.4], [-0.9, 0.6], xy=0.5)},
    "one slope": {1: _quadratic([-SLOPE], [SLOPE]), 2: _quadratic([-SLOPE] * 2, [SLOPE] * 2)},
    "each face its own": {1: _quadratic([0.7], [-0.9]), 2: _quadratic([0.7, -1.2], [-0.9, 0.6])},
    "Dirichlet, linear": {1: _quadratic([0.7], [0.0]), 2: _quadratic([0.7, -0.4], [0.0, 0.0])},
    "Dirichlet, along x": {2: _quadratic([0.7, 0.0], [0.0, 0.0])},
    "Dirichlet, along y": {2: _quadratic([0.0, -0.4], [0.0, 0.0])},
    "Neumann, linear": {2: _quadratic([0.7, -0.4], [0.0, 0.0])},
    "a channel": {2: _quadratic([0.7, 0.0], [0.0, 0.0])},
    "no flux": {1: _waves(HALF_WAVES[0]), 2: _waves(*HALF_WAVES)},
    "no flux or zero slope": {2: _waves(*HALF_WAVES)},
    "periodic": {1: _waves(WHOLE_WAVES[0]), 2: _waves(*WHOLE_WAVES)},
    "periodic in x": {2: _waves(WHOLE_WAVES[0], HALF_WAVES[1])},
    "a disc": {2: _on_the_disc()},
    "a disc with an exit": {2: _on_the_disc()},
}


def _exact(walls, d):
    """``u``, its source, and its outward derivative on a face of the box, functions of ``(t, x)``."""
    v, gradient, laplacian = SHAPES[walls][d]

    def u(t, x):
        return (1 + T - t) * v(x)

    def source(t, x):
        kinetic = sum(((1 + T - t) * g) ** 2 for g in gradient(x)) / (2 * LAM)
        # The step at t reads the density of the next level.
        read = _potential(t, x) + _density(t + DT, x)
        return v(x) + kinetic - read - _sigma(x) ** 2 / 2 * (1 + T - t) * laplacian(x)

    def slope(face):
        axis, sign = FACES[face]
        return lambda t, x: sign * (1 + T - t) * gradient(x)[axis]

    return u, source, slope


def _boundary_conditions(walls, d):
    u, _, slope = _exact(walls, d)
    faces = list(FACES)[: 2 * d]
    if walls == "no flux":
        return no_flux_bc(dimension=d)
    if walls == "no flux or zero slope":
        flat = [BCSegment(name=f, bc_type=BCType.NEUMANN, value=0.0, boundary=f) for f in ("x_min", "x_max")]
        return BoundaryConditions(dimension=2, segments=[*flat, BCSegment(name="rest", bc_type=BCType.NO_FLUX)])
    if walls == "one slope":
        return neumann_bc(dimension=d, value=lambda t, x: SLOPE * (1 + T - t))
    if walls.startswith("Dirichlet"):
        return dirichlet_bc(dimension=d, value=u)
    if walls.startswith("Neumann"):
        # The y faces take the corners, whose row is exact only along the normal of the face whose datum it carries.
        segments = [
            BCSegment(name=f, bc_type=BCType.NEUMANN, value=slope(f), boundary=f, priority=FACES[f][0]) for f in faces
        ]
        return BoundaryConditions(dimension=d, segments=segments)
    if walls == "a channel":
        ends = [BCSegment(name=f, bc_type=BCType.DIRICHLET, value=u, boundary=f) for f in ("x_min", "x_max")]
        return BoundaryConditions(dimension=2, segments=[*ends, BCSegment(name="side", bc_type=BCType.NO_FLUX)])
    if walls.startswith("a disc"):
        segments = [BCSegment(name="wall", bc_type=BCType.NO_FLUX)]
        if walls.endswith("exit"):
            here = {"x": (0.8, 1.0)}
            segments += [BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=u, region=here, priority=1)]
        return BoundaryConditions(dimension=2, segments=segments, domain_sdf=_disc_sdf)
    assert walls == "each face its own"
    robin = {"bc_type": BCType.ROBIN, "alpha": 0.0, "beta": 1.0}
    segments = [
        BCSegment(name="value", bc_type=BCType.DIRICHLET, value=u, boundary="x_min"),
        BCSegment(name="robin", value=slope("x_max"), boundary="x_max", **robin),
    ]
    if d == 2:
        here = {"region": {"y": (0.3, 0.7)}, "boundary": "x_max"}
        segments += [
            BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=u, priority=1, **here),
            BCSegment(name="slope", bc_type=BCType.NEUMANN, value=slope("y_min"), boundary="y_min"),
            BCSegment(name="rest", bc_type=BCType.NO_FLUX),
        ]
    return BoundaryConditions(dimension=d, segments=segments)


def _grid_nodes(d, n):
    axis = np.linspace(0.0, 1.0, n)
    return np.stack([c.ravel() for c in np.meshgrid(*[axis] * d, indexing="ij")], axis=-1)


def _cloud(n):
    """(n - 1)^2 scattered points in the unit square, and 2n - 1 on each side of it, corners included."""
    count = (n - 1) ** 2
    sample = qmc.Sobol(d=2, scramble=True, seed=42).random_base2(int(np.ceil(np.log2(count))))[:count]
    margin = 0.15 / (n - 1)
    s = np.linspace(0.0, 1.0, 2 * n - 1)
    sides = [np.c_[s, 0 * s], np.c_[s, 0 * s + 1], np.c_[0 * s, s], np.c_[0 * s + 1, s]]
    frame = np.unique(np.vstack(sides), axis=0)
    return np.vstack([margin + sample * (1 - 2 * margin), frame]), np.arange(count, count + len(frame))


def _disc_sdf(x):
    return np.sqrt((np.asarray(x[0]) - 0.5) ** 2 + (np.asarray(x[1]) - 0.5) ** 2) - RADIUS


def _disc_cloud(n):
    """The grid's nodes inside the disc, and points on its circle at the grid's spacing."""
    nodes, h = _grid_nodes(2, n), 1.0 / (n - 1)
    inside = nodes[_disc_sdf(nodes.T) < -h / 2]
    angles = np.linspace(0.0, 2 * np.pi, round(2 * np.pi * RADIUS / h), endpoint=False)
    circle = 0.5 + RADIUS * np.c_[np.cos(angles), np.sin(angles)]
    return np.vstack([inside, circle]), np.arange(len(inside), len(inside) + len(circle))


def _problem(domain, **volatility):
    hamiltonian = SeparableHamiltonian(
        QuadraticControlCost(control_cost=LAM), potential=_potential, coupling=lambda m: m
    )
    return MFGProblem(
        model=Model(hamiltonian=hamiltonian, **(volatility or {"volatility": _sigma})),
        domain=domain,
        conditions=Conditions(m_initial=lambda x: 1.0 + 0.0 * x[0], u_terminal=lambda x: 0.0, T=T),
        Nt=NT,
    )


def _on_a_wall(walls, x):
    if walls.startswith("a disc"):
        return np.abs(_disc_sdf(x)) < 1e-9
    axes = {"periodic": (), "periodic in x": x[1:]}.get(walls, x)
    return np.any([(y == 0.0) | (y == 1.0) for y in axes] or [0.0 * x[0]], axis=0)


def _solve(solver, walls, points, **volatility):
    """The solution at t = 0 where the density is given, ``points``, and its largest and root-mean-square error over the
    range of ``u``."""
    u, source, _ = _exact(walls, points.shape[1])
    x = tuple(points.T)
    density = np.stack([_density(n * DT, x) for n in range(NT + 1)])
    if isinstance(solver, HJBHowardSolver):
        solved = solver.solve_hjb_system(density, u(T, x))
    else:

        def off_the_walls(t, x):
            # A wall's row holds its condition and not the equation, so what S is there must not matter
            return source(t, x) + 1.0 * _on_a_wall(walls, x)

        given = {"source_term": off_the_walls, **volatility}
        solved = solver.solve_hjb_system(density, u(T, x), np.zeros_like(density), **given)
    solved = np.asarray(solved)[0].ravel()
    truth = u(0.0, x)
    error = np.abs(solved - truth) / np.ptp(truth)
    return solved, float(error.max()), float(np.sqrt(np.mean(error**2)))


def _howard_on_its_own(provider, walls, how):
    """`HJBHowardSolver` given by hand what the GFDM solver gives it. The policy is -p / lambda only where the density it
    reads is that of the next level, at the points."""
    discretisation, given_walls = ON_ITS_OWN[how]
    _, source, _ = _exact(walls, provider.dimension)
    points = tuple(provider.collocation_points.T)

    def policy(t_idx, x, p, m, lam=LAM):
        return -(p + np.asarray(m - _density((t_idx + 1) * DT, x))[..., None]) / lam

    def the_rest(t_idx, on_a_wall=1.0):
        # As in `_solve`, a wall's row must not read it
        t = t_idx * DT
        return (
            _potential(t, points) + _density(t + DT, points) + source(t, points) + on_a_wall * _on_a_wall(walls, points)
        )

    sigma = {} if how == "the problem's sigma" else {"volatility": _sigma(points), "volatility_kind": "field"}
    return HJBHowardSolver(
        provider.problem,
        provider,
        alpha_star=policy,
        running_cost=the_rest,
        control_lagrangian=lambda alpha, lam=LAM: lam / 2 * np.sum(alpha**2, axis=1),
        discretisation=discretisation,
        use_provider_bc_rows=given_walls,
        tol=1e-10,
        **sigma,
    )


def _own_fit(cloud):
    """A caller's stencil: a quadratic fitted to the nearest points, the images across a seam among them."""
    places, node = cloud.points_with_images
    n, d = cloud.points.shape
    products = [(j, k) for j in range(d) for k in range(j, d)]
    rows = np.zeros((d + 1, n, n))
    for i, x in enumerate(cloud.points):
        z = places - x
        near = np.argsort(np.sum(z**2, axis=1))[: 6 if d == 1 else 25]
        size = np.max(np.abs(z[near]))
        z = z[near] / size
        weight = np.exp(-4 * np.sum(z**2, axis=1))
        terms = np.column_stack([np.ones(len(z)), z, *(z[:, j] * z[:, k] for j, k in products)])
        fit = np.linalg.pinv(weight[:, None] * terms) * weight
        second = sum(2 * w for w, (j, k) in zip(fit[1 + d :], products, strict=True) if j == k)
        for row, w in zip(rows, [*(fit[1 : 1 + d] / size), second / size**2], strict=True):
            np.add.at(row[i], node[near], w)
    *gradient, laplacian = map(csr_matrix, rows)
    return StencilRows(gradient=gradient, laplacian=laplacian)


def _own_fans(cloud):
    """A caller's monotone stencil on the nodes of a grid: five points, a sector for each quadrant, and at a wall the
    difference to the next node."""
    x, n = cloud.points, len(cloud.points)
    cells = round(n**0.5) - 1
    at = {(round(a * cells), round(b * cells)): i for i, (a, b) in enumerate(x)}
    walls = {b.index: b.normal for b in cloud.boundary}
    laplacian, normal, sectors = np.zeros((n, n)), np.zeros((n, n)), []
    for (a, b), i in at.items():
        if i in walls:
            normal[i, [i, at[a - round(walls[i][0]), b - round(walls[i][1])]]] = cells, -cells
            continue
        around = [at[a + 1, b], at[a, b + 1], at[a - 1, b], at[a, b - 1]]
        laplacian[i, [i, *around]] = np.array([-4, 1, 1, 1, 1]) * cells**2
        sectors += [(i, around[k], around[k - 1]) for k in range(4)]
    node, neighbor = np.array(sectors)[:, 0], np.array(sectors)[:, 1:]
    fans = Fans(node=node, neighbor=neighbor, vector=x[neighbor] - x[node][:, None])
    return StencilRows(laplacian=csr_matrix(laplacian), fans=fans, normal_derivative=csr_matrix(normal))


def _reach(stencil, delta):
    """A radius for the library's stencils, which a caller's does not read."""
    return {} if callable(stencil) else {"delta": delta}


def _solved(d, walls, n, inner="newton", stencil=None):
    if isinstance(stencil, (JointSOCP, PositiveQPFan)):
        pytest.importorskip("cvxpy", reason="the monotone stencils need cvxpy (the `numerical` extra)")
    on_grid = d == 1 or walls.startswith("periodic") or inner == "upwind_per_axis" or stencil is _own_fans
    periodic = {"periodic": tuple(range(d)), "periodic in x": (0,)}.get(walls, ())
    conditions = {"periodic_dims": periodic} if periodic else {"boundary_conditions": _boundary_conditions(walls, d)}
    if 0 < len(periodic) < d:
        conditions["boundary_conditions"] = no_flux_bc(dimension=d)
    grid = TensorProductGrid(bounds=[(0.0, 1.0)] * d, Nx_points=[n] * d, **conditions)
    scattered = _disc_cloud if walls.startswith("a disc") else _cloud
    points, boundary = (_grid_nodes(d, n), None) if on_grid else scattered(n)
    alone = inner in ON_ITS_OWN
    solver = HJBGFDMSolver(
        _problem(grid, volatility=9.0) if alone and inner != "the problem's sigma" else _problem(grid),
        collocation_points=points,
        boundary_indices=boundary,
        **_reach(stencil, (3.0 if d == 1 else 2.5 if on_grid else 4.5) / (n - 1)),
        inner_solver="newton" if alone else inner,
        stencil=stencil,
        newton_tolerance=1e-10,
    )
    return _solve(_howard_on_its_own(solver, walls, inner) if alone else solver, walls, points)


#: `HJBHowardSolver` without the GFDM solver around it: how it takes the advection, and whether the walls' rows are the GFDM
#: solver's. Its own copy the value of the nearest point inside, which closes a wall without flux.
ON_ITS_OWN = {
    "central": ("central", True),
    "upwind_projection": ("upwind_projection", True),
    "upwind_per_axis": ("upwind_per_axis", True),
    "its own walls": ("upwind_projection", False),
    "the problem's sigma": ("central", True),
}


def _name(value):
    if isinstance(value, (str, int)):
        return str(value)
    return getattr(value, "__name__", type(value).__name__)


QUADRATIC = [(d, walls, "newton", None) for d in (1, 2) for walls in ("Dirichlet", "Neumann", "one slope")]
QUADRATIC += [(d, "each face its own", "newton", None) for d in (1, 2)]
QUADRATIC += [(1, walls, "howard", None) for walls in ("Neumann", "one slope", "each face its own")]
QUADRATIC += [(d, "each face its own", "newton", JointSOCP()) for d in (1, 2)]
QUADRATIC += [(1, "each face its own", "howard", JointSOCP())]
QUADRATIC += [(d, walls, "central", None) for d in (1, 2) for walls in ("Dirichlet", "Neumann")]
#: In 2-D Howard's advection is one-sided.
LINEAR = [(2, walls, "howard", None) for walls in ("Dirichlet, linear", "Neumann, linear", "a channel")]
LINEAR += [(2, "a channel", "howard", JointSOCP())]
LINEAR += [(2, "Dirichlet, linear", "howard", PositiveQPFan())]
LINEAR += [(2, "Neumann, linear", "upwind_projection", None), (1, "Dirichlet, linear", "upwind_per_axis", None)]
#: Its half-stencils are balanced only on a grid, and there for a slope along one axis.
LINEAR += [(2, f"Dirichlet, along {axis}", "upwind_per_axis", None) for axis in "xy"]
QUADRATIC += [(1, "Dirichlet", "the problem's sigma", None)]
QUADRATIC += [(d, walls, "newton", _own_fit) for d in (1, 2) for walls in ("Neumann", "each face its own")]
LINEAR += [(2, "Neumann, linear", "howard", _own_fans)]


@pytest.mark.parametrize(("d", "walls", "inner", "stencil"), QUADRATIC + LINEAR, ids=_name)
def test_a_polynomial_solution_is_reproduced(d, walls, inner, stencil):
    _, largest, _ = _solved(d, walls, 7, inner, stencil)
    assert largest < 1e-5, largest


SECOND = [(d, walls, "newton", None) for d in (1, 2) for walls in ("no flux", "periodic")]
SECOND += [(2, walls, "newton", None) for walls in ("periodic in x", "a disc", "a disc with an exit")]
SECOND += [(1, walls, "howard", None) for walls in ("no flux", "periodic")]
SECOND += [(1, "periodic", "newton", JointSOCP()), (2, "periodic in x", "newton", JointSOCP())]
SECOND += [(2, "periodic", "newton", _own_fit)]
FIRST = [(2, "no flux", "howard", None), (2, "no flux or zero slope", "howard", PositiveQPFan())]
FIRST += [(2, "Dirichlet", "howard", PositiveQPFan()), (1, "no flux", "its own walls", None)]
FIRST += [(2, "periodic", "howard", JointSOCP()), (1, "periodic", "upwind_per_axis", None)]
FIRST += [(2, "no flux", "howard", _own_fans)]


@pytest.mark.parametrize(("d", "walls", "inner", "stencil"), SECOND + FIRST, ids=_name)
def test_the_solution_converges_at_its_stencils_order(d, walls, inner, stencil):
    """At first order the order of the root-mean-square error alone, since on scattered points the largest one follows the
    widest gap beside a wall; and the largest is small, since a wrong value at the walls' points alone would also fall in
    the mean."""
    n = (21, 41) if d == 1 or walls.startswith("a disc") else (11, 21)
    coarse, fine = (np.array(_solved(d, walls, k, inner, stencil)[1:]) for k in n)
    observed = np.log2(coarse / fine)
    if (d, walls, inner, stencil) in FIRST:
        assert observed[1] > 0.5, (observed, coarse, fine)
        assert fine[0] < (0.25 if walls == "periodic" else 0.1), (observed, coarse, fine)
    else:
        assert observed.min() > 1.5, (observed, coarse, fine)


@pytest.mark.parametrize("method", ["taylor", "upwind"])
def test_an_operator_differentiates_a_polynomial_exactly(method):
    points = _cloud(7)[0]
    flow = {"velocity_field": np.ones_like(points)} if method == "upwind" else {}
    operator = create_operator(points, delta=0.75, method=method, **flow)
    v, gradient, laplacian = SHAPES["Dirichlet"][2]
    x = tuple(points.T)
    np.testing.assert_allclose(operator.gradient(v(x)), np.stack(gradient(x), axis=-1), rtol=0, atol=1e-9)
    np.testing.assert_allclose(operator.laplacian(v(x)), laplacian(x), rtol=0, atol=1e-9)


@pytest.mark.parametrize("walls", ["periodic", "periodic in x"])
def test_the_two_ends_of_a_periodic_axis_are_one_point(walls):
    """Without the images across the seam the error still falls at second order, since the exact solution solves the
    equation at each end too; but the two ends then differ."""
    solved = _solved(2, walls, 11)[0].reshape(11, 11)
    np.testing.assert_allclose(solved[0], solved[-1], rtol=0, atol=1e-8)
    if walls == "periodic":
        np.testing.assert_allclose(solved[:, 0], solved[:, -1], rtol=0, atol=1e-8)


def _on_the_torus(count, band=0.0, **options):
    """A solver on scattered points of the unit torus, none of them within ``band`` of the seam of x, and the points. The
    points' own geometry is given beside the problem's, and agrees with it."""
    if isinstance(options.get("stencil"), JointSOCP):
        pytest.importorskip("cvxpy", reason="JointSOCP needs cvxpy (the `numerical` extra)")
    points = qmc.Sobol(d=2, scramble=True, seed=42).random(count)
    points = points[np.abs(points[:, 0] - 0.5) < 0.5 - band]
    torus = TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[11, 11], periodic_dims=(0, 1))
    options["collocation_geometry"] = Hyperrectangle(np.array([[0.0, 1.0]] * 2), periodic_dims=(0, 1))
    return HJBGFDMSolver(_problem(torus), collocation_points=points, newton_tolerance=1e-10, **options), points


@pytest.mark.parametrize(
    "options",
    [
        {"delta": 0.3, "adaptive_neighborhoods": True, "k_min": 30},
        {"delta": 0.2, "band": 0.1, "stencil": JointSOCP(max_stencil_enlargements=4)},
    ],
    ids=["a larger neighbourhood", "more neighbours for a row"],
)
def test_neighbours_that_are_added_come_from_across_the_seam_too(options):
    solver, points = _on_the_torus(64, **options)
    assert _solve(solver, "periodic", points)[1] < 0.2


@pytest.mark.parametrize("axes", [(0, 1), (0,), (1,)], ids=["a torus", "walled in y", "walled in x"])
@pytest.mark.parametrize(
    "options", [{}, {"stencil": JointSOCP()}, {"inner_solver": "howard"}], ids=["least squares", "JointSOCP", "Howard"]
)
def test_a_constant_is_kept_where_a_stencil_reaches_past_half_the_period(options, axes):
    """A neighbour is then in the stencil twice, once by each image, and the point itself can be. A wall's row holds both
    too, which Howard's step shows: Newton's subtracts the level of u first."""
    if "stencil" in options:
        pytest.importorskip("cvxpy", reason="JointSOCP needs cvxpy (the `numerical` extra)")
    walls = {} if len(axes) == 2 else {"boundary_conditions": no_flux_bc(dimension=2)}
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost()), volatility=1.0),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[11, 11], periodic_dims=axes, **walls),
        conditions=Conditions(m_initial=lambda x: 1.0 + 0.0 * x[0], u_terminal=lambda x: 3.0 + 0.0 * x[0], T=T),
        Nt=NT,
    )
    scattered = qmc.Sobol(d=2, scramble=True, seed=42).random(16)
    points = scattered if len(axes) == 2 else _grid_nodes(2, 5)
    delta = 1.2 if len(axes) == 2 else 0.625
    solver = HJBGFDMSolver(problem, collocation_points=points, newton_tolerance=1e-10, delta=delta, **options)
    density = np.ones((NT + 1, len(points)))
    solved = solver.solve_hjb_system(density, 3.0 * density[0], 0.0 * density)
    np.testing.assert_allclose(solved, 3.0, rtol=0, atol=1e-8)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("turn", [0.37, -0.37])
def test_a_turn_of_a_periodic_axis_turns_the_solution(axis, turn):
    """`HJBHowardSolver`'s own walls take the value of the nearest point inside, which can lie across the seam."""
    inside = qmc.Sobol(d=2, scramble=True, seed=5).random(32)
    s = (np.arange(8) + 0.4) / 8
    cloud = np.vstack([np.c_[inside[:, 0], 0.05 + 0.9 * inside[:, 1]], np.c_[s, 0 * s], np.c_[s, 0 * s + 1]])

    def solved(points):
        grid = TensorProductGrid(
            bounds=[(0.0, 1.0)] * 2,
            Nx_points=[11, 11],
            periodic_dims=(axis,),
            boundary_conditions=no_flux_bc(dimension=2),
        )
        provider = HJBGFDMSolver(_problem(grid, volatility=1.0), collocation_points=points, delta=0.45)
        solver = HJBHowardSolver(provider.problem, provider, alpha_star=lambda t_idx, x, p, m: -p, max_iter=100)
        return solver.solve_hjb_system(np.ones((NT + 1, len(points))), given)[0]

    given = np.sin(2 * np.pi * cloud[:, 0])
    turned = np.c_[(cloud[:, 0] + turn) % 1.0, cloud[:, 1]]
    at_first, then = (solved(points if axis == 0 else points[:, ::-1]) for points in (cloud, turned))
    np.testing.assert_allclose(then, at_first, rtol=0, atol=1e-8)


@pytest.mark.parametrize("d", [1, 2])
def test_a_grid_node_on_the_seam_takes_its_value_from_both_sides(d):
    """The density is given on the grid and the points have none on the seam. Interpolation of a smooth wave is of second
    order, and the seam's two nodes are one point."""
    n = 21
    points = _grid_nodes(d, n)[(_grid_nodes(d, n) < 1.0).all(axis=1)] + 0.3 / (n - 1)
    torus = TensorProductGrid(bounds=[(0.0, 1.0)] * d, Nx_points=[n + 1] * d, periodic_dims=tuple(range(d)))
    solver = HJBGFDMSolver(_problem(torus, volatility=1.0), collocation_points=points, delta=3.0 / (n - 1))
    at_the_points = np.sin(2 * np.pi * points[:, 0] + 0.7)
    on_the_grid = solver._mapper.map_collocation_to_grid(at_the_points)
    exact = np.sin(2 * np.pi * _grid_nodes(d, n + 1)[:, 0] + 0.7)
    np.testing.assert_allclose(on_the_grid, exact, rtol=0, atol=0.02)


def test_a_strip_that_repeats_its_faces_condition_does_not_take_the_corner():
    """A zero slope and no flux write one row, so the strip's priority is not its own, and the corner is the exit's."""
    segments = [
        BCSegment(name="wall", bc_type=BCType.NO_FLUX),
        BCSegment(name="strip", bc_type=BCType.NEUMANN, boundary="x_max", region={"y": (0.7, 1.0)}, priority=2),
        BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=5.0, boundary="y_max", priority=1),
    ]
    walls = BoundaryConditions(dimension=2, segments=segments)
    grid = TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[7, 7], boundary_conditions=walls)
    solver = HJBGFDMSolver(_problem(grid), collocation_points=_grid_nodes(2, 7), delta=0.5)
    solved = solver.solve_hjb_system(np.ones((NT + 1, 49)), np.full(49, 5.0), np.zeros((NT + 1, 49)))
    np.testing.assert_allclose(np.asarray(solved)[0].reshape(7, 7)[:, -1], 5.0, rtol=0, atol=1e-8)


def test_beside_an_exit_u_stays_between_its_data():
    """With H = |p|^2 / 2 alone constants solve the equation, so by comparison u lies between the least and the largest of
    u_T and the exit's value, here -1 and 1. A line search that weighs the exit's row against the PDE's refuses
    the first full Newton step and ends on another root, which goes down to -3.5, with no failure (#3266)."""
    exit_ = BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=1.0, boundary="x_max")
    walls = BoundaryConditions(dimension=1, segments=[exit_], default_bc=BCType.NO_FLUX)
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost()), volatility=1.0),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[41], boundary_conditions=walls),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: np.cos(np.pi * x[0]), T=1.0),
        Nt=10,
    )
    x = np.linspace(0.0, 1.0, 41)
    solver = HJBGFDMSolver(problem, collocation_points=x[:, None])
    solved = np.asarray(solver.solve_hjb_system(np.ones((11, 41)), np.cos(np.pi * x), np.zeros((11, 41))))
    assert np.abs(solved).max() < 1.02, (solved.min(), solved.max())


#: The number of nodes per axis, how they are graded, whether the points are the grid's nodes in another order, and how
#: sigma is given: by the problem or by the solve, as a function or as its values on the grid.
ON_A_GRID = {
    "1-D, the nodes in another order, sigma a field of the problem": ((21,), 1, True, "problem's field"),
    "1-D, the nodes in another order, sigma a field of the solve": ((21,), 1, True, "solve's field"),
    "1-D, a graded grid": ((201,), 2, False, "problem's field"),
    "2-D, the nodes in another order": ((13, 9), 1, True, "solve's function"),
    "2-D, a graded grid": ((81, 61), 1.5, False, "solve's field"),
    "2-D, the nodes in another order, sigma in the grid's shape": ((13, 9), 1, True, "solve's field in its shape"),
}


@pytest.mark.parametrize("case", ON_A_GRID)
def test_what_is_given_on_the_grid_reaches_the_points_by_position(case):
    shape, power, same_nodes, sigma = ON_A_GRID[case]
    d = len(shape)
    axes = [np.linspace(0.0, 1.0, n) ** power for n in shape]
    nodes = np.stack([c.ravel() for c in np.meshgrid(*axes, indexing="ij")], axis=-1)
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0)] * d,
        Nx_points=list(shape),
        spacing_type="custom",
        custom_coordinates=axes,
        boundary_conditions=no_flux_bc(dimension=d),
    )
    points = nodes if same_nodes else _grid_nodes(d, 31 if d == 1 else 13)
    points = points[np.random.default_rng(3).permutation(len(points))]
    given = (
        {"volatility": _sigma} if "function" in sigma else {"volatility": _sigma(nodes.T), "volatility_kind": "field"}
    )
    if "in its shape" in sigma:
        given["volatility"] = given["volatility"].reshape(shape)
    of_problem, of_solve = (given, {}) if sigma.startswith("problem") else ({"volatility": 9.0}, given)
    solver = HJBGFDMSolver(_problem(grid, **of_problem), collocation_points=points, delta=0.15 if d == 1 else 0.3)
    error = _solve(solver, "no flux", nodes, **of_solve)[2]
    assert error < 0.01, error


def _on_the_interval(n=21, walls=None, periodic=False, **options):
    """A solver at ``n`` equal steps on [0, 1], and its points."""
    walls = no_flux_bc(dimension=1) if walls is None else walls
    ends = {"periodic_dims": (0,)} if periodic else {"boundary_conditions": walls}
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[n], **ends)
    points = _grid_nodes(1, n)
    options = _reach(options.get("stencil"), 0.15) | options
    return HJBGFDMSolver(_problem(grid), collocation_points=points, **options), points


@pytest.mark.parametrize(("stencil", "inner"), [(None, "newton"), (JointSOCP(), "newton"), (None, "howard")], ids=_name)
def test_the_lax_friedrichs_viscosity_is_the_one_its_bound_gives(stencil, inner):
    """D = max(sigma^2 / 2, C l_H delta) at each node, with the sigma of the solve and then the problem's again: the solution
    is the one with that D and no such viscosity."""
    if stencil is not None:
        pytest.importorskip("cvxpy", reason="JointSOCP needs cvxpy (the `numerical` extra)")
    bound = np.linspace(0.0, 3.0, 21)
    options = {"stencil": stencil, "inner_solver": inner}
    solver, points = _on_the_interval(llf_augmentation=True, llf_l_H=bound, llf_cone_constant=0.4, **options)
    without = _on_the_interval(**options)[0]
    for own, given in ((0.5, {"volatility": 0.5}), (_sigma(points.T), {})):
        sigma = np.sqrt(np.maximum(own**2, 2 * 0.4 * bound * 0.15))
        assert 0 < np.count_nonzero(sigma > own) < 21
        augmented = _solve(solver, "no flux", points, **given)[0]
        plain = _solve(without, "no flux", points, volatility=sigma, volatility_kind="field")[0]
        np.testing.assert_allclose(augmented, plain, rtol=0, atol=1e-9)
        if stencil is not None:  # the weights read are the stencil's own
            fitted = _solve(_on_the_interval()[0], "no flux", points, volatility=sigma, volatility_kind="field")[0]
            assert np.max(np.abs(plain - fitted)) > 1e-5


@pytest.mark.parametrize("whose", ["the problem's", "the solver's own"])
def test_a_boundary_condition_declared_after_the_build(whose):
    """The problem's is read at the solve, and one given to the solver stays (#1118). It gives the walls another kind of
    row. One that is refused leaves nothing behind."""
    right = _boundary_conditions("Neumann", 1)
    problem = _problem(Hyperrectangle(np.array([[0.0, 1.0]])))
    problem.components.boundary_conditions = dirichlet_bc(dimension=1, value=5.0)
    own = {"boundary_conditions": right} if whose == "the solver's own" else {}
    points = _grid_nodes(1, 7)
    solver = HJBGFDMSolver(problem, collocation_points=points, delta=0.5, **own)
    problem.components.boundary_conditions = dirichlet_bc(dimension=1, value=7.0) if own else right
    assert _solve(solver, "Neumann", points)[1] < 1e-5
    if not own:
        problem.components.boundary_conditions = ONE_WALL
        with pytest.raises(ValueError, match="no segment governs"):
            _solve(solver, "Neumann", points)
        problem.components.boundary_conditions = right
        assert _solve(solver, "Neumann", points)[1] < 1e-5


ONE_WALL = BoundaryConditions(dimension=1, segments=[BCSegment(name="a", bc_type=BCType.NO_FLUX, boundary="x_min")])


def _own_fit_but(change):
    """`_own_fit` with ``change(rows)`` in place of some of its rows."""

    def stencil(cloud):
        rows = _own_fit(cloud)
        return replace(rows, **change(rows))

    return {"stencil": stencil}


def _no_row_at_the_walls(rows):
    inside = csr_matrix(np.diag(np.r_[0.0, np.ones(19), 0.0]))
    return {"gradient": [inside @ rows.gradient[0]]}


REFUSED_AT_CONSTRUCTION = {
    "a wall that no segment governs": ({"walls": ONE_WALL}, ValueError, "no segment governs"),
    "a boundary condition of another type": ({"boundary_conditions": {"type": "dirichlet"}}, TypeError, "dict"),
    "an inner solver of another name": ({"inner_solver": "policy"}, ValueError, "inner_solver"),
    "stencils by their name": ({"stencil": "joint_socp"}, TypeError, "stencil"),
    "a caller's Laplacian of half the size": (
        _own_fit_but(lambda rows: {"laplacian": 0.5 * rows.laplacian}),
        ValueError,
        "laplacian",
    ),
    "a caller's gradient of the other sign": (
        _own_fit_but(lambda rows: {"gradient": [-rows.gradient[0]]}),
        ValueError,
        "gradient",
    ),
    "a caller's row that reads a constant": (
        _own_fit_but(lambda rows: {"laplacian": rows.laplacian + 1e-6 * eye(21), "exact": False}),
        ValueError,
        "laplacian",
    ),
    "a caller's slope at a wall of the other sign": (
        _own_fit_but(
            lambda rows: {"normal_derivative": csr_matrix(np.diag(np.r_[1.0, np.zeros(19), -1.0])) @ rows.gradient[0]}
        ),
        ValueError,
        "normal_derivative",
    ),
    "a caller's stencil without a slope at a wall": (_own_fit_but(_no_row_at_the_walls), ValueError, "slope"),
    "a caller's stencil beside a parameter of the fit": (
        {"stencil": _own_fit, "taylor_order": 3},
        ValueError,
        "taylor_order",
    ),
    "a fit with too few neighbours": ({"delta": 0.04, "neighborhood_mode": "radius"}, ValueError, "neighbours"),
    "a viscosity with no bound": ({"llf_augmentation": True}, ValueError, "llf_l_H"),
    "a viscosity with a negative bound": ({"llf_augmentation": True, "llf_l_H": -1.0}, ValueError, "llf_l_H"),
    "walls, and points on a circle": (
        {"collocation_geometry": Hyperrectangle(np.array([[0.0, 1.0]]), periodic_dims=(0,))},
        ValueError,
        "periodic",
    ),
    "a circle, and points between walls": (
        {"periodic": True, "collocation_geometry": Hyperrectangle(np.array([[0.0, 1.0]]))},
        ValueError,
        "periodic",
    ),
}


@pytest.mark.parametrize("case", REFUSED_AT_CONSTRUCTION)
def test_a_solver_that_would_solve_another_problem_is_refused(case):
    options, error, named = REFUSED_AT_CONSTRUCTION[case]
    with pytest.raises(error, match=named):
        _on_the_interval(**options)


SIGMA = np.full(21, 0.5)
REFUSED_BY_THE_SOLVE = {
    "Robin with a value term": (
        {"walls": robin_bc(0.0, alpha=1.0, beta=1.0, dimension=1)},
        {},
        NotImplementedError,
        "alpha",
    ),
    "Robin with another slope": (
        {"walls": robin_bc(0.0, alpha=0.0, beta=2.0, dimension=1)},
        {},
        NotImplementedError,
        "beta",
    ),
    "sigma as a column": ({}, {"volatility": SIGMA[:, None], "volatility_kind": "field"}, ValueError, "volatility"),
    "sigma per time": (
        {},
        {"volatility": np.tile(SIGMA, (6, 1)), "volatility_kind": "field"},
        ValueError,
        "volatility",
    ),
    "sigma of another length": ({}, {"volatility": SIGMA[:-1], "volatility_kind": "field"}, ValueError, "volatility"),
    "sigma of the time": ({}, {"volatility": lambda x, t=0.0: 0.5 + t}, NotImplementedError, "sigma"),
}


@pytest.mark.parametrize("inner", ["newton", "howard"])
@pytest.mark.parametrize("case", REFUSED_BY_THE_SOLVE)
def test_a_solve_of_another_problem_is_refused(case, inner):
    options, given, error, named = REFUSED_BY_THE_SOLVE[case]
    solver, points = _on_the_interval(inner_solver=inner, **options)
    with pytest.raises(error, match=named):
        _solve(solver, "no flux", points, **given)


def test_a_step_that_newton_did_not_finish_is_refused_or_recorded():
    solver, points = _on_the_interval(max_newton_iterations=1)
    with pytest.raises(ConvergenceError, match="Newton"):
        _solve(solver, "no flux", points)
    recorder, _ = _on_the_interval(max_newton_iterations=1, on_inner_failure="record")
    _solve(recorder, "no flux", points)
    assert len(recorder.inner_solve_failures()) == NT


def test_a_density_that_fits_neither_the_points_nor_a_grid_is_refused():
    """The sampled points of an implicit domain are no grid to interpolate from (#2756)."""
    problem = _problem(Hyperrectangle(np.array([[0.0, 1.0]])))
    count = problem.geometry.get_grid_shape()[0]
    points = _grid_nodes(1, 31)
    assert count != 31
    solver = HJBGFDMSolver(problem, collocation_points=points, boundary_conditions=no_flux_bc(dimension=1))
    with pytest.raises(ValueError, match="M_density"):
        solver.solve_hjb_system(np.ones((NT + 1, count)), np.zeros(count), np.zeros((NT + 1, count)))
