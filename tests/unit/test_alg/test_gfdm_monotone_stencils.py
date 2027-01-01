"""What the monotone stencils of `HJBGFDMSolver` promise: `JointSOCP`, `PositiveLaplacianWithAdvectionFans` and a
caller's with fans.

Each row of either is the minimiser of a program that its documentation states, solved here a second time from that
statement. With `PositiveLaplacianWithAdvectionFans` the whole step is monotone, so ordered data give ordered solutions;
what would break that is refused. With `JointSOCP` a step is monotone up to a drift, which `check_dmp=True` watches.
That a solve is right is in `test_gfdm_exact_solutions.py`.
"""

from __future__ import annotations

import ast
import logging
import re
from dataclasses import replace

import pytest
from test_gfdm_exact_solutions import (
    LAM,
    NT,
    T,
    _boundary_conditions,
    _cloud,
    _disc_cloud,
    _grid_nodes,
    _own_fans,
    _problem,
    _sigma,
    _solve,
)

import numpy as np
from scipy.sparse import csr_matrix

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.gfdm_components import (
    AdvectionFans,
    JointSOCP,
    PositiveLaplacianWithAdvectionFans,
    TaylorLeastSquares,
)
from mfgarchon.alg.numerical.gfdm_components.monotonicity_enforcer import (
    critical_drift_for_dmp,
    verify_assembled_m_matrix,
)
from mfgarchon.alg.numerical.hjb_solvers import HJBGFDMSolver
from mfgarchon.core.hamiltonian import (
    CongestionHamiltonian,
    L1ControlCost,
    QuadraticControlCost,
    SeparableHamiltonian,
)
from mfgarchon.geometry import Hypersphere, TensorProductGrid
from mfgarchon.geometry.boundary import (
    BCSegment,
    BCType,
    BoundaryConditions,
    dirichlet_bc,
    neumann_bc,
    no_flux_bc,
    robin_bc,
)

cp = pytest.importorskip("cvxpy", reason="the monotone stencils need cvxpy (the `numerical` extra)")

pytestmark = pytest.mark.filterwarnings("ignore")

EXIT = BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=0.0, boundary="x_max")
REST = BCSegment(name="rest", bc_type=BCType.NO_FLUX)
AN_EXIT = BoundaryConditions(dimension=2, segments=[EXIT, REST])


def _solver(stencil, walls=None, cloud=None, problem=None, periodic=(), **options):
    """A solver on the scattered points of the unit square."""
    points, boundary = _cloud(7) if cloud is None else cloud
    if problem is None:
        domain = TensorProductGrid(
            bounds=[(0.0, 1.0)] * 2, Nx_points=[7, 7], boundary_conditions=walls or AN_EXIT, periodic_dims=periodic
        )
        problem = _problem(domain)
    return HJBGFDMSolver(problem, collocation_points=points, boundary_indices=boundary, stencil=stencil, **options)


def _socp(delta=0.75, **options):
    return JointSOCP(TaylorLeastSquares(delta=delta, k_neighbors=15), **options)


# ---- The rows ----


def _moments(z):
    """The Taylor columns 1, x, y, x^2/2, xy, y^2/2 of the points ``z``."""
    return np.column_stack([np.ones(len(z)), z, z[:, 0] ** 2 / 2, z[:, 0] * z[:, 1], z[:, 1] ** 2 / 2])


OF_THE_LAPLACIAN, OF_X, OF_Y = np.array([0, 0, 0, 1.0, 0, 1.0]), np.eye(6)[1], np.eye(6)[2]


def _row(solver, i, delta):
    """The vectors from node i to those within ``delta``, and their weights in the Laplacian and the gradient."""
    points = solver.collocation_points
    near = np.flatnonzero(np.linalg.norm(points - points[i], axis=1) <= delta)
    assert len(near) >= 15, "below that the fit takes the nearest nodes"
    laplacian, *gradient = (A[[i]].toarray().ravel()[near] for A in (solver.rows.laplacian, *solver.rows.gradient))
    return points[near] - points[i], laplacian, np.array(gradient)


OF_JOINT_SOCP = "mfgarchon.alg.numerical.gfdm_components.joint_socp"


def test_a_joint_socp_row_is_the_minimiser_of_its_program():
    """Over the node's neighbours, min sum_j (L_j^2 + |D_j|^2) / w_j with the second-order moments, L_j >= 0 and
    |D_j| <= 8 L_j / h: w is Wendland's (1 - q)^4 (4 q + 1) at q = |z_j| / delta, 1 / w_j is capped at 1000 times its least
    value, and h is the median distance to the neighbours. With another h the rows still meet the moments and the
    signs, and are other rows (#1793)."""
    solver = _solver(_socp())
    assert len(solver.interior_indices) == 36
    for i in solver.interior_indices:
        z, laplacian, gradient = _row(solver, i, 0.75)
        r = np.linalg.norm(z, axis=1)
        h, off = np.median(r[r > 0]), np.flatnonzero(r > 0)
        q = np.minimum(r / 0.75, 1.0)
        inverse = 1.0 / np.maximum((1 - q) ** 4 * (4 * q + 1), 1e-12)
        inverse = np.minimum(inverse, 1000 * inverse.min())
        # In units of h: L h^2 and D h.
        lap, grad, moments = cp.Variable(len(z)), cp.Variable((2, len(z))), _moments(z / h).T
        cp.Problem(
            cp.Minimize(inverse @ cp.square(lap) / h**2 + inverse @ cp.sum(cp.square(grad), axis=0)),
            [
                moments @ lap == OF_THE_LAPLACIAN,
                moments @ grad[0] == OF_X,
                moments @ grad[1] == OF_Y,
                lap[off] >= 0,
                cp.norm(grad[:, off], 2, axis=0) <= 8 * lap[off] / h**2,
            ],
        ).solve(solver="CLARABEL")
        np.testing.assert_allclose(laplacian, lap.value / h**2, atol=1e-4 * np.abs(laplacian).max(), err_msg=str(i))
        np.testing.assert_allclose(gradient, grad.value / h, atol=5e-3 * np.abs(gradient).max(), err_msg=str(i))


def test_a_relaxed_row_is_the_minimiser_of_the_program_with_slack(mfg_caplog):
    """L_j >= -a_j and |D_j| <= 8 (L_j + b_j) / h, with 1e4 (|a|^2 + |b|^2) added to the least value; the size in the report
    is the largest a_j of all these rows."""
    points, boundary = _cloud(9)
    kept = (np.abs(points[:, 0] - 0.5) >= 0.15) | (np.arange(len(points)) >= boundary[0])
    cloud = points[kept], np.flatnonzero(np.arange(len(points))[kept] >= boundary[0])
    with mfg_caplog.at_level(logging.WARNING, logger=OF_JOINT_SOCP):
        solver = _solver(BAND["relaxed"], cloud=cloud)
    (size, relaxed), largest = re.search(r"eps_M = (\S+)\. .*first 10: (\[.*\])", mfg_caplog.messages[-1]).groups(), []
    assert len(ast.literal_eval(relaxed)) == 4
    for i in ast.literal_eval(relaxed):
        z, laplacian, gradient = _row(solver, i, 0.4)
        r = np.linalg.norm(z, axis=1)
        h, off = np.median(r[r > 0]), np.flatnonzero(r > 0)
        q = np.minimum(r / 0.4, 1.0)
        inverse = 1.0 / np.maximum((1 - q) ** 4 * (4 * q + 1), 1e-12)
        inverse = np.minimum(inverse, 1000 * inverse.min())
        lap, grad, moments = cp.Variable(len(z)), cp.Variable((2, len(z))), _moments(z / h).T
        a, b = cp.Variable(len(z), nonneg=True), cp.Variable(len(z), nonneg=True)
        least = inverse @ cp.square(lap / h**2) + inverse @ cp.sum(cp.square(grad / h), axis=0)
        cp.Problem(
            cp.Minimize(least + 1e4 * (cp.sum_squares(a) + cp.sum_squares(b))),
            [
                moments @ lap == OF_THE_LAPLACIAN,
                moments @ grad[0] == OF_X,
                moments @ grad[1] == OF_Y,
                lap[off] / h**2 + a[off] >= 0,
                cp.norm(grad[:, off], 2, axis=0) <= 8 * (lap[off] / h**2 + b[off]),
            ],
        ).solve(solver="CLARABEL")
        np.testing.assert_allclose(laplacian, lap.value / h**2, atol=1e-3 * np.abs(laplacian).max(), err_msg=str(i))
        np.testing.assert_allclose(gradient, grad.value / h, atol=5e-3 * np.abs(gradient).max(), err_msg=str(i))
        largest.append(a.value.max())
    assert float(size) == pytest.approx(max(largest), rel=1e-3)


def test_a_row_of_the_positive_laplacian_is_the_minimiser_of_its_program():
    """Over the 21 nearest nodes, min |L|^2 with the second-order moments and L_j >= 0 off the node. Where the nearest
    reflecting face lies within 0.6 of the pool's radius r, the program also runs over the nodes' mirror images across it,
    with 2 r sum_j L_j s_j >= 1/2 over the images, s_j their nodes' distance to the face, and each image's weight is then
    added to its node's."""
    points, boundary = _cloud(9)
    interior = np.arange(boundary[0])
    # Reflecting at the least x and the largest y, on a box that does not start at 0.
    segments = [
        BCSegment(name="x", bc_type=BCType.NEUMANN, value=0.0, boundary="x_min"),
        BCSegment(name="y", bc_type=BCType.NO_FLUX, boundary="y_max"),
        BCSegment(name="rest", bc_type=BCType.DIRICHLET, value=0.0),
    ]
    walls = BoundaryConditions(dimension=2, segments=segments)
    box = TensorProductGrid(bounds=[(1.0, 2.0)] * 2, Nx_points=[7, 7], boundary_conditions=walls)
    solver = _solver(PositiveLaplacianWithAdvectionFans(), cloud=(points + 1.0, boundary), problem=_problem(box))
    rows, copies = solver.rows.laplacian, solver.rows.normal_derivative
    reflecting = np.flatnonzero(copies.diagonal())
    assert len(reflecting)
    for node in reflecting:
        copied = np.argmin(np.linalg.norm(points[interior] - points[node], axis=1))
        np.testing.assert_array_equal(
            copies[[node]].toarray().ravel(), np.eye(len(points))[node] - np.eye(len(points))[copied]
        )
    mirrored = 0
    for i in interior:
        near = np.argsort(np.linalg.norm(points - points[i], axis=1))[:21]
        z = points[near] - points[i]
        radius = np.linalg.norm(z, axis=1).max()
        x, y = points[near].T
        distance, image = (
            (x, np.c_[-x, y] - points[i]) if points[i, 0] < 1 - points[i, 1] else (1 - y, np.c_[x, 2 - y] - points[i])
        )
        weights = cp.Variable(21, nonneg=True)
        of_images = cp.Variable(21, nonneg=True)
        # The node's own weight closes the sum to 0; the images are used beside a face only.
        moments = _moments(z / radius).T[1:] @ weights + _moments(image / radius).T[1:] @ of_images
        beside = distance[0] < 0.6 * radius
        mirrored += beside
        oblique = 2 * (distance / radius) @ of_images >= 0.5 if beside else of_images == 0
        own = cp.sum(weights[1:]) + cp.sum(of_images[1:])
        cp.Problem(
            cp.Minimize(cp.square(own) + cp.sum_squares(weights[1:]) + cp.sum_squares(of_images[1:])),
            [moments == OF_THE_LAPLACIAN[1:], oblique, weights[0] == 0, of_images[0] == 0],
        ).solve(solver="CLARABEL")
        folded = (weights.value + of_images.value) / radius**2
        row = rows[[i]].toarray().ravel()
        assert abs(row.sum()) < 1e-9 * np.abs(row).max(), i
        np.testing.assert_allclose(row[near][1:], folded[1:], rtol=0, atol=1e-4 * folded.max(), err_msg=str(i))
    assert 0 < mirrored < len(interior)


BAND = {
    "refused": _socp(0.4),
    "relaxed": _socp(0.4, allow_relaxed_rows=True),
    "enlarged": _socp(0.4, max_stencil_enlargements=4),
    "enlarged first": _socp(0.4, max_stencil_enlargements=4, allow_relaxed_rows=True),
}


@pytest.mark.parametrize("option", BAND)
def test_a_row_with_neighbours_on_one_side_is_refused_or_relaxed_or_enlarged(option, mfg_caplog):
    """Beside an emptied band of the cloud four rows have no solution of the program. Relaxed, they are exact on a quadratic,
    and reported, since they are not monotone; with more neighbours they are neither."""
    points, boundary = _cloud(9)
    kept = (np.abs(points[:, 0] - 0.5) >= 0.15) | (np.arange(len(points)) >= boundary[0])
    cloud = points[kept], np.flatnonzero(np.arange(len(points))[kept] >= boundary[0])
    options = {"walls": _boundary_conditions("Dirichlet", 2), "cloud": cloud, "newton_tolerance": 1e-10}
    if option == "refused":
        with pytest.raises(ValueError, match="allow_relaxed_rows"):
            _solver(BAND[option], **options)
        return
    with mfg_caplog.at_level(logging.WARNING, logger=OF_JOINT_SOCP):
        solver = _solver(BAND[option], **options)
    assert _solve(solver, "Dirichlet", cloud[0])[1] < 1e-5
    reported = [m for m in mfg_caplog.messages if "4 interior row(s) use relaxed-SOCP weights" in m]
    assert len(reported) == len(mfg_caplog.messages) == (option == "relaxed"), mfg_caplog.messages


@pytest.mark.parametrize(
    "stencil",
    [
        lambda **hidden: TaylorLeastSquares(delta=0.5, **hidden),
        lambda **hidden: JointSOCP(TaylorLeastSquares(delta=0.5, **hidden)),
        PositiveLaplacianWithAdvectionFans,
    ],
    ids=["least_squares", "joint_socp", "positive_fans"],
)
def test_a_node_behind_an_obstacle_is_in_no_row(stencil):
    """Two nodes side by side on a lattice, and then with a ball between them. A row that reaches the other node reads
    through the wall."""
    points = _grid_nodes(2, 7)
    cloud = points, np.flatnonzero(np.any((points == 0) | (points == 1), axis=1))
    one, other = np.flatnonzero((points[:, 1] == 0.5) & (np.abs(points[:, 0] - 7 / 12) < 0.1))
    ball = Hypersphere(center=[7 / 12, 0.5], radius=0.04)
    for hidden in ({}, {"obstacle_sdf": ball.signed_distance}):
        rows = _solver(stencil(**hidden), dirichlet_bc(dimension=2, value=0.0), cloud).rows
        reached = {j for matrix in (rows.laplacian, *(rows.gradient or ())) for j in matrix[one].nonzero()[1]}
        if rows.fans is not None:
            reached |= set(rows.fans.neighbor[rows.fans.node == one].ravel())
        assert (other in reached) == (not hidden), hidden


# ---- The step ----


@pytest.mark.parametrize("walls", ["no flux", "an exit", "Dirichlet"])
def test_with_the_positive_fan_ordered_data_give_ordered_solutions(walls):
    """The comparison principle of a monotone scheme, on data that jump from point to point."""
    conditions = {"no flux": no_flux_bc(dimension=2), "an exit": AN_EXIT, "Dirichlet": dirichlet_bc(dimension=2)}
    solver = _solver(PositiveLaplacianWithAdvectionFans(), conditions[walls])
    count = solver.n_points
    density = np.ones((NT + 1, count))
    for seed in range(4):
        rng = np.random.default_rng(seed)
        low = rng.uniform(-1.0, 1.0, count)
        high = low + rng.uniform(0.0, 1.0, count) * (rng.random(count) < 0.2)
        below, above = (np.asarray(solver.solve_hjb_system(density, end, 0 * density)) for end in (low, high))
        assert (above - below).min() > -1e-9, (seed, (above - below).min())


def _own_fans_but(change, **options):
    """A solver at the 49 nodes of a grid with `_own_fans`, ``change(rows)`` in place of some of its rows."""

    def stencil(cloud):
        rows = _own_fans(cloud)
        return replace(rows, **change(rows))

    return _solver(stencil, no_flux_bc(dimension=2), (_grid_nodes(2, 7), None), **options)


def _corners(rows):
    """The five points less the product of the second differences, which is 0 on every quadratic."""
    second = np.diag([-2.0] * 7) + np.diag([1.0] * 6, 1) + np.diag([1.0] * 6, -1)
    inside = np.diag(np.any(rows.laplacian.toarray(), axis=1).astype(float))
    return {"laplacian": csr_matrix(rows.laplacian - 36 * inside @ np.kron(second, second))}


def _a_quadrant_less(rows):
    return {"fans": AdvectionFans(**{name: getattr(rows.fans, name)[1:] for name in ("node", "neighbor", "vector")})}


def _another_place(rows):
    return {"fans": replace(rows.fans, vector=2.0 * rows.fans.vector)}


def _a_positive_weight(rows):
    """At one node of the wall x = 0, the difference of second order, ``(3 u_0 - 4 u_1 + u_2) / 2h``."""
    more = csr_matrix(([3.0, -6.0, 3.0], ([3, 3, 3], [3, 10, 17])), shape=(49, 49))
    return {"normal_derivative": rows.normal_derivative + more}


def _with_hamiltonian(hamiltonian):
    return MFGProblem(
        model=Model(hamiltonian=hamiltonian, volatility=1.0),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[7, 7], boundary_conditions=AN_EXIT),
        conditions=Conditions(m_initial=lambda x: 1.0 + 0.0 * x[0], u_terminal=lambda x: 0.0, T=T),
        Nt=NT,
    )


DOOR = BoundaryConditions(
    dimension=2,
    segments=[
        BCSegment(name="door", bc_type=BCType.DIRICHLET, value=0.0, boundary="x_max", region={"y": (0.3, 0.7)}),
        REST,
    ],
)
A_FLUX = BoundaryConditions(dimension=2, segments=[BCSegment(name="rest", bc_type=BCType.NO_FLUX, value=0.3)])
CONGESTION = CongestionHamiltonian(QuadraticControlCost(), congestion_factor=lambda m: 1.0 + m)

#: A node of the cloud, and an obstacle nearer to it than the margin.
NODE = _cloud(7)[0][5]


def _beside_the_node(x):
    return np.hypot(x[0] - NODE[0] - 0.05, x[1] - NODE[1]) - 0.03


def _crowded_wall():
    """The cloud, 24 more points on y = 0 and a node just above them."""
    points, boundary = _cloud(7)
    wall = np.c_[0.52 + np.linspace(-5e-4, 5e-4, 24), np.zeros(24)]
    return np.vstack([[[0.52, 1.5e-4]], points, wall]), np.r_[boundary + 1, len(points) + 1 + np.arange(24)]


NOT_MONOTONE = {
    "a slope": (
        lambda: _solver(PositiveLaplacianWithAdvectionFans(), neumann_bc(dimension=2, value=0.3)),
        "neumann datum",
    ),
    "a slope in time": (
        lambda: _solver(PositiveLaplacianWithAdvectionFans(), neumann_bc(dimension=2, value=lambda t, x: t)),
        "neumann datum",
    ),
    "a flux": (lambda: _solver(PositiveLaplacianWithAdvectionFans(), A_FLUX), "no_flux datum"),
    "Robin": (
        lambda: _solver(PositiveLaplacianWithAdvectionFans(), robin_bc(0.0, alpha=1.0, beta=1.0, dimension=2)),
        "robin",
    ),
    "a door in a reflecting face": (lambda: _solver(PositiveLaplacianWithAdvectionFans(), DOOR), "door"),
    "a periodic axis": (
        lambda: _solver(PositiveLaplacianWithAdvectionFans(), no_flux_bc(dimension=2), periodic=(0,)),
        "periodic",
    ),
    "a reflecting curve": (
        lambda: _solver(PositiveLaplacianWithAdvectionFans(), _boundary_conditions("a disc", 2), _disc_cloud(11)),
        "off the faces of an axis-aligned box",
    ),
    "an obstacle beside a reflecting face": (
        lambda: _solver(PositiveLaplacianWithAdvectionFans(obstacle_sdf=lambda x: 1.0 + 0.0 * x[0])),
        "obstacle",
    ),
    "a node whose neighbours all lie on its wall": (
        lambda: _solver(PositiveLaplacianWithAdvectionFans(), no_flux_bc(dimension=2), _crowded_wall()),
        "no mirror row",
    ),
    "a node with no fan": (
        lambda: _solver(PositiveLaplacianWithAdvectionFans(theta0_deg=80, widened_caps_deg=())),
        "no fan",
    ),
    "another cost": (
        lambda: _solver(
            PositiveLaplacianWithAdvectionFans(), problem=_with_hamiltonian(SeparableHamiltonian(L1ControlCost()))
        ),
        "L1ControlCost",
    ),
    "another Hamiltonian": (
        lambda: _solver(PositiveLaplacianWithAdvectionFans(), problem=_with_hamiltonian(CONGESTION)),
        "Congestion",
    ),
    "a caller's Laplacian with a negative weight": (lambda: _own_fans_but(_corners), "laplacian"),
    "a caller's fan that leaves a quadrant out": (lambda: _own_fans_but(_a_quadrant_less), "fans"),
    "a caller's ray to another place than its neighbour": (lambda: _own_fans_but(_another_place), "fans"),
    "a caller's row at a wall with a positive weight": (
        lambda: _own_fans_but(_a_positive_weight),
        "normal_derivative",
    ),
    "a node hidden from itself with JointSOCP": (
        lambda: _solver(
            JointSOCP(
                TaylorLeastSquares(delta=0.75, obstacle_sdf=_beside_the_node, visibility_margin=0.03),
                allow_relaxed_rows=True,
            )
        ),
        "visibility_margin",
    ),
}


@pytest.mark.parametrize("case", NOT_MONOTONE)
def test_what_would_lose_the_monotone_rows_is_refused(case):
    build, named = NOT_MONOTONE[case]
    with pytest.raises(ValueError, match=named):
        build()


# ---- The drift up to which a step under JointSOCP is monotone ----


def test_the_critical_drift_is_the_least_over_the_edges_and_the_directions():
    """D L_j / |D_j| with |D_j| the length over the axes, here 0.5 * 1 / 5. A negative weight has the wrong sign at no
    drift."""

    def critical(lap):
        grad = [[0.0, 3.0, 0.0, 1.0], [0.0, 4.0, 1.0, 0.0]]
        rows = [csr_matrix(np.vstack([row, np.zeros((3, 4))])) for row in (lap, *grad)]
        return critical_drift_for_dmp(rows[0], rows[1:], 0.5, interior_indices=[0])

    assert critical([-6.0, 1.0, 2.0, 3.0]) == pytest.approx(0.1)
    assert critical([-4.0, 1.0, -1.0, 4.0]) == pytest.approx(-0.5)


def test_an_m_matrix_is_told_from_the_others():
    def checked(rows, **options):
        return verify_assembled_m_matrix(csr_matrix(np.array(rows, dtype=float)), **options)["is_m_matrix"]

    assert checked([[2, -1], [-1, 2]])
    assert not checked([[2, 1], [-1, 2]]), "a positive entry off the diagonal"
    assert not checked([[1, -2], [0, 1]]), "a row that its diagonal does not dominate"
    assert not checked([[0, 0], [-1, 2]]), "a diagonal of 0"
    assert checked([[2, 1], [-1, 2]], interior_indices=[1])


def test_a_drift_past_the_critical_one_is_reported(mfg_caplog):
    """On equal steps h a row is u'' ~ (1, -2, 1) / h^2 and u' ~ (-1, 0, 1) / 2h, so the matrix of a step is an M-matrix up
    to |alpha| = min sigma^2 / h, over the interior nodes. A linear u has the drift -slope / lambda."""
    points = _grid_nodes(1, 11)
    x = points[:, 0]
    critical = (_sigma(x[None, 1:-1]) ** 2).min() * 10
    logger = "mfgarchon.alg.numerical.hjb_solvers.hjb_gfdm"
    for share, sign in ((0.99, 1), (0.99, -1), (1.01, 1), (1.01, -1)):
        slope = sign * share * LAM * critical
        walls = dirichlet_bc(dimension=1, value=lambda t, x, slope=slope: slope * x[0])
        problem = MFGProblem(
            model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=LAM)), volatility=_sigma),
            domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=walls),
            conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=1e-3),
            Nt=1,
        )
        stencil = JointSOCP(TaylorLeastSquares(delta=0.11), check_dmp=True)
        solver = HJBGFDMSolver(problem, collocation_points=points, stencil=stencil)
        matrix = solver.assemble_hjb_iteration_matrix(np.full((11, 1), slope))
        assert verify_assembled_m_matrix(matrix, np.arange(1, 10))["is_m_matrix"] == (share < 1), (share, sign)
        mfg_caplog.clear()
        with mfg_caplog.at_level(logging.WARNING, logger=logger):
            solver.solve_hjb_system(np.ones((2, 11)), slope * x, np.zeros((2, 11)))
        assert any("DMP not guaranteed" in m for m in mfg_caplog.messages) == (share > 1), (share, sign)
