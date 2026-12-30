"""#1885: the inner HJB stop, ``||F_n(u)|| <= tau_n``, at the stop's own level.

CONVENTIONS.md § *The measure*, *What a tolerance bounds*, states the stop; #1885 plan v1.3 (approved in 7575160952),
section 6, names these pins. With ``||.||`` the problem's measure's L2 norm, ``osc v = ||v - mean v||`` and ``P`` the rows
that hold the PDE,

    tau_n = rtol (osc U^{n+1} + dt osc_P F_n(U^{n+1})) / T + rho_n,
    rho_n = 100 eps (||U^{n+1} - c|| + dt ||F_n(U^{n+1})||) / dt,

c being the mean of ``U^{n+1} - dt H(x, 0, m)`` in FDM's and GFDM's Newton steps, and 0 where a wall is Dirichlet and on the
other paths.

- **The hand oracle** (pin 8, an external oracle): the weights are written by hand, ``h`` inside and ``h/2`` at the two
  walls of the unit interval, ``h^2``, ``h^2/2`` and ``h^2/4`` inside, on an edge and at a corner of the unit square, and
  ``1/n`` on a point set; ``P`` from plan v1.2's table; ``T = 1/2``, so a lost ``/T`` is seen. On each path the bound the
  owner returns is the hand one, at the ``U^{n+1}`` the step was solved from, less c in ``rho_n``; every norm the stop
  reads is the hand norm; the accepted read is under the hand bound and the first read above it.
- **The gauge and the scale** (pin 1): at a step's ``U^{n+1}`` and ``F_n(U^{n+1})``, on every path and BC kind, the
  bound's relative part is unchanged when a constant is added to ``U^{n+1}`` and its ``-c`` to ``F_n`` on ``P``, and
  scales by ``s`` under ``(sU, sF)``, as ``rho_n`` does.
- **The gauge of the answer** (#3183): GFDM's ``u`` from ``u_T + c`` is its ``u`` from ``u_T``, plus ``c``.
- **The degenerate step** (pin 6): both oscillations vanish, so ``tau_n = rho_n``, and the step still stops. Where a wall
  holds another value than a constant ``U^{n+1}``, rounding is above ``rho_n``, and the step stops at rounding, but not
  short of it when u also holds a large constant (#3259).
- **The exit over a short horizon** (#3286): above 1-D an accepted step has the walls' values, on Newton's path and on the
  fixed point's.
- **The fixed point's walls** (pin 9): the norm the fixed point hands its solver, applied to ``G(u) - u``, is Newton's
  ``||F_n(u)||``, on Dirichlet walls as on ``P``.
- **The weak form** (#3065): the bound, the norm and the correction the step ends at are the hand ones, with
  ``delta / dt`` in the residual's place, and a solve in other units of u gives the same answer.
- **The contracts** (pin 10): the tolerance's refusal of an infinite value on each of its five readers, ``rows``,
  GFDM's measure, and the generic solvers' bound per solve.
- Every comparison here passes ``abs=0``: ``pytest.approx`` given only ``rel`` keeps an absolute tolerance of 1e-12,
  under which rho_n, about 1e-13 on these cases, cannot be seen.
- **A fine 1-D grid** (the ``fixed`` fragment): below a spacing of 1e-12 the 1-D step measured its residual with a
  spacing of 1.0; the norm it reads on a grid of spacing 5e-13 is the hand one.
- **GFDM's measure on a grid of 7 by 11 nodes over [0, 1] x [0, 2]**: each node's weight is its two axes' hand
  weights, which a square grid cannot tell from the weights read in F order.
- **The outer Newton phase's norm**: each norm it records is the hand space-time L2 of the residual it read.
"""

from __future__ import annotations

from itertools import pairwise

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fem import HJBFEMSolver
from mfgarchon.alg.numerical.hjb_solvers import base_hjb, hjb_gfdm
from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
from mfgarchon.alg.numerical.hjb_solvers.hjb_gfdm import HJBGFDMSolver
from mfgarchon.alg.numerical.meshless_galerkin.hjb_solver import MeshlessGalerkinHJBSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_problem import SpatialMeasure
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, dirichlet_bc, mixed_bc, neumann_bc, no_flux_bc
from mfgarchon.geometry.meshes.mesh_1d import Mesh1D
from mfgarchon.utils.numerical import nonlinear_solvers as nls

pytestmark = pytest.mark.filterwarnings("ignore:initial density mass")

EPS = np.finfo(float).eps
KINDS = ("no-flux", "neumann", "dirichlet", "periodic", "mixed")


def _bc(kind: str, dim: int, g: float = 0.5):
    if kind == "no-flux":
        return no_flux_bc(dimension=dim)
    if kind == "neumann":
        return neumann_bc(value=g, dimension=dim)
    if kind == "dirichlet":
        return dirichlet_bc(value=g, dimension=dim)
    if kind == "periodic":
        return None  # the grid declares every axis periodic (#3125)
    left = BCSegment(name="L", bc_type=BCType.DIRICHLET, value=g, boundary="x_min")
    return mixed_bc([left], dimension=dim, default_bc=BCType.NEUMANN, default_value=0.0)


def _problem(dim: int, n: int, bc, *, T: float = 1.0, Nt: int = 4, potential=None, length: float = 1.0) -> MFGProblem:
    k = 2 * np.pi if bc is None else np.pi  # a whole wave on an axis that wraps, so the two ends agree

    def cosines(t, x):
        return sum(np.cos(np.pi * np.asarray(x[i], dtype=float)) for i in range(dim))

    return MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(
                control_cost=QuadraticControlCost(control_cost=1.0),
                coupling=lambda m: np.asarray(m),
                coupling_dm=lambda m: np.ones_like(np.asarray(m)),
                potential=cosines if potential is None else potential,
            ),
            volatility=0.3,
        ),
        domain=TensorProductGrid(
            bounds=[(0.0, length)] * dim,
            Nx_points=[n] * dim,
            boundary_conditions=bc,
            periodic_dims=tuple(range(dim)) if bc is None else None,
        ),
        conditions=Conditions(
            u_terminal=lambda x: 0.1 * sum(np.cos(k * np.asarray(x[i], dtype=float)) for i in range(dim)),
            m_initial=lambda x: 1.0 + 0.0 * np.asarray(x[0], dtype=float),
            T=T,
        ),
        Nt=Nt,
    )


def _nodes(problem: MFGProblem) -> np.ndarray:
    shape = tuple(problem.geometry.get_grid_shape())
    return np.asarray(problem.geometry.get_spatial_grid(), dtype=float).reshape(-1, len(shape))


def _solver(path: str, problem: MFGProblem, points=None):
    if path.startswith("fdm"):
        return HJBFDMSolver(problem, solver_type="fixed_point" if "fixed_point" in path else "newton")
    extra = {"use_ghost_nodes": True} if path == "gfdm_ghost_nodes" else {}
    return HJBGFDMSolver(
        problem,
        collocation_points=problem.geometry.get_collocation_points() if points is None else points,
        **extra,
    )


def _solve(path: str, problem: MFGProblem, solver, points=None) -> np.ndarray:
    """The HJB alone, with a density that is not uniform, at the grid's nodes or at GFDM's ``points``."""
    shape = tuple(problem.geometry.get_grid_shape())
    nodes = _nodes(problem) if points is None else np.asarray(points, dtype=float)
    # A whole wave on axes that wrap, so the two ends agree
    k, tilt = (2 * np.pi, np.sin(2 * np.pi * nodes[:, 0])) if problem.geometry.get_periods() else (np.pi, nodes[:, 0])
    terminal = 0.1 * np.cos(k * nodes).sum(axis=1) + 0.05 * tilt
    density = np.broadcast_to(1.0 + 0.5 * tilt, (problem.Nt + 1, nodes.shape[0])).copy()
    if path.startswith("gfdm"):
        return solver.solve_hjb_system(M_density=density, U_terminal=terminal, U_coupling_prev=np.zeros_like(density))
    return solver.solve_hjb_system(
        M_density=density.reshape(problem.Nt + 1, *shape),
        U_terminal=terminal.reshape(shape),
        U_coupling_prev=np.zeros((problem.Nt + 1, *shape)),
    )


# ------------------------------------------------------------------------------------------------- the hand oracle


def _hand_weights(dim: int, n: int) -> np.ndarray:
    h = 1.0 / (n - 1)
    axis = np.full(n, h)
    axis[[0, -1]] = h / 2
    return axis if dim == 1 else np.outer(axis, axis).ravel()


def _hand_l2(f, w):
    return float(np.sqrt(np.sum(w * np.square(f))))


def _hand_osc(f, w, rows):
    w = np.where(rows, w, 0.0)
    return float(np.sqrt(np.sum(w * np.square(f - np.sum(w * f) / np.sum(w)))))


def _hand_bound(u, f, w, rows, *, rtol, dt, T, c=0.0):
    relative = rtol * (_hand_osc(u, w, np.ones_like(rows)) + dt * _hand_osc(f, w, rows)) / T
    return relative + 100 * EPS * (_hand_l2(u - c, w) + dt * _hand_l2(f, w)) / dt


ORACLE = {  # path: (dimension, nodes per axis); every one under no-flux
    "fdm_1d": (1, 11),
    "fdm_nd_newton": (2, 7),
    "fdm_nd_fixed_point": (2, 7),
    "gfdm": (2, 7),
    "gfdm_point_set": (2, 7),
}


@pytest.mark.parametrize("path", list(ORACLE))
def test_the_bound_and_the_norm_the_stop_reads_are_the_hand_ones(path, monkeypatch):
    dim, n = ORACLE[path]
    T, Nt = 0.5, 16  # dt = 1/32; at dt = 1/8 the n-D fixed point diverges on this case
    problem = _problem(dim, n, no_flux_bc(dimension=dim), T=T, Nt=Nt)
    dt, nodes, points = T / Nt, _nodes(problem), None
    weights = _hand_weights(dim, n)
    if path == "gfdm_point_set":  # the grid's nodes and one more point: not the grid's nodes, so weighted 1/n
        nodes = points = np.vstack([nodes, [[0.41, 0.53]]])
        weights = np.full(nodes.shape[0], 1.0 / nodes.shape[0])
    edge = np.any(np.isclose(nodes, 0.0) | np.isclose(nodes, 1.0), axis=1)
    rows = ~edge if path.startswith("gfdm") else np.ones(nodes.shape[0], dtype=bool)  # GFDM replaces its edge rows
    running = np.cos(np.pi * nodes).sum(axis=1) + 1.0 + 0.5 * nodes[:, 0]  # V + m, which is -H(x, 0, m)

    events: list[tuple] = []
    bound, norm = base_hjb.hjb_step_threshold, base_hjb.hjb_residual_norm

    def recorded_bound(rtol, measure, u_next, residual, pde_rows, prob):
        tau = bound(rtol, measure, u_next, residual, pde_rows, prob)
        events.append(("bound", np.array(u_next, dtype=float).ravel(), np.array(residual, dtype=float).ravel(), tau))
        return tau

    def recorded_norm(residual, measure):
        value = norm(residual, measure)
        events.append(("read", np.array(residual, dtype=float).ravel(), value))
        return value

    for module in (base_hjb, hjb_gfdm):
        monkeypatch.setattr(module, "hjb_step_threshold", recorded_bound)
        monkeypatch.setattr(module, "hjb_residual_norm", recorded_norm)
    U = np.asarray(_solve(path, problem, _solver(path, problem, points), points), dtype=float).reshape(Nt + 1, -1)
    monkeypatch.undo()

    if path.startswith("gfdm"):
        # GFDM reads U^{n+1}, then the constant field c0, and then forms the bound: the first read is the step's
        for i in [i for i, event in enumerate(events) if event[0] == "bound"]:
            events[i - 2 : i + 1] = [events[i], events[i - 2], None]
        events = [event for event in events if event is not None]
    steps = []
    for event in events:
        if event[0] == "bound":
            steps.append((event, []))
        else:
            steps[-1][1].append(event)
    assert len(steps) == Nt, f"{path}: {len(steps)} bounds for {Nt} steps"
    for k, ((_, u_next, residual, tau), reads) in enumerate(steps):
        level = Nt - 1 - k
        c = 0.0 if path == "fdm_nd_fixed_point" else np.mean(U[level + 1] + dt * running)
        np.testing.assert_allclose(
            u_next, U[level + 1] - c, rtol=0, atol=1e-15, err_msg=f"{path}: step {level}'s bound"
        )
        hand = _hand_bound(U[level + 1], residual, weights, rows, rtol=1e-6, dt=dt, T=T, c=c)
        assert tau == pytest.approx(hand, rel=1e-12, abs=0), (
            f"{path}: step {level}'s bound {tau:.6e}, by hand {hand:.6e}"
        )
        assert len(reads) >= 2, f"{path}: step {level} read {len(reads)} norms; the case would not discriminate"
        for _, r, value in reads:
            assert value == pytest.approx(_hand_l2(r, weights), rel=1e-12, abs=0), (
                f"{path}: a read is not the hand norm"
            )
        assert _hand_l2(reads[-1][1], weights) <= hand, f"{path}: step {level} accepted a read above the bound"
        assert _hand_l2(reads[0][1], weights) > hand, f"{path}: step {level}'s first read was already under it"
        if path in ("fdm_1d", "fdm_nd_fixed_point"):  # every read is a stop's: the one before the last was above
            assert _hand_l2(reads[-2][1], weights) > hand, f"{path}: step {level} stopped one read late"


# --------------------------------------------------------------------------------------- the gauge and the scale


class _Captured(BaseException):
    def __init__(self, *values):
        self.values = values


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("path", ["fdm_1d", "fdm_nd_newton", "fdm_nd_fixed_point", "gfdm", "gfdm_ghost_nodes"])
def test_the_bounds_relative_part_has_the_gauge_and_the_scale_of_u(path, kind, monkeypatch):
    dim, n = (1, 11) if path == "fdm_1d" else (2, 9)
    problem = _problem(dim, n, _bc(kind, dim))

    def spy(rtol, measure, u_next, residual, pde_rows, prob):
        raise _Captured(measure, np.asarray(u_next, dtype=float), np.asarray(residual, dtype=float), pde_rows, prob)

    monkeypatch.setattr(base_hjb, "hjb_step_threshold", spy)
    monkeypatch.setattr(hjb_gfdm, "hjb_step_threshold", spy)
    with pytest.raises(_Captured) as captured:
        _solve(path, problem, _solver(path, problem))
    monkeypatch.undo()
    measure, u, f, rows, prob = captured.value.values
    on_p = np.ones_like(u, dtype=bool) if rows is None else np.asarray(rows, dtype=bool).reshape(u.shape)

    def parts(u_, f_):
        floor = base_hjb.hjb_step_threshold(0.0, measure, u_, f_, rows, prob)
        return base_hjb.hjb_step_threshold(1e-6, measure, u_, f_, rows, prob) - floor, floor

    relative, floor = parts(u, f)
    c, s = 1e4, 0.01
    shifted, _ = parts(u + c, f - c * on_p)
    scaled, scaled_floor = parts(s * u, s * f)
    assert shifted == pytest.approx(relative, rel=1e-8, abs=0), f"{path}, {kind}: a constant moved the relative part"
    assert scaled == pytest.approx(s * relative, rel=1e-12, abs=0), (
        f"{path}, {kind}: the relative part did not scale with U"
    )
    assert scaled_floor == pytest.approx(s * floor, rel=1e-12, abs=0), f"{path}, {kind}: rho did not scale with U"


def test_a_constant_in_the_terminal_cost_only_adds_itself_to_gfdms_answer(monkeypatch):
    """The equation reads u through its derivatives alone, so U[u_T + c] = U[u_T] + c, up to what the stop allows without
    c, T max tau_n. A step that keeps c in its unknown, or in its bound's floor alone, returns a u further off than that
    and reports no failure: in the first c's rounding times the diffusion's 4 D / h^2 is in the residual, and in the second
    the bound grows with c."""
    T, Nt, x = 1.0, 20, np.linspace(0.0, 1.0, 201)
    problem = _problem(1, x.size, no_flux_bc(dimension=1), T=T, Nt=Nt, potential=lambda t, x: 0.0 * np.asarray(x[0]))
    bounds, owner = [], base_hjb.hjb_step_threshold
    monkeypatch.setattr(hjb_gfdm, "hjb_step_threshold", lambda *a: bounds.append(owner(*a)) or bounds[-1])

    def answer(c):
        solver = HJBGFDMSolver(problem, collocation_points=x[:, None])
        return solver.solve_hjb_system(
            M_density=np.ones((Nt + 1, x.size)),
            U_terminal=0.1 * np.cos(np.pi * x) + c,
            U_coupling_prev=np.zeros((Nt + 1, x.size)),
            volatility=2.0,
        )

    c, without = 1e8, answer(0.0)
    allowed = T * max(bounds)
    off = np.sqrt(np.mean((answer(c) - c - without) ** 2, axis=1)).max()
    assert off <= allowed, f"u_T + {c:g} moved u by {off / allowed:.3g} of what the stop allows"


# ----------------------------------------------------------------------------------------- the degenerate step


def test_a_step_whose_oscillations_vanish_stops_on_the_arithmetics_floor(monkeypatch):
    """The HJB alone with a fixed density, no coupling, a zero terminal cost and a constant source ``c``: H vanishes at
    grad u = 0, F_n is -c on every row at U^{n+1}, and both oscillations vanish, so tau_n is rho_n alone. Each step
    stops after one Newton step, and U = c (T - t). With rho dropped the bound is 0, which no step reaches."""
    # c is not a binary fraction, so the step leaves a rounding residual; dt c is under the 1-D step cap (#3076)
    c, T, Nt = 1e2 / 3, 1.0, 10
    problem = MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(
                control_cost=QuadraticControlCost(control_cost=1.0), potential=lambda t, x: c + 0.0 * np.asarray(x[0])
            ),
            volatility=0.3,
        ),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(u_terminal=lambda x: 0.0 * np.asarray(x[0]), m_initial=lambda x: 1.0 + 0.0 * x[0], T=T),
        Nt=Nt,
    )
    reads, norm = [], base_hjb.hjb_residual_norm
    monkeypatch.setattr(base_hjb, "hjb_residual_norm", lambda r, m: reads.append(norm(r, m)) or reads[-1])
    U = HJBFDMSolver(problem).solve_hjb_system(
        M_density=np.ones((Nt + 1, 21)), U_terminal=np.zeros(21), U_coupling_prev=np.zeros((Nt + 1, 21))
    )
    t = np.linspace(0.0, T, Nt + 1)
    np.testing.assert_allclose(U, np.broadcast_to((c * (T - t))[:, None], U.shape), rtol=1e-12, atol=0)
    assert len(reads) == 2 * Nt, f"{len(reads)} reads over {Nt} steps; each step is one Newton step"
    assert all(r > 0 for r in reads[1::2]), "a step left no rounding residual, so tau = 0 would also stop it"


@pytest.mark.parametrize(
    ("shape", "constant"),
    [
        pytest.param((21,), 0.0, id="1-D"),
        pytest.param((21, 21), 0.0, id="2-D"),
        pytest.param(
            (1001,),
            1e7,
            id="1-D, a large constant in u",
            marks=pytest.mark.filterwarnings("ignore:HJB inner Newton did not converge:RuntimeWarning"),
        ),
    ],
)
def test_a_step_from_a_constant_to_a_walls_value_is_solved(shape, constant):
    """The HJB alone, u_T = 0 and an exit that costs 1 at x = 1. The first step's tau_n is rho_n, which no iterate meets
    over the rounding of u's diffusion, so a solver that reads tau_n alone reports it as failed (#3259). u is exact by
    Cole and Hopf: w = exp(-u / sigma^2) solves the heat equation, w = 1 at T and exp(-1 / sigma^2) on the exit.

    A constant added to u_T and to the exit's cost only adds itself to u. Its rounding is above the tolerance, so the
    steps are reported, but u is the same: a stop that reads the rounding alone takes U^{n+1} for the answer."""
    d, T, Nt = len(shape), 1.0, 20
    exit_ = BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=constant + 1.0, boundary="x_max")
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=1.0),
        domain=TensorProductGrid(
            bounds=[(0.0, 1.0)] * d, Nx_points=list(shape), boundary_conditions=mixed_bc([exit_], dimension=d)
        ),
        conditions=Conditions(u_terminal=lambda x: constant, m_initial=lambda x: 1.0, T=T),
        Nt=Nt,
    )
    solver = HJBFDMSolver(problem, on_inner_failure="record")
    start = np.full((Nt + 1, *shape), constant)
    U = solver.solve_hjb_system(np.ones((Nt + 1, *shape)), start[-1], start) - constant
    assert constant or not solver.inner_solve_failures(), "a step that is solved to rounding is reported as failed"
    k = np.arange(60)
    mu = (k + 0.5) * np.pi
    x = np.linspace(0.0, 1.0, shape[0])
    for n in (0, Nt // 2):
        modes = 2 * (-1.0) ** k / mu * np.exp(-(mu**2) / 2 * (T - n * T / Nt))
        w = np.exp(-1.0) + (1 - np.exp(-1.0)) * np.cos(np.outer(x, mu)) @ modes
        got = U[n].reshape(shape[0], -1)
        np.testing.assert_allclose(got, np.broadcast_to(-np.log(w)[:, None], got.shape), rtol=0, atol=0.03)


@pytest.mark.parametrize("path", ["newton", "fixed_point"])
def test_over_a_short_horizon_an_accepted_step_has_the_exits_value(path):
    """The HJB alone, from u_T, which is between -0.2 and 0.2 on walls whose value is 0.5. tau_n bounds a rate and grows
    like 1 / T, so at this T the start is within it, and a stop that reads tau_n alone hands it back without a failure
    (#3286)."""
    problem = _problem(2, 9, dirichlet_bc(value=0.5, dimension=2), T=1e-8, Nt=1)
    terminal = problem.get_u_terminal()
    start = np.stack([terminal, terminal])
    U = HJBFDMSolver(problem, solver_type=path, relaxation=0.8).solve_hjb_system(np.ones_like(start), terminal, start)[
        0
    ]
    walls = np.concatenate([U[0], U[-1], U[:, 0], U[:, -1]])
    np.testing.assert_allclose(walls, 0.5, rtol=0, atol=1e-5)


# -------------------------------------------------------------------------------------- the fixed point's walls


def test_the_fixed_points_norm_is_newtons_on_the_walls_as_on_p(monkeypatch):
    problem = _problem(2, 9, dirichlet_bc(value=0.5, dimension=2))
    grabbed = {}

    def newton(self, F, x0, jacobian=None, converged=None, *, tolerance=None):
        grabbed["F"], grabbed["x0"] = F, np.array(x0, dtype=float)
        raise _Captured()

    def fixed_point(self, G, x0, *, tolerance=None, holds=None):
        grabbed["G"], grabbed["norm"] = G, self.norm_of
        raise _Captured()

    monkeypatch.setattr(nls.NewtonSolver, "solve", newton)
    monkeypatch.setattr(nls.FixedPointSolver, "solve", fixed_point)
    for path in ("fdm_nd_newton", "fdm_nd_fixed_point"):
        solver = _solver(path, problem)
        with pytest.raises(_Captured):
            _solve(path, problem, solver)
    monkeypatch.undo()
    nodes = _nodes(problem).reshape(9, 9, 2)
    u = grabbed["x0"] + 0.3 * np.sin(2.0 * nodes[..., 0] + nodes[..., 1])  # u - g is not 0 on the walls
    wall = np.zeros((9, 9), dtype=bool)
    wall[[0, -1], :] = wall[:, [0, -1]] = True
    assert np.abs(u - 0.5)[wall].min() > 1e-3, "the walls hold g; the case would not discriminate"
    measure = problem.spatial_measure()
    newtons = base_hjb.hjb_residual_norm(grabbed["F"](u), measure)
    step = grabbed["G"](u) - u
    assert grabbed["norm"](step) == pytest.approx(newtons, rel=1e-12, abs=0)
    every_row = base_hjb.hjb_residual_norm(-step / problem.dt, measure)  # the rival: -(G(u) - u)/dt on the walls too
    assert abs(every_row - newtons) > 1e-3 * newtons, "the walls do not separate the rival; the case is void"


# --------------------------------------------------------------------------------------------------- the weak form

WEAK_FORMS = ("P1", "P2", "meshless")


def _weak_form_solve(path: str, *, Nt: int, s: float = 1.0, **kwargs):
    """(solver, U): one HJB solve by Newton on [0, 1], u held at its terminal value at both ends. ``s`` multiplies the
    terminal data and the control cost, so U is ``s`` times the U of ``s = 1``."""

    def u_terminal(x):
        return s * (np.cos(np.pi * np.asarray(x[0], dtype=float)) + 0.5 * np.asarray(x[0], dtype=float))

    bc = dirichlet_bc(value=lambda t, x: u_terminal(x), dimension=1)
    if path == "meshless":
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
    if path == "meshless":
        solver = MeshlessGalerkinHJBSolver(problem, np.linspace(0.0, 1.0, 11)[:, None], delta=0.35)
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
    runs = [_weak_form_solve(path, Nt=2, max_newton_iterations=k, newton_tolerance=rtol) for k in range(1, 7)]
    n = runs[0][1].shape[1]
    w = _hand_weights(1, n) if path == "P1" else np.full(n, 1.0 / n)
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


@pytest.mark.parametrize("path", WEAK_FORMS)
def test_the_weak_form_newton_solve_is_the_same_in_other_units_of_u(path):
    """An absolute bound of 1e-6 on delta stopped the solve at s = 1e-6 after one correction, off a root."""
    solver, U = _weak_form_solve(path, Nt=4)
    assert not solver.inner_solve_failures()
    for s in (1e-6, 1e6):
        assert np.abs(_weak_form_solve(path, Nt=4, s=s)[1] / s - U).max() < 1e-10


# --------------------------------------------------------------------------------------------------- the contracts


def _readers(problem):
    nodes = _nodes(problem)
    terminal = np.zeros(nodes.shape[0])
    density = np.ones((problem.Nt + 1, nodes.shape[0]))
    return {
        "HJBFDMSolver": lambda tol: HJBFDMSolver(problem, newton_tolerance=tol).newton_tolerance,
        "HJBGFDMSolver": lambda tol: (
            HJBGFDMSolver(
                problem,
                collocation_points=problem.geometry.get_collocation_points(),
                newton_tolerance=tol,
            ).newton_tolerance
        ),
        "solve_hjb_timestep_newton": lambda tol: base_hjb.solve_hjb_timestep_newton(
            terminal, terminal, density[0], problem, max_newton_iterations=0, newton_tolerance=tol, t_idx_n=0
        ),
        "solve_hjb_system_backward": lambda tol: base_hjb.solve_hjb_system_backward(
            density, terminal, density * 0.0, problem, max_newton_iterations=1, newton_tolerance=tol
        ),
        "WeakFormHJBSolver": lambda tol: _weak_form_solve("P1", Nt=1, newton_tolerance=tol),
    }


@pytest.mark.parametrize(
    "reader",
    [
        "HJBFDMSolver",
        "HJBGFDMSolver",
        "solve_hjb_timestep_newton",
        "solve_hjb_system_backward",
        "WeakFormHJBSolver",
    ],
)
def test_each_reader_of_the_tolerance_refuses_it_by_its_one_owner(reader):
    problem = _problem(1, 11, no_flux_bc(dimension=1))
    with pytest.raises(ValueError, match="newton_tolerance"):
        _readers(problem)[reader](float("inf"))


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


def test_gfdm_weighs_the_grids_nodes_by_the_problem_and_a_point_set_by_one_over_n():
    problem = _problem(1, 11, no_flux_bc(dimension=1))
    points = problem.geometry.get_collocation_points()
    in_order = HJBGFDMSolver(problem, collocation_points=points)._measure
    np.testing.assert_array_equal(in_order.weights, np.asarray(problem.spatial_measure().weights).ravel())
    shuffled = HJBGFDMSolver(problem, collocation_points=points[np.random.default_rng(3).permutation(11)])._measure
    np.testing.assert_array_equal(shuffled.weights, np.full(11, 1.0 / 11))
    # A grid whose axes differ in node count and length: each node's weight is its two axes' hand weights. On a square
    # grid the weights are symmetric, so reading them in F order is not seen.
    wide = MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)), volatility=0.3
        ),
        domain=TensorProductGrid(
            bounds=[(0.0, 1.0), (0.0, 2.0)], Nx_points=[7, 11], boundary_conditions=no_flux_bc(dimension=2)
        ),
        conditions=Conditions(u_terminal=lambda x: 0.0 * x[0], m_initial=lambda x: 1.0 + 0.0 * x[0], T=1.0),
        Nt=4,
    )
    points = wide.geometry.get_collocation_points()

    def axis_weight(v, length, n):
        return np.where(np.isclose(v, 0.0) | np.isclose(v, length), length / (n - 1) / 2, length / (n - 1))

    hand = axis_weight(points[:, 0], 1.0, 7) * axis_weight(points[:, 1], 2.0, 11)
    weighed = HJBGFDMSolver(wide, collocation_points=points, delta=1.0)._measure
    np.testing.assert_allclose(weighed.weights, hand, rtol=1e-14, atol=0)


def test_the_outer_newton_phases_norm_is_the_packed_residuals_space_time_l2(monkeypatch):
    """Each norm the outer Newton phase records is the hand one of the residual it read: ``hypot`` of
    ``sqrt(dt sum_n sum_i w_i F_U[n, i]^2)`` and the same of ``F_M``, with the hand weights."""
    from mfgarchon.alg.numerical.coupling import newton_mfg_solver
    from mfgarchon.alg.numerical.coupling.newton_mfg_solver import NewtonMFGSolver
    from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver

    read = []

    class Recording(nls.NewtonSolver):
        def run(self, F, x0, jacobian=None):
            run = super().run(F, x0, jacobian)
            accept = run.accept

            def recording_accept(F_current):
                read.append(np.array(F_current, dtype=float, copy=True))
                return accept(F_current)

            run.accept = recording_accept
            return run

    monkeypatch.setattr(newton_mfg_solver, "NewtonSolver", Recording)
    n, T, Nt = 6, 0.15, 3
    problem = _problem(1, n, no_flux_bc(dimension=1), T=T, Nt=Nt)
    solver = NewtonMFGSolver(
        problem, HJBFDMSolver(problem), FPFDMSolver(problem), picard_warmup=2, newton_max_iterations=3, line_search=True
    )
    solver.solve(max_iterations=5, tolerance=1e-10, verbose=False)
    assert read, "the outer Newton phase never ran"
    assert len(read) == len(solver.newton_residuals)
    weights, dt = _hand_weights(1, n), T / Nt

    def space_time(F):
        return np.sqrt(dt * np.sum(weights * np.square(F)))

    for k, (F, recorded) in enumerate(zip(read, solver.newton_residuals, strict=True)):
        F_U, F_M = solver.mfg_residual.unpack_state(F)
        hand = float(np.hypot(space_time(F_U), space_time(F_M)))
        assert recorded == pytest.approx(hand, rel=1e-12, abs=0), f"read {k}: {recorded!r}, by hand {hand!r}"


# On this grid, spacing 5e-13, the step's matrix has a condition number of 5.6e16, past 1/eps, and its solve warns
# that the matrix is exactly singular. The pin reads the residual at the step's start, before that solve.
@pytest.mark.filterwarnings("ignore:Matrix is exactly singular")
def test_a_1d_grid_finer_than_1e_12_is_measured_by_its_weights():
    n, length = 11, 5e-12
    problem = _problem(1, n, no_flux_bc(dimension=1), length=length)
    x = np.linspace(0.0, length, n)
    U, M = 0.1 * np.cos(np.pi * x / length), 1.0 + 0.5 * x / length
    bc = problem.geometry.get_boundary_conditions()  # without one, no face is governed (#3125)
    F = np.asarray(base_hjb.compute_hjb_residual(U.copy(), U, M, problem, bc=bc), dtype=float)
    _, _, read = base_hjb.newton_hjb_step(U.copy(), U, U, M, problem, bc=bc)
    h = length / (n - 1)
    weights = np.full(n, h)
    weights[[0, -1]] = h / 2
    assert read == pytest.approx(_hand_l2(F, weights), rel=1e-12, abs=0)
    assert _hand_l2(F, weights) < 1e-5 * float(np.linalg.norm(F)), "a spacing of 1.0 would read the same norm"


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
