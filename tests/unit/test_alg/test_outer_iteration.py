"""The coupled iterations: which pair a solve returns, when it calls it converged, and what stops it.

FixedPointIterator and NewtonMFGSolver run in `CoupledDriver`; GraphMFGSolver, RegimeSwitchingIterator and
MultiPopulationIterator each have a loop of their own, so a fact that a loop decides has a row for each.
FictitiousPlayIterator takes FixedPointIterator's path with another damping (`test_harmonic_is_fictitious_play_2415.py`).
"""

from __future__ import annotations

import functools
import io
import logging
import sys
import warnings

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling import FictitiousPlayIterator, FixedPointIterator, NewtonMFGSolver
from mfgarchon.alg.numerical.coupling.coupled_result import MassInvariant
from mfgarchon.alg.numerical.coupling.fixed_point_utils import FPOutputRule
from mfgarchon.alg.numerical.coupling.graph_coupling import AdjacencyCoupling, LaplacianCoupling
from mfgarchon.alg.numerical.coupling.graph_mfg_solver import GraphMFGSolver
from mfgarchon.alg.numerical.coupling.mfg_residual import MFGResidual
from mfgarchon.alg.numerical.coupling.multi_population_iterator import MultiPopulationIterator
from mfgarchon.alg.numerical.coupling.regime_switching_iterator import RegimeSwitchingIterator
from mfgarchon.alg.numerical.coupling.source_composition import compose_hjb_source
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver, FPParticleSolver
from mfgarchon.alg.numerical.gfdm_components import TaylorLeastSquares
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver, HJBGFDMSolver, InnerNewton
from mfgarchon.alg.numerical.hjb_solvers.base_hjb import InnerSolveFailure
from mfgarchon.config.damping import DampingPolicy
from mfgarchon.core.coupling_costs import InteractionCost, PotentialCost
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.multi_population import MultiPopulationProblem
from mfgarchon.core.regime_switching import RegimeSwitchingConfig
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import dirichlet_bc, no_flux_bc
from mfgarchon.operators.interaction.kernels import RadialKernel
from mfgarchon.utils.mfg_logging import configure_logging, get_logger
from mfgarchon.utils.mfg_logging.logger import MFGLogger
from mfgarchon.utils.solver_result import SolverResult
from mfgarchon.visualization.extract import extract_graph_trajectories

COMPONENT_ROUTES = ["Graph", "RegimeSwitching", "MultiPopulation"]
ROUTES = ["FixedPoint", "Newton", *COMPONENT_ROUTES]
#: Newton's row runs its warm-up, which is FixedPoint's sweep; this one runs its Newton phase from the start.
NEWTON_PHASE = "Newton phase"
UNCOUPLED = np.zeros((2, 2))
EXCHANGE = np.array([[-0.5, 0.5], [0.5, -0.5]])


@pytest.fixture(autouse=True)
def _quiet():
    """The fixtures are coarse and stop early, and the library says so."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            yield
        finally:
            logging.disable(logging.NOTSET)


def _problem(
    centre=0.3, *, n=11, nt=5, T=0.3, coupling=1.0, mass=1.0, rate=None, grid=TensorProductGrid, **sources
) -> MFGProblem:
    """A bump of mass ``mass`` at ``centre`` on [0, 1], walls that nothing crosses, and the cost ``coupling * m``."""
    x = np.linspace(0.0, 1.0, n)
    scale = mass / np.trapezoid(np.exp(-40 * (x - centre) ** 2), x)
    return MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(
                QuadraticControlCost(control_cost=1.0), coupling=lambda m: coupling * m, coupling_dm=lambda m: coupling
            ),
            volatility=0.3,
            discount_rate=rate,
        ),
        domain=grid(bounds=[(0.0, 1.0)], Nx_points=[n], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(
            m_initial=lambda x: scale * np.exp(-40 * (x[0] - centre) ** 2), u_terminal=lambda x: 3.0 * x[0], T=T
        ),
        Nt=nt,
        **sources,
    )


def _problems(route, **kw) -> list[MFGProblem]:
    if route == NEWTON_PHASE:  # its Jacobian is one evaluation of the map per unknown
        kw = {"n": 6, "nt": 2, **kw}
    return [_problem(c, **kw) for c in ((0.3, 0.7) if route in COMPONENT_ROUTES else (0.3,))]


def _solve(
    route, problems, hjbs=None, fps=None, *, sweeps=4, tolerance=1e-12, exchange=UNCOUPLED, damping=None, **kw
) -> SolverResult:
    """One solve of ``route``. ``exchange`` is the generator between the components, zero unless given."""
    hjbs = hjbs or [HJBFDMSolver(p) for p in problems]
    fps = fps or [FPFDMSolver(p) for p in problems]
    if route == "FixedPoint":
        solver = FixedPointIterator(problems[0], hjbs[0], fps[0], damping=damping or DampingPolicy.constant(0.5))
        return solver.solve(max_iterations=sweeps, tolerance=tolerance, verbose=False, **kw)
    if route in ("Newton", NEWTON_PHASE):
        kw.setdefault("picard_warmup", 0 if route == NEWTON_PHASE else max(sweeps, 0))
        bounds = {name: kw.pop(name) for name in ("picard_warmup", "newton_max_iterations") if name in kw}
        solver = NewtonMFGSolver(problems[0], hjbs[0], fps[0], damping=damping or DampingPolicy.constant(0.5), **bounds)
        return solver.solve(max_iterations=sweeps, tolerance=tolerance, verbose=False, **kw)
    budget = {"max_iterations": sweeps, "tolerance": tolerance}
    if route == "Graph":
        adjacency = AdjacencyCoupling(np.where(np.eye(len(problems)) > 0, 0.0, exchange))
        return GraphMFGSolver(problems, adjacency, hjbs, fps, damping=damping, **budget).solve()
    if route == "RegimeSwitching":
        config = RegimeSwitchingConfig(transition_matrix=exchange)
        return RegimeSwitchingIterator(problems, config, hjbs, fps, damping=damping, **budget).solve()
    multi = MultiPopulationProblem(populations=problems, population_names=[f"p{k}" for k in range(len(problems))])
    return MultiPopulationIterator(multi, hjbs, fps, damping=damping).solve(**budget)


def _fields(result) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(U, M)`` of each component."""
    return [(result.U, result.M)] if result.components is None else list(zip(result.U, result.M, strict=True))


def _wrapped(solver, method, change):
    """``solver`` with ``change(output, call)`` returned by ``method``, ``call`` counted from 1; its signature kept."""
    solve, calls = getattr(solver, method), [0]

    @functools.wraps(solve)
    def changed(*args, **kwargs):
        calls[0] += 1
        return change(np.array(solve(*args, **kwargs), dtype=float), calls[0])

    setattr(solver, method, changed)
    return solver


def _hjb(problem, change):
    return _wrapped(HJBFDMSolver(problem), "solve_hjb_system", change)


def _fp(problem, change):
    return _wrapped(FPFDMSolver(problem), "solve_fp_system", change)


# --- One equation on every route --------------------------------------------------------------------------------------


def test_newton_ends_at_picards_solution():
    """Mutant: the residual hands the FP solver the value function as its velocity, which has another root."""
    problem = _problem(0.5, n=5, nt=2, T=0.15)
    picard = _solve("FixedPoint", [problem], sweeps=80, tolerance=1e-8)
    newton = _solve("Newton", [problem], sweeps=20, tolerance=1e-6, picard_warmup=5)
    assert picard.converged
    assert newton.converged
    assert newton.metadata["newton_iterations"] > 0
    np.testing.assert_allclose(newton.U, picard.U, atol=1e-5)
    np.testing.assert_allclose(newton.M, picard.M, atol=1e-5)


class _Quadratic(RadialKernel):
    def profile(self, r):
        return np.asarray(r, dtype=float) ** 2

    @property
    def is_repulsive(self):
        return False


class _OtherMeasure(TensorProductGrid):
    """The same nodes with weights of their own, which sum to the domain's length as the grid's do."""

    def measure_weights(self):
        return super().measure_weights() * (0.5 + self.get_spatial_grid()[:, 0])


def _terminal_coupled_problem(centre, grid) -> MFGProblem:
    """u(T) moves with m(T), so U's terminal row moves from sweep to sweep."""
    problem = _problem(centre, grid=grid)
    G = InteractionCost(_Quadratic()) + PotentialCost(lambda x: 3.0 * x[0])
    x = np.linspace(0.0, 1.0, 11)
    scale = 1.0 / np.trapezoid(np.exp(-40 * (x - centre) ** 2), x)
    return MFGProblem(
        model=Model(hamiltonian=problem.hamiltonian_class, volatility=0.3, terminal_coupling=G),
        domain=problem.geometry,
        conditions=Conditions(
            m_initial=lambda x: scale * np.exp(-40 * (x[0] - centre) ** 2), u_terminal=lambda x: 0.0, T=0.3
        ),
        Nt=5,
    )


@pytest.mark.parametrize("case", ["damped", "Aitken", "an FP solver that moves m(0)"])
@pytest.mark.parametrize("route", COMPONENT_ROUTES)
def test_a_component_that_nothing_couples_takes_fixed_points_path(route, case):
    """Each component's iterate and error history are FixedPoint's on its own problem, and the result's history is the
    largest of the components'. Mutants: one damping run for all the components (Aitken); U's terminal row left as
    damped; level 0 left as the FP solver returned it; each change measured in the first component's measure."""
    build = _problem if case == "Aitken" or route == "MultiPopulation" else _terminal_coupled_problem
    kw = {"coupling": 5.0} if case == "Aitken" else {}
    problems = [build(c, grid=grid, **kw) for c, grid in ((0.3, TensorProductGrid), (0.6, _OtherMeasure))]
    damping = DampingPolicy.aitken(1.0) if case == "Aitken" else None

    def fps(chosen):
        if case != "an FP solver that moves m(0)":
            return None
        moved = np.r_[1.0 + 1e-3, np.ones(5)][:, None]
        return [_fp(p, lambda M, call: M * moved) for p in chosen]

    sweeps = 8 if case == "Aitken" else 4
    result = _solve(route, problems, fps=fps(problems), sweeps=sweeps, damping=damping)
    each = [_solve("FixedPoint", [p], fps=fps([p]), sweeps=sweeps, damping=damping) for p in problems]
    for key in ("error_history_U", "error_history_M"):
        assert np.array_equal(getattr(result, key), np.maximum(*(getattr(alone, key) for alone in each))), key
    for k, alone in enumerate(each):
        assert np.array_equal(result.U[k], alone.U), f"component {k}'s U"
        assert np.array_equal(result.M[k], alone.M), f"component {k}'s M"
        own = result.metadata["per_component"][k]
        for key in ("l2distu_rel", "l2distm_rel"):
            assert np.array_equal(own[key], alone.metadata[key]), f"component {k}'s {key}"


@pytest.mark.parametrize("axis", [0, 1], ids=["along x", "along y"])
@pytest.mark.parametrize("route", ["Graph", "Graph, Laplacian", "RegimeSwitching", "MultiPopulation"])
def test_data_that_vary_along_one_axis_give_the_1d_solve(route, axis):
    """Under walls that nothing crosses, the 2-D solution is then constant along the other axis and the 1-D one along
    this. Mutant: a coupling closure that reads a level in F order."""
    shape = (5, 4)

    def problem(k, grid, a):
        centre, slope = (0.3, 0.7)[k], (1.0, -0.5)[k]
        return MFGProblem(
            model=Model(
                hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0), coupling=lambda m: 0.5 * m),
                volatility=0.3,
            ),
            domain=TensorProductGrid(
                bounds=[(0.0, 1.0)] * len(grid),
                Nx_points=list(grid),
                boundary_conditions=no_flux_bc(dimension=len(grid)),
            ),
            conditions=Conditions(
                m_initial=lambda x: 1.0 + 0.8 * np.cos(np.pi * (x[a] - centre)),
                u_terminal=lambda x: slope * (x[a] - 0.5) ** 2,
                T=0.2,
            ),
            Nt=4,
        )

    def solve(grid, a):
        # Two populations off a 1-D grid are refused by name
        problems = [problem(k, grid, a) for k in range(1 if route == "MultiPopulation" else 2)]
        hjbs = [HJBFDMSolver(p, InnerNewton(max_iterations=60), newton_tolerance=1e-13) for p in problems]
        fps = [FPFDMSolver(p) for p in problems]
        if route == "Graph, Laplacian":
            coupling = LaplacianCoupling(np.ones((2, 2)) - np.eye(2), kappa=0.3)
            return GraphMFGSolver(problems, coupling, hjbs, fps, max_iterations=4, tolerance=1e-300).solve()
        return _solve(route, problems, hjbs, fps, tolerance=1e-300, exchange=np.array([[-0.6, 0.6], [0.4, -0.4]]))

    flat, line = solve(shape, axis), solve((shape[axis],), 0)
    for (U2, M2), (U1, M1) in zip(_fields(flat), _fields(line), strict=True):
        for two, one in ((U2, U1), (M2, M1)):
            other = np.expand_dims(one, 2 - axis)
            np.testing.assert_allclose(two, np.broadcast_to(other, two.shape), rtol=0, atol=1e-12)


@pytest.mark.parametrize("coupling", ["Adjacency", "Laplacian", "RegimeSwitching"])
def test_joined_components_come_together(coupling):
    """Two components joined at the strength k, each constant in x and without a cost. Their densities differ by
    exp(-2 k t) of what they do at 0, and their values by exp(-2 k (T - t)) of what they do at T. With a source of the
    other sign the difference grows."""
    k, T, ends = 0.5, 0.4, ((1.0, 0.0), (1.5, 1.0))
    joined = np.ones((2, 2)) - np.eye(2)
    problems = [
        MFGProblem(
            model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost()), volatility=0.3),
            domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[5], boundary_conditions=no_flux_bc(dimension=1)),
            conditions=Conditions(m_initial=lambda x, m=m: m, u_terminal=lambda x, u=u: u, T=T),
            Nt=40,
        )
        for m, u in ends
    ]
    hjbs, fps = [HJBFDMSolver(p) for p in problems], [FPFDMSolver(p) for p in problems]
    budget = {"max_iterations": 60, "tolerance": 1e-10}
    if coupling == "RegimeSwitching":
        chain = RegimeSwitchingConfig(transition_matrix=k * (joined - np.eye(2)))
        result = RegimeSwitchingIterator(problems, chain, hjbs, fps, **budget).solve()
    else:
        by = AdjacencyCoupling(joined, alpha=k, beta=k) if coupling == "Adjacency" else LaplacianCoupling(joined, k)
        result = GraphMFGSolver(problems, by, hjbs, fps, **budget).solve()
    t = np.linspace(0.0, T, 41)[:, None]
    for (one, two), exact in ((result.M, 0.5 * np.exp(-2 * k * t)), (result.U, np.exp(-2 * k * (T - t)))):
        np.testing.assert_allclose(two - one, np.broadcast_to(exact, one.shape), rtol=5e-3)


@pytest.mark.parametrize("route", [*ROUTES, NEWTON_PHASE])
def test_a_problems_sources_reach_its_equations(route):
    """With no coupling cost, a constant source c of the HJB equation adds to u what c costs from t to T, discounted at
    each component's own rate, and leaves m, and one of the FP equation adds c t to the mass. A problem without a rate
    hands none, so a solver's own default stands there. Mutants: a loop that drops them, or hands every component the
    first one's, or 0 for no rate."""

    class SolvesWithWhatItIsHanded(HJBFDMSolver):
        def solve_hjb_system(self, *levels, discount_rate=2.0, source_term=None, volatility=None, **rest):
            rest |= {"source_term": source_term, "volatility": volatility}
            return super().solve_hjb_system(*levels, discount_rate=discount_rate, **rest)

    sweeps, kw = 2, {"coupling": 0.0}
    if route == NEWTON_PHASE:
        kw |= {"n": 5, "nt": 2}
    problems = _problems(route, **kw)
    values = (5.0, 3.0)[: len(problems)]

    def constant(value):
        return lambda x, m, v, t: np.full(np.shape(m), value)

    def solve(name):
        rates = (-20.0 if name else lambda t: -20.0, None)  # below -1 / dt, and none
        posed = [
            _problem(c, **kw, rate=rate, **({name: constant(value)} if name else {}))
            for c, value, rate in zip((0.3, 0.7), values, rates, strict=False)
        ]
        hjbs = [SolvesWithWhatItIsHanded(p, newton_tolerance=1e-12) for p in posed]
        return _fields(_solve(route, posed, hjbs, sweeps=sweeps, damping=DampingPolicy.constant(1.0)))

    t, dt = np.linspace(0.0, 0.3, problems[0].Nt + 1), problems[0].dt
    for p, c, rate, (U, M), (U_hjb, M_hjb), (_, M_fp) in zip(
        problems,
        values,
        (-20.0, 2.0)[: len(values)],
        solve(None),
        solve("source_term_hjb"),
        solve("source_term_fp"),
        strict=True,
    ):
        # A step keeps 1 - dt rate of the later ones' cost and adds dt c
        cost = [c * dt * sum((1 - dt * rate) ** k for k in range(p.Nt - n)) for n in range(p.Nt + 1)]
        np.testing.assert_allclose(U_hjb - U, np.broadcast_to(np.array(cost)[:, None], U.shape), atol=1e-8)
        np.testing.assert_allclose(M_hjb, M, atol=1e-8)
        np.testing.assert_allclose(p.geometry.integrate(M_fp) - p.geometry.integrate(M), c * t, atol=1e-8)


PARTICLES = functools.partial(FPParticleSolver, num_particles=300, seed=0)


def _wind(t, x, m):
    return np.sin(3.0 * x[0]) + t


@pytest.mark.parametrize("iterator", [FixedPointIterator, FictitiousPlayIterator])
@pytest.mark.parametrize(
    ("density", "drift"),
    [(FPFDMSolver, _wind), (FPFDMSolver, np.full((6, 11), 0.5)), (PARTICLES, np.full((6, 11, 1), 0.5))],
    ids=["a function", "values", "values for particles"],
)
def test_a_drift_that_is_given_moves_the_density_in_place_of_the_controls(iterator, density, drift):
    problem = _problem()
    hjb, fp = HJBFDMSolver(problem), density(problem)
    kw = {} if iterator is FictitiousPlayIterator else {"damping": DampingPolicy.constant(1.0)}
    result = iterator(problem, hjb, fp, drift_field=drift, **kw).solve(max_iterations=1, tolerance=1e-9, verbose=False)
    alone = density(problem).solve_fp_system(problem.m_initial, drift_field=drift)
    np.testing.assert_allclose(result.M, alone, rtol=1e-12)


def test_a_nonlocal_operator_reaches_the_hjb_equation():
    """On a u that is flat in x, -u_t = K u with K's rows summing to 2 multiplies u by 1 / (1 - 2 dt) at each step back.
    K's columns do not sum to 2. One solve of a meshless solver at points of its own takes an operator of their number.
    Mutants: K dropped, or transposed, or sized by the grid."""

    def problem(operator):
        return MFGProblem(
            model=Model(
                hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0), coupling=lambda m: 0.0 * m),
                volatility=0.3,
            ),
            domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[5], boundary_conditions=no_flux_bc(dimension=1)),
            conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 1.0, T=0.3),
            Nt=6,
            nonlocal_operator=operator,
        )

    K = np.random.default_rng(0).uniform(size=(5, 5))
    K *= 2.0 / K.sum(axis=1, keepdims=True)
    coupled = problem(K)
    result = _solve("FixedPoint", [coupled], sweeps=60, tolerance=1e-11, damping=DampingPolicy.constant(1.0))
    assert result.converged
    expected = (1.0 - 2.0 * coupled.dt) ** -np.arange(6.0, -1.0, -1.0)
    np.testing.assert_allclose(result.U, np.broadcast_to(expected[:, None], result.U.shape), rtol=1e-6)

    meshless, ones = problem(np.full((11, 11), 2.0 / 11)), np.ones((7, 11))
    stencil = TaylorLeastSquares(delta=0.32, k_neighbors=6)
    solver = HJBGFDMSolver(meshless, collocation_points=np.linspace(0.0, 1.0, 11)[:, None], stencil=stencil)
    u = solver.solve_hjb_system(ones, ones[0], ones, source_term=compose_hjb_source(meshless, ones, ones))
    np.testing.assert_allclose(u[0], 1.0 + 2.0 * 0.3, rtol=1e-9)


@pytest.mark.parametrize("route", ["Graph", "RegimeSwitching"])
def test_the_order_of_the_collocation_points_changes_no_exchange(route):
    """The exchange between two components is an array over the grid's nodes. HJB-GFDM's points at the nodes in another
    order are the same discretisation."""

    def solve(order):
        problems = _problems(route)
        points = np.linspace(0.0, 1.0, 11)[order, None]
        stencil = TaylorLeastSquares(delta=0.32, k_neighbors=6)
        hjbs = [HJBGFDMSolver(p, collocation_points=points, stencil=stencil, newton_tolerance=1e-12) for p in problems]
        return _fields(_solve(route, problems, hjbs, sweeps=3, exchange=EXCHANGE))

    in_order, mixed = solve(np.arange(11)), solve(np.random.default_rng(3).permutation(11))
    np.testing.assert_allclose(mixed, in_order, rtol=0, atol=1e-9)


def _wave(x):
    return np.cos(3.0 * x[0])


SOURCE_OF_M = ({"source_term_hjb": lambda t, x, v, m: 2.0 * m}, {"coupling": 2.0})
#: One term given in two ways, and where the collocation points lie: at the grid's nodes in their order, at some of them
#: in another order, or off them.
TERMS = {
    "a density in the source": (*SOURCE_OF_M, "nodes"),
    "a density in the source, points off the nodes": (*SOURCE_OF_M, "off"),
    "a function of x plus an array on the grid": (
        {"source_term_hjb": _wave},
        {"potential": lambda x: 2.0 * _wave(x)},
        "some nodes",
    ),
    "an operator on u": (
        {"nonlocal_operator": _wave},
        {"source_term_hjb": lambda t, x, v, m: _wave(x) * v},
        "some nodes",
    ),
}


@pytest.mark.parametrize("route", ["FixedPoint", "Graph"])
@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("term", TERMS)
def test_a_term_reaches_the_collocation_points_as_the_same_term_in_h_does(term, route, d):
    """The iterates and a source's array lie at the grid's nodes, and HJB-GFDM's points need not. Mutants: the points
    handed beside the nodes' density, the nearest node's value for a point's, the axes swapped."""
    n, draws = (11, 7)[d - 1], np.random.default_rng(3)
    nodes = np.stack([a.ravel() for a in np.meshgrid(*[np.linspace(0.0, 1.0, n)] * d, indexing="ij")], axis=-1)
    walls = np.any((nodes == 0.0) | (nodes == 1.0), axis=1)
    *_, places = TERMS[term]
    points = nodes
    if places == "off":
        points = nodes + 0.2 / n * draws.uniform(-1.0, 1.0, nodes.shape) * ~walls[:, None]
    if places != "nodes":
        points = points[draws.permutation(np.flatnonzero(walls | (np.arange(len(nodes)) % 7 != 3)))]

    def solve(given):
        given = dict(given)
        slope, potential = given.pop("coupling", 0.0), given.pop("potential", None)
        if "nonlocal_operator" in given:
            given["nonlocal_operator"] = np.diag(_wave(nodes.T))
        if given.get("source_term_hjb") is _wave:
            given["source_term_hjb"] = lambda t, x: _wave(x) + _wave(nodes.T).reshape((n,) * d)
        hamiltonian = SeparableHamiltonian(
            QuadraticControlCost(), potential=potential, coupling=lambda m: slope * m, coupling_dm=lambda m: slope
        )
        problems = [
            MFGProblem(
                model=Model(hamiltonian=hamiltonian, volatility=0.6),
                domain=TensorProductGrid(
                    bounds=[(0.0, 1.0)] * d, Nx_points=[n] * d, boundary_conditions=no_flux_bc(dimension=d)
                ),
                conditions=Conditions(
                    m_initial=lambda x: 1.0 + 0.9 * np.cos(np.pi * x[0]), u_terminal=lambda x: x[0] ** 2, T=0.2
                ),
                Nt=3,
                **given,
            )
            for _ in range(2 if route == "Graph" else 1)
        ]
        stencil = TaylorLeastSquares(delta=3.2 / (n - 1), k_neighbors=6)
        hjbs = [HJBGFDMSolver(p, collocation_points=points, stencil=stencil, newton_tolerance=1e-12) for p in problems]
        return _fields(_solve(route, problems, hjbs, sweeps=3, damping=DampingPolicy.constant(1.0)))[0]

    one, other = (solve(given) for given in TERMS[term][:2])
    for name, a, b in zip("UM", one, other, strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9, err_msg=name)


# --- The verdict ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("route", ROUTES)
def test_a_converged_solve_returns_the_pair_it_judged(route):
    """One more sweep from the returned pair changes it by what the solve recorded last (#3210). Mutant: the update of
    the judged pair returned, whose change no sweep measured."""
    problems = _problems(route)
    result = _solve(route, problems, sweeps=60, tolerance=1e-3)
    assert result.converged
    for k, (p, pair) in enumerate(zip(problems, _fields(result), strict=True)):
        again = FixedPointIterator(p, HJBFDMSolver(p), FPFDMSolver(p))
        again.set_warm_start_data(pair)
        one = again.solve(max_iterations=1, tolerance=1e-12, verbose=False).metadata
        judged = result.metadata if result.components is None else result.metadata["per_component"][k]
        for key in ("l2distu_rel", "l2distm_rel"):
            assert one[key][0] == pytest.approx(judged[key][-1], rel=1e-9), f"component {k}'s {key}"


def test_newton_records_the_norm_of_its_residual_over_space_and_time():
    """With the grid's trapezoid weights. The third is that of the pair that a budget of two returns."""
    (problem,) = _problems(NEWTON_PHASE)
    two, three = (_solve(NEWTON_PHASE, [problem], sweeps=n) for n in (2, 3))
    residual = MFGResidual(problem, HJBFDMSolver(problem), FPFDMSolver(problem))
    _, of_u, of_m = residual.compute_residual(two.U, two.M, return_components=True)
    weights = np.array([0.1, 0.2, 0.2, 0.2, 0.2, 0.1])
    norm = np.sqrt(problem.dt * np.sum(weights * (of_u**2 + of_m**2)))
    assert three.metadata["newton_residuals"][2] == pytest.approx(norm, rel=1e-9, abs=0)


@pytest.mark.parametrize("route", [*ROUTES, NEWTON_PHASE, "a callback's stop"])
def test_a_solve_is_not_converged_over_an_inner_step_that_failed(route):
    """The tolerance is met by any change, so the inner steps alone decide: with one Newton iteration each, they fail in
    one component. Mutants: a loop, a phase or a stop that does not read them, or reads one component's."""
    kw = {"iteration_callback": lambda *_: False} if route == "a callback's stop" else {}
    loop = NEWTON_PHASE if kw else route
    problems = _problems(loop)
    for failing in (None, *range(len(problems))):
        hjbs = [HJBFDMSolver(p, InnerNewton(max_iterations=1 if k == failing else 30)) for k, p in enumerate(problems)]
        result = _solve(loop, problems, hjbs, sweeps=2, tolerance=1e12, **kw)
        assert result.converged is (failing is None), (failing, result.metadata["convergence_reason"])
        assert bool(result.metadata["inner_hjb_failures"]) is (failing is not None)


@pytest.mark.parametrize(("failing", "converges"), [("the first sweep", True), ("every sweep", False)])
def test_the_verdict_reads_the_inner_steps_of_the_sweep_it_judges(failing, converges):
    """In a list, as a solver of the caller's may give them. Mutant: the failures of all the sweeps, or of an earlier one."""

    class Reports(HJBFDMSolver):
        calls = 0

        def solve_hjb_system(self, M_density, U_terminal, U_coupling_prev, volatility=None, source_term=None, **kwargs):
            self.calls += 1
            return super().solve_hjb_system(
                M_density, U_terminal, U_coupling_prev, volatility=volatility, source_term=source_term, **kwargs
            )

        def inner_solve_failures(self):
            failure = InnerSolveFailure(t_idx=0, residual=1.0, tolerance=0.1, steps=1, reason="planted", measure="none")
            return [failure] if self.calls == 1 or failing == "every sweep" else []

    problem = _problem()
    result = _solve("FixedPoint", [problem], [Reports(problem)], sweeps=60, tolerance=1e-3)
    assert 1 < result.iterations < 60
    assert result.converged is converges


@pytest.mark.parametrize("route", COMPONENT_ROUTES)
def test_one_hjb_solver_for_two_components_is_refused(route):
    """A solver holds the failures of its latest solve only, so the first component's would be lost (#2644)."""
    problems = _problems(route)
    with pytest.raises(ValueError, match="HJBFDMSolver"):
        _solve(route, problems, [HJBFDMSolver(problems[0])] * 2)


# --- The stops --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("what", "reason"),
    [
        ("U holds a NaN", "diverged_nan"),
        ("M holds a NaN at t = 0", "diverged_nan"),
        ("M alternates in sign, its integral kept, and is 0 at t = 0", "diverged_mass_blowup"),
    ],
)
@pytest.mark.parametrize("route", [*ROUTES, NEWTON_PHASE])
def test_an_output_the_solve_cannot_use_stops_it(route, what, reason):
    """From the second evaluation on. The sweep that stopped counts, and its change is NaN, so the last change is not
    the one before it. At t = 0 the write-back of m(0) would hide the NaN. The signed integral would hide the third, from
    whose start no drift of the mass can be told (#3171)."""

    def bad(output, call):
        if call >= 2 and what.startswith("M alternates"):
            output[:, 2] += 1e6
            output[:, 3] -= 1e6
            output[0] = 0.0
        elif call >= 2:
            output[0 if what.startswith("M") else 1, 4] = np.nan
        return output

    problems = _problems(route)
    hjbs = [_hjb(p, bad) for p in problems] if what.startswith("U") else None
    fps = [_fp(p, bad) for p in problems] if what.startswith("M") else None
    result = _solve(route, problems, hjbs, fps)
    assert result.metadata["convergence_reason"] == reason
    assert not result.converged
    # The Newton phase evaluates its first iterate twice: for the check before it, and as its first sweep
    assert result.iterations == (1 if route == NEWTON_PHASE else 2) == len(result.error_history_U)
    assert np.isnan(result.error_history_U[-1])
    assert np.isnan(result.error_history_M[-1])
    assert what.startswith("U") or result.mass_conservation_error is None


def test_a_blow_up_is_read_on_the_largest_level_of_the_mass_the_model_conserves():
    """The first output is the reference, and 1e4 times it stops the solve. Mutants: the sum over the levels, which one
    grown level of many does not move; the total where each component keeps its own mass, and each component where only
    the total is kept."""
    measure = _problem().spatial_measure()
    level = np.ones(11)  # of mass 1 on [0, 1]

    def stops(invariant, first, later):
        rule = FPOutputRule([measure.l1_norm] * len(first), invariant)
        assert rule.stop(first, first, site="test", iteration=0) is None
        return rule.stop(later, first, site="test", iteration=1) is not None

    steady = np.tile(level, (20001, 1))
    grown = steady.copy()
    grown[7] *= 2e4
    assert stops(MassInvariant.EACH, [steady], [grown])
    assert not stops(MassInvariant.EACH, [steady], [steady])
    first = [np.tile(level, (6, 1)), np.tile(1e-6 * level, (6, 1))]
    filled = [np.tile(0.5 * level, (6, 1))] * 2
    assert stops(MassInvariant.EACH, first, filled)
    assert not stops(MassInvariant.TOTAL, first, filled)
    assert stops(MassInvariant.TOTAL, first, [1e5 * filled[0], filled[1]])


@pytest.mark.parametrize("route", ["Graph", "RegimeSwitching"])
def test_a_component_that_fills_from_another_is_no_blow_up(route):
    """The second component starts at mass 1e-9, and the generator empties the first into it. Mutant: each component's
    own mass read on a route whose model conserves the total."""
    problems = [_problem(0.5), _problem(0.5, mass=1e-9)]
    result = _solve(route, problems, exchange=np.array([[-1.0, 1.0], [0.0, 0.0]]))
    assert result.metadata["convergence_reason"] == "Maximum iterations reached"


def test_mass_that_a_source_adds_is_no_blow_up():
    """From 1e-5 to 0.3 by the source, in the first output already. Mutant: m(0)'s mass as the reference."""
    problem = _problem(mass=1e-5, source_term_fp=lambda x, m, v, t: np.ones_like(m))
    result = _solve("FixedPoint", [problem])
    assert result.metadata["convergence_reason"] == "Maximum iterations reached"
    assert problem.geometry.integrate(result.M)[-1] > 0.1


@pytest.mark.parametrize("route", [*ROUTES, NEWTON_PHASE])
def test_a_budget_is_kept(route):
    """0 runs no sweep and measures no mass, since M is then the start. A negative one is refused. Mutant: 0 read as "not
    given"."""
    for sweeps in (0, 1 if route == NEWTON_PHASE else 2):
        result = _solve(route, _problems(route), sweeps=sweeps)
        assert result.iterations == sweeps
        assert not result.converged
        assert result.metadata["convergence_reason"].startswith("Maximum iterations reached")
        assert (result.mass_conservation_error is None) is (sweeps == 0)
    with pytest.raises(ValueError, match="max_iterations"):
        _solve(route, _problems(route), sweeps=-1)


def test_newtons_own_bound_is_kept_within_the_budget():
    problems = _problems(NEWTON_PHASE)
    assert _solve("Newton", problems, sweeps=30, picard_warmup=1, newton_max_iterations=0).iterations == 1
    assert _solve("Newton", problems, sweeps=30, picard_warmup=1, newton_max_iterations=1).iterations == 2
    with pytest.raises(ValueError, match="newton_max_iterations"):
        _solve("Newton", problems, newton_max_iterations=-1)


@pytest.mark.parametrize("route", ["FixedPoint", "Newton", NEWTON_PHASE])
@pytest.mark.parametrize(("returned", "sweeps"), [(False, 1), (None, 2)])
def test_a_callback_that_returns_false_stops_the_solve(route, returned, sweeps):
    seen = []

    def callback(*args):
        seen.append(args[0])
        return returned

    _solve(route, _problems(route), sweeps=2, iteration_callback=callback)
    assert len(seen) == sweeps


# --- What a solve is given ---------------------------------------------------------------------------------------------


@pytest.fixture
def log(tmp_path, monkeypatch):
    """The library's log file and its console, for this test alone."""
    settings = {
        "level": MFGLogger._log_level,
        "log_to_file": MFGLogger._log_to_file,
        "log_file_path": MFGLogger._log_file_path,
        "use_colors": MFGLogger._use_colors,
        "include_location": MFGLogger._include_location,
        "suppress_external": False,
    }
    ordinary = get_logger("mfgarchon.core.mfg_problem")
    file, console = tmp_path / "solve.log", io.StringIO()
    with monkeypatch.context() as patched:
        patched.setattr(sys, "stdout", console)  # a handler keeps the stream that it is built on
        configure_logging(log_to_file=True, log_file_path=file, suppress_external=False)
    logging.disable(logging.NOTSET)
    ordinary.info("an ordinary line")
    yield file, console
    configure_logging(**settings)


@pytest.mark.parametrize(
    "stop", ["the tolerances", "the budget", "a callback", "a bad value", "a failed inner step", "an exception"]
)
@pytest.mark.parametrize("route", ["FixedPoint", "Newton", NEWTON_PHASE])
def test_the_log_of_a_solve_says_what_its_result_says(route, stop, log):
    file, console = log
    problems = _problems(route)
    settings = {
        "the tolerances": {"sweeps": 60, "tolerance": 1e-3},
        "the budget": {"sweeps": 2},
        "a callback": {"iteration_callback": lambda *args: False},
        "a bad value": {"fps": [_fp(p, lambda M, call: M * np.nan if call > 1 else M) for p in problems]},
        "a failed inner step": {
            "tolerance": 1e12,
            "hjbs": [HJBFDMSolver(p, InnerNewton(max_iterations=1)) for p in problems],
        },
        "an exception": {"iteration_callback": lambda *args: 1 / 0},
    }[stop]
    if stop == "an exception":
        with pytest.raises(ZeroDivisionError):
            _solve(route, problems, **settings)
    else:
        result = _solve(route, problems, **settings)
    assert "an ordinary line" in console.getvalue()
    assert "mfgarchon.solve" not in console.getvalue()
    lines = [line.split("INFO", 1)[1] for line in file.read_text().splitlines() if "mfgarchon.solve" in line]
    records = [
        dict(field.split("=", 1) for field in line.split(": ", 1)[1].split(", ") if "=" in field) for line in lines
    ]
    assert [line.split()[3] for line in lines] == ["start:", *["sweep:"] * (len(lines) - 2), "end:"]
    given = {"max_iterations": settings.get("sweeps", 4), "tolerance": settings.get("tolerance", 1e-12)}
    assert records[0]["hjb_solver"] == "HJBFDMSolver"
    assert {key: float(records[0][key]) for key in given} == given
    if stop == "an exception":
        assert len(lines) == 3
        assert "converged=False, reason=ZeroDivisionError: division by zero, sweeps=1" in lines[-1]
        return
    assert len(lines) == result.iterations + 2
    changes = {"l2distu_abs": result.error_history_U, "l2distm_abs": result.error_history_M}
    changes |= {key: result.metadata[key] for key in ("l2distu_rel", "l2distm_rel")}
    for key, history in changes.items():
        np.testing.assert_allclose([float(record[key]) for record in records[1:-1]], history, rtol=1e-5)
    assert [int(record["sweep"]) for record in records[1:-1]] == list(range(1, result.iterations + 1))
    assert float(records[-1]["elapsed"]) > float(records[0]["elapsed"])
    for key in ("inner_hjb_failures", "inner_fp_failures"):
        assert records[-2][key] == str(len(result.metadata[key]))
    if stop == "a failed inner step":
        assert int(records[-2]["inner_hjb_failures"]) > 0
    reason = result.metadata["convergence_reason"]
    assert f"converged={result.converged}, reason={reason}, sweeps={result.iterations}" in lines[-1]


@pytest.mark.parametrize("half", ["HJB", "FP"])
@pytest.mark.parametrize("route", [*ROUTES, NEWTON_PHASE])
def test_a_solver_that_writes_into_its_input_changes_nothing(route, half):
    """A route reads the arrays it handed a solver after the call. Mutant: a hand-off of the route's own arrays."""

    def writing(solver, method):
        solve = getattr(solver, method)

        @functools.wraps(solve)
        def then_zeroes(*args, **kwargs):
            output = np.array(solve(*args, **kwargs))
            for value in [*args, *kwargs.values()]:
                if isinstance(value, np.ndarray) and value.flags.writeable:
                    value[...] = 0.0
            return output

        setattr(solver, method, then_zeroes)
        return solver

    problems = _problems(route)
    hjbs = [writing(HJBFDMSolver(p), "solve_hjb_system") for p in problems] if half == "HJB" else None
    fps = [writing(FPFDMSolver(p), "solve_fp_system") for p in problems] if half == "FP" else None
    sweeps = 1 if route == NEWTON_PHASE else 2
    written = _solve(route, problems, hjbs, fps, sweeps=sweeps, exchange=EXCHANGE)
    plain = _solve(route, problems, sweeps=sweeps, exchange=EXCHANGE)
    assert np.array_equal(written.U, plain.U)
    assert np.array_equal(written.M, plain.M)


class _Unreadable:
    """A callable whose signature `inspect` cannot read, as a builtin's or an extension function's."""

    def __init__(self, solve):
        self.solve = solve

    @property
    def __signature__(self):
        raise ValueError("no signature found")

    def __call__(self, *args, **kwargs):
        return self.solve(*args, **kwargs)


@pytest.mark.parametrize("route", ROUTES)
def test_an_fp_solver_is_handed_what_it_says_that_it_reads(route):
    """One that does not say is refused: U handed to it by position would be read as the velocity (#2209)."""
    problems = _problems(route)

    def solvers(wrap):
        fps = [FPFDMSolver(p) for p in problems]
        for fp in fps:
            fp.solve_fp_system = wrap(fp.solve_fp_system)
        return fps

    with pytest.raises(ValueError, match="signature cannot be read"):
        _solve(route, problems, fps=solvers(_Unreadable))
    with pytest.raises(ValueError, match="potential_field"):
        _solve(route, problems, fps=solvers(lambda solve: lambda *args, **kwargs: solve(*args, **kwargs)))

    def names_two(solve):
        return lambda m, potential_field, source_term=None: solve(
            m, potential_field=potential_field, source_term=source_term
        )

    assert np.array_equal(_solve(route, problems, fps=solvers(names_two)).M, _solve(route, problems).M)


@pytest.mark.parametrize("route", [*ROUTES, NEWTON_PHASE])
def test_a_boundary_condition_changed_during_a_solve_is_refused(route):
    """HJB-GFDM is given its own condition here and does not read the problem's again, so the loop must. Mutant: the
    problem read once, at the start."""
    problems = _problems(route)[: 1 if route == "MultiPopulation" else None]  # two populations take HJB-FDM only
    own = no_flux_bc(dimension=1)
    hjbs = []
    for p in problems:
        points = np.asarray(p.geometry.get_spatial_grid()).reshape(-1, 1)
        stencil = TaylorLeastSquares(k_neighbors=6)
        hjbs.append(HJBGFDMSolver(p, collocation_points=points, stencil=stencil, boundary_conditions=own))

    def change(U, call):
        for p in problems:
            p.components.boundary_conditions = dirichlet_bc(dimension=1, value=0.7)
        return U

    _wrapped(hjbs[0], "solve_hjb_system", change)
    with pytest.raises(ValueError, match="declares its"):
        _solve(route, problems, hjbs, [FPFDMSolver(p, boundary_conditions=own) for p in problems])


@pytest.mark.parametrize("other", [{"n": 15}, {"nt": 7}, {"T": 0.5}], ids=["nodes", "Nt", "T"])
@pytest.mark.parametrize("route", COMPONENT_ROUTES)
def test_components_off_one_grid_are_refused(route, other):
    """Each reads the others' levels by index, so at another time or place."""
    with pytest.raises(ValueError, match=r"other than|against"):
        _solve(route, [_problem(), _problem(0.6, **other)])


# --- The result -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("route", [*ROUTES, NEWTON_PHASE])
def test_the_mass_error_is_the_drift_of_the_mass_the_model_conserves(route):
    """The FP outputs lose 1 % and 3 % of their masses at the first step and have them back at the next, in either order.
    The total's drift is 2 %, and the worst population's 3 %."""
    problems = _problems(route)

    def drifting(rate):
        return lambda M, call: M * (1.0 - rate * (np.arange(len(M)) == 1))[:, None]

    sweeps = 1 if route == NEWTON_PHASE else 2
    for rates in ((0.01, 0.03), (0.03, 0.01)):
        rates = rates[: len(problems)]
        fps = [_fp(p, drifting(rate)) for p, rate in zip(problems, rates, strict=True)]
        result = _solve(route, problems, fps=fps, sweeps=sweeps, damping=DampingPolicy.constant(1.0))
        expected = 0.02 if route in ("Graph", "RegimeSwitching") else max(rates)
        assert result.mass_conservation_error == pytest.approx(expected, rel=1e-4)


def test_the_mass_error_of_a_start_is_unknown():
    """Newton's first evaluation fails, so the M returned is the start. Mutant: its drift, 0, reported as measured."""
    problem = _problem()

    def nan(U, call):
        U[2, 5] = np.nan
        return U

    result = _solve(NEWTON_PHASE, [problem], [_hjb(problem, nan)])
    assert result.metadata["convergence_reason"] == "diverged_nan"
    assert result.mass_conservation_error is None


def test_a_result_of_one_component_is_refused_by_the_graph_extractor(tmp_path):
    """Its first axis is time, which would be read as the nodes. The component axis survives the HDF5 round trip."""
    with pytest.raises(ValueError, match="has no component axis"):
        extract_graph_trajectories(_solve("FixedPoint", _problems("FixedPoint"), sweeps=1))
    graph = _solve("Graph", _problems("Graph"), sweeps=1)
    assert len(extract_graph_trajectories(graph)) == 2 * graph.U.shape[1] * graph.U.shape[2]
    graph.save_hdf5(tmp_path / "graph.h5")
    assert SolverResult.load_hdf5(tmp_path / "graph.h5").components == 2
