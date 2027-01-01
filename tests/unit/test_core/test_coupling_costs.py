"""The functionals F[m] and G[m] of `Model(coupling_cost=, terminal_coupling=)`: their values at a density, the density
that a step reads, and the solver and the component that each reaches.

F enters the HJB equation as the source +dF/dm, read on the density that ends the step, and u(T) = g + dG/dm(m(T)).
"""

from __future__ import annotations

import functools
import types

import pytest
import skfem

import numpy as np
from scipy.special import erf

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling import FictitiousPlayIterator, FixedPointIterator, NewtonMFGSolver
from mfgarchon.alg.numerical.coupling.graph_coupling import AdjacencyCoupling
from mfgarchon.alg.numerical.coupling.graph_mfg_solver import GraphMFGSolver
from mfgarchon.alg.numerical.coupling.lions_correction import create_lions_source, create_nonlocal_source
from mfgarchon.alg.numerical.coupling.multi_population_iterator import MultiPopulationIterator
from mfgarchon.alg.numerical.coupling.regime_switching_iterator import RegimeSwitchingIterator
from mfgarchon.alg.numerical.coupling.source_composition import compose_hjb_source
from mfgarchon.alg.numerical.fem.hjb_fem_solver import HJBFEMSolver
from mfgarchon.alg.numerical.fem.mesh_adapter import skfem_to_meshdata
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import BaseHJBSolver, HJBFDMSolver, HJBGFDMSolver, HJBSemiLagrangianSolver
from mfgarchon.alg.numerical.network_solvers import NetworkHJBSolver
from mfgarchon.config.damping import DampingPolicy
from mfgarchon.core.coupling_costs import InteractionCost, PotentialCost
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.multi_population import MultiPopulationProblem
from mfgarchon.core.regime_switching import RegimeSwitchingConfig
from mfgarchon.extensions.topology import NetworkHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.graph.network_geometry import GridNetwork
from mfgarchon.geometry.implicit.point_cloud import PointCloudGeometry
from mfgarchon.geometry.meshes.mesh_2d import Mesh2D
from mfgarchon.operators.interaction.kernels import GaussianKernel, RadialKernel
from mfgarchon.utils.functional_calculus import FiniteDifferenceFunctionalDerivative

pytestmark = pytest.mark.filterwarnings("ignore")


class Square(RadialKernel):
    """K = c r^2, so that dF/dm at x is c (|x|^2 - 2 x.m1 + m2), with m1 and m2 the density's moments."""

    is_repulsive = False

    def __init__(self, c):
        self.c = c

    def profile(self, r):
        return self.c * np.asarray(r, dtype=float) ** 2


def interaction_at(c, x, nodes, weights, m):
    """The moments' formula, on the weights that the test wrote."""
    mass = np.ravel(weights) * np.ravel(m)
    return c * (np.sum(x**2, axis=1) * mass.sum() - 2.0 * x @ (nodes.T @ mass) + mass @ np.sum(nodes**2, axis=1))


def trapezoid(x):
    ends = np.diff(x, prepend=x[0], append=x[-1])
    return 0.5 * (ends[1:] + ends[:-1])


def grid(bounds, shape):
    bc = no_flux_bc(dimension=len(shape))
    return TensorProductGrid(bounds=bounds, Nx_points=list(shape), boundary_conditions=bc)


def posed(
    domain, u_terminal=lambda x: 0.0, m_initial=lambda x: 1.0, T=0.2, Nt=2, volatility=0.3, sources=None, **costs
):
    return MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0)), volatility=volatility, **costs),
        domain=domain,
        conditions=Conditions(u_terminal=u_terminal, m_initial=m_initial, T=T),
        Nt=Nt,
        **(sources or {}),
    )


# ------------------------------------------------------------------------------------------- their values at a density


def gaussian_on_an_interval(x, a, b, centre, width, length):
    """The integral over [a, b] of exp(-(x - y)^2 / (2 length^2)) exp(-(y - centre)^2 / (2 width^2)), completing the
    square."""
    s = length**2 + width**2
    at, tau = (x * width**2 + centre * length**2) / s, length * width / np.sqrt(s)
    half = erf((b - at) / (np.sqrt(2) * tau)) - erf((a - at) / (np.sqrt(2) * tau))
    return np.exp(-((x - centre) ** 2) / (2 * s)) * tau * np.sqrt(np.pi / 2) * half


def well(x):
    return x[0] + 3.0 * x[-1] ** 2


class Users:
    """A cost that a user wrote."""

    def bind(self, problem):
        return PotentialCost(well).bind(problem)


@pytest.mark.parametrize("points", ["its nodes", "other points"])
@pytest.mark.parametrize(
    ("bounds", "shape", "centre", "width", "bound"),
    [
        ([(-1.0, 1.0)], [161], [0.3], [0.2], 3e-6),
        ([(-1.0, 1.0), (0.0, 2.0)], [81, 41], [0.3, 1.4], [0.25, 0.2], 5e-5),
    ],
    ids=["1-D", "2-D"],
)
def test_a_cost_is_its_integral_against_the_density_that_ends_the_step(bounds, shape, centre, width, bound, points):
    """A sum takes a user's cost on either side."""
    box = np.array(bounds)
    axes = [np.linspace(*interval, n) for interval, n in zip(bounds, shape, strict=True)]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(shape))
    x = nodes if points == "its nodes" else np.random.default_rng(1).uniform(*box.T, (50, len(shape)))
    interaction = InteractionCost(GaussianKernel(amplitude=1.0, length_scale=0.15))
    m = np.exp(-np.sum((nodes - centre) ** 2 / (2 * np.array(width) ** 2), axis=1)).reshape(shape)
    levels = np.array([5.0, 1.0, 2.0]).reshape(3, *[1] * len(shape)) * m
    exact = np.prod(
        [gaussian_on_an_interval(x[:, k], *bounds[k], centre[k], width[k], 0.15) for k in range(len(shape))], axis=0
    )
    for cost in (interaction + Users(), Users() + interaction, sum([interaction, Users()])):
        source = compose_hjb_source(posed(grid(bounds, shape), coupling_cost=cost), levels, 0.0 * levels)
        for step, factor in ((0, 1.0), (1, 2.0)):
            read = source(0.1 * step, x, hjb_step=step)
            np.testing.assert_allclose(read, factor * exact + well(x.T), rtol=0, atol=bound)


def test_an_energy_that_is_known_at_its_nodes_alone_is_refused_at_other_points():
    class AtNodes:
        def bind(self, problem):
            energy = PotentialCost(well).bind(problem)
            return types.SimpleNamespace(
                **{k: getattr(energy, k) for k in ("weights", "energy", "flat_derivative", "second_variation")}
            )

    source = compose_hjb_source(
        posed(grid([(0.0, 1.0)], [9]), coupling_cost=AtNodes()), np.ones((3, 9)), np.zeros((3, 9))
    )
    x = np.linspace(0.0, 1.0, 9)[:, None]
    np.testing.assert_allclose(source(0.0, x, hjb_step=0), well(x.T), rtol=0, atol=1e-14)
    with pytest.raises(NotImplementedError, match="SimpleNamespace"):
        source(0.0, x[::-1], hjb_step=0)


PLANE = [(0.0, 1.0), (0.0, 2.0)]


@pytest.mark.parametrize("kind", ["a functional", "a functional, one weight", "a kernel's matrix", "a bound energy"])
def test_a_source_made_from_a_functional_reads_the_grids_density(kind):
    """On a grid of 7 by 5 nodes, whose density has that shape."""
    axes = [np.linspace(0.0, 1.0, 7), np.linspace(0.0, 2.0, 5)]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    weights = np.outer(*map(trapezoid, axes)).ravel()
    potential, kernel = well(nodes.T), np.sum((nodes[:, None] - nodes[None]) ** 2, axis=2)
    m = 1.0 + nodes[:, 0] + 2.0 * nodes[:, 1] ** 2
    difference = FiniteDifferenceFunctionalDerivative()
    source, expected = {
        "a functional": lambda: (
            create_lions_source(
                lambda m: float(np.sum(weights * potential * np.ravel(m))), difference, weights=weights
            ),
            potential,
        ),
        "a functional, one weight": lambda: (
            create_lions_source(lambda m: float(np.sum(0.05 * potential * np.ravel(m))), difference, weights=0.05),
            potential,
        ),
        "a kernel's matrix": lambda: (create_nonlocal_source(kernel, weights), kernel @ (weights * m)),
        "a bound energy": lambda: (
            create_lions_source(InteractionCost(Square(1.0)).bind(posed(grid(PLANE, (7, 5))))),
            kernel @ (weights * m),
        ),
    }[kind]()
    problem = posed(grid(PLANE, (7, 5)), sources={"source_term_hjb": source})
    levels = np.array([m.reshape(7, 5)] * 3)
    read = compose_hjb_source(problem, levels, 0.0 * levels)(0.0, nodes, hjb_step=0)
    np.testing.assert_allclose(read, expected, rtol=0, atol=1e-7)


@pytest.mark.parametrize("field", ["coupling_cost", "terminal_coupling"])
def test_a_network_problem_takes_no_functional(field):
    """No network solver reads one."""
    network = GridNetwork(width=3, height=2)
    network.create_network()
    with pytest.raises(NotImplementedError, match=field):
        MFGProblem(
            model=Model(hamiltonian=NetworkHamiltonian(), **{field: PotentialCost(lambda x: 0.0)}),
            domain=network,
            conditions=Conditions(u_terminal=lambda x: 0.0, m_initial=lambda x: 1.0 / 6.0, T=0.2),
            Nt=2,
        )


# --------------------------------------------------------------------------------------------- the solver that reads it

SHUFFLED = np.random.default_rng(3).permutation(np.linspace(0.0, 1.0, 21))[:, None]

#: Each solver, its problem's grid, and the steps between the level that a step reads and the time it reads a source at.
HJB = {
    "FDM": (HJBFDMSolver, [(0.0, 1.0)], (21,), 1),
    "FDM, 2-D": (HJBFDMSolver, PLANE, (7, 5), 1),
    "semi-Lagrangian": (HJBSemiLagrangianSolver, [(0.0, 1.0)], (21,), 0),
    "semi-Lagrangian, 2-D": (HJBSemiLagrangianSolver, PLANE, (7, 5), 0),
    "GFDM at points in another order": (
        functools.partial(HJBGFDMSolver, collocation_points=SHUFFLED, delta=0.2),
        [(0.0, 1.0)],
        (21,),
        1,
    ),
}


@pytest.mark.parametrize("name", HJB)
def test_an_hjb_solver_reads_a_cost_as_the_source_it_is(name):
    """The same source is written by hand as a function of (t, x), from the density of the level that ends each step."""
    build, bounds, shape, later = HJB[name]
    axes = [np.linspace(*interval, n) for interval, n in zip(bounds, shape, strict=True)]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(shape))
    weights = functools.reduce(np.multiply.outer, map(trapezoid, axes)).ravel()
    rng = np.random.default_rng(0)
    m = rng.uniform(0.5, 1.5, (5, *shape))
    problem = posed(grid(bounds, shape), Nt=4, coupling_cost=InteractionCost(Square(2.0)))
    solver = build(problem)
    guess = np.zeros_like(m)

    def by_hand(t, x):
        level = round(t / problem.dt) + later
        return interaction_at(2.0, np.stack([np.ravel(axis) for axis in x], axis=1), nodes, weights, m[level])

    read = solver.solve_hjb_system(m, guess[-1], guess, source_term=compose_hjb_source(problem, m, guess))
    np.testing.assert_allclose(read, solver.solve_hjb_system(m, guess[-1], guess, source_term=by_hand), atol=1e-12)
    assert np.abs(read[:-1]).min() > 1e-3


def test_an_hjb_solve_on_its_own_reads_a_terminal_cost_at_the_uniform_density_and_refuses_a_running_one():
    """The solver's own `solve` has no density but the uniform one, and hands its equation no source."""
    x = np.linspace(0.0, 2.0, 21)
    cost, g = InteractionCost(Square(2.0)), lambda x: np.sin(x[0])
    alone = HJBFDMSolver(posed(grid([(0.0, 2.0)], (21,)), u_terminal=g, terminal_coupling=cost)).solve()
    at_the_end = g((x,)) + interaction_at(2.0, x[:, None], x[:, None], trapezoid(x), np.full(21, 0.5))
    np.testing.assert_allclose(alone[-1], at_the_end, rtol=0, atol=1e-13)
    with pytest.raises(NotImplementedError, match="coupling_cost"):
        HJBFDMSolver(posed(grid([(0.0, 2.0)], (21,)), coupling_cost=cost)).solve()


def _rectangle():
    """2 by 3."""
    mesh = Mesh2D(domain_type="rectangle", bounds=(0.0, 2.0, 0.0, 3.0))
    mesh.mesh_data = skfem_to_meshdata(skfem.MeshTri.init_tensor(np.linspace(0.0, 2.0, 5), np.linspace(0.0, 3.0, 7)))
    mesh.boundary_conditions = no_flux_bc(dimension=2)
    return mesh


def _path():
    """Four nodes on a line, so that the box around them has a side of 0."""
    network = GridNetwork(4, 1)
    network.create_network()
    return network


@pytest.mark.parametrize(
    ("domain", "hamiltonian", "solver", "at_0"),
    [
        # H = |p|^2 / 2 - m, and the area is 6
        (
            _rectangle,
            lambda: SeparableHamiltonian(QuadraticControlCost(), coupling=lambda m: m, coupling_dm=lambda m: 1.0),
            HJBFEMSolver,
            0.6 / 6,
        ),
        # The coupling is m^2 / 2, and a network's measure counts its nodes
        (_path, NetworkHamiltonian, NetworkHJBSolver, 0.6 / 4**2 / 2),
    ],
    ids=["mesh", "network"],
)
def test_an_hjb_solve_on_its_own_reads_the_uniform_density_of_mass_1(domain, hamiltonian, solver, at_0):
    """With u(T) = 0, u(0) is T f(m) at the density m = 1 / |Omega|."""
    problem = MFGProblem(
        model=Model(hamiltonian=hamiltonian(), volatility=0.3),
        domain=domain(),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.6),
        Nt=3,
    )
    np.testing.assert_allclose(solver(problem).solve()[0], at_0, rtol=1e-6)


class _WithoutSpace(BaseHJBSolver):
    """u_t = -m, at any points."""

    def solve_hjb_system(self, M_density, U_terminal, U_coupling_prev, volatility=None, source_term=None):
        return U_terminal + self.problem.dt * np.arange(self.problem.Nt, -1, -1)[:, None] * M_density


def test_an_hjb_solve_on_its_own_is_refused_on_points_without_a_volume():
    """On a line in the plane, where the box around the points has a side of 0, the density was 1 / 0."""
    domain = PointCloudGeometry(np.linspace(0.0, 2.0, 21)[:, None] * [1.0, 0.0])
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost()), volatility=0.3),
        domain=domain,
        conditions=Conditions(m_initial=lambda x: 0.5, u_terminal=lambda x: 0.0, T=0.6),
        Nt=3,
    )
    with pytest.raises(NotImplementedError, match="PointCloudGeometry"):
        _WithoutSpace(problem).solve()


# --------------------------------------------------------------------------------------- the loops that hand them over


X = np.linspace(0.0, 1.0, 11)
LOOPS = ["FixedPoint", "FictitiousPlay", "Newton", "Newton's warm-up", "Graph", "RegimeSwitching", "MultiPopulation"]


def bump(centre):
    scale = 1.0 / np.trapezoid(np.exp(-40 * (X - centre) ** 2), X)
    return lambda x: scale * np.exp(-40 * (x[0] - centre) ** 2)


class Handed(HJBFDMSolver):
    """Reads what each solve is handed against the functionals of the density it is handed. From the solve ``fails`` on,
    its output holds a NaN."""

    def __init__(self, problem, running, terminal, fails=None):
        super().__init__(problem)
        self.running, self.terminal, self.fails, self.solves = running, terminal, fails, []

    def solve_hjb_system(self, M_density, U_terminal, U_coupling_prev, volatility=None, source_term=None, **kwargs):
        x, weights = X[:, None], trapezoid(X)
        at_T = 3.0 * X + interaction_at(self.terminal, x, x, weights, M_density[-1]) if self.terminal else 3.0 * X
        np.testing.assert_allclose(np.ravel(U_terminal), at_T, rtol=0, atol=1e-13)
        for n in range(len(M_density) - 1):
            read = source_term(n * self.problem.dt, x, hjb_step=n)
            expected = interaction_at(self.running, x, x, weights, M_density[n + 1])
            np.testing.assert_allclose(read, expected, rtol=0, atol=1e-13)
        self.solves.append(at_T)
        U = super().solve_hjb_system(
            M_density, U_terminal, U_coupling_prev, volatility=volatility, source_term=source_term, **kwargs
        )
        if self.fails is not None and len(self.solves) >= self.fails:
            U = np.array(U)
            U[0, 0] = np.nan
        return U


@pytest.mark.parametrize(
    ("loop", "fails"),
    [(loop, None) for loop in LOOPS] + [(loop, 2) for loop in LOOPS if loop != "Newton"],
    ids=LOOPS + [f"{loop}, a solve fails" for loop in LOOPS if loop != "Newton"],
)
def test_each_component_is_solved_with_its_own_functionals_at_its_own_density(loop, fails):
    """And the U that a loop returns ends at the terminal value of its last solve."""
    components = loop in ("Graph", "RegimeSwitching", "MultiPopulation")
    constants = ((1.0, 2.0, 0.3), (-0.5, 1.0, 0.7))[: 2 if components else 1]
    problems, hjbs = [], []
    for running, terminal, centre in constants:
        terminal = 0.0 if loop == "MultiPopulation" else terminal
        costs = {"terminal_coupling": InteractionCost(Square(terminal))} if terminal else {}
        problem = posed(
            grid([(0.0, 1.0)], (11,)), lambda x: 3.0 * x[0], bump(centre), T=0.3, Nt=4,
            coupling_cost=InteractionCost(Square(running)), **costs,
        )  # fmt: skip
        problems.append(problem)
        hjbs.append(Handed(problem, running, terminal, fails))
    fps = [FPFDMSolver(problem) for problem in problems]
    damping, budget = DampingPolicy.constant(0.5), {"max_iterations": 3, "tolerance": 1e-12}
    if loop == "FixedPoint":
        result = FixedPointIterator(problems[0], hjbs[0], fps[0], damping=damping).solve(verbose=False, **budget)
    elif loop == "FictitiousPlay":
        result = FictitiousPlayIterator(problems[0], hjbs[0], fps[0]).solve(verbose=False, **budget)
    elif loop.startswith("Newton"):
        warm_up = {"picard_warmup": 3} if "warm-up" in loop else {"picard_warmup": 0, "newton_max_iterations": 1}
        result = NewtonMFGSolver(problems[0], hjbs[0], fps[0], damping=damping, **warm_up).solve(
            verbose=False, **budget
        )
    elif loop == "Graph":
        uncoupled = AdjacencyCoupling(np.zeros((2, 2)))
        result = GraphMFGSolver(problems, uncoupled, hjbs, fps, damping=damping, **budget).solve()
    elif loop == "RegimeSwitching":
        stays = RegimeSwitchingConfig(transition_matrix=np.zeros((2, 2)))
        result = RegimeSwitchingIterator(problems, stays, hjbs, fps, damping=damping, **budget).solve()
    else:
        both = MultiPopulationProblem(populations=problems, population_names=["a", "b"])
        result = MultiPopulationIterator(both, hjbs, fps, damping=damping).solve(**budget)
    for hjb, U in zip(hjbs, result.U if components else [result.U], strict=True):
        if fails is None:
            assert len(hjb.solves) >= 2
        if loop != "Newton":  # whose last solves are its Jacobian's
            np.testing.assert_allclose(U[-1], hjb.solves[-1], rtol=0, atol=1e-13)
    if loop not in ("Newton", "MultiPopulation"):
        assert np.abs(hjbs[0].solves[-1] - hjbs[0].solves[0]).max() > 1e-3


def test_the_linear_quadratic_game_with_both_functionals():
    """With F = c (x - y)^2 and G = k / 2 (x^2 - 2 a x z(T)) against m, u is quadratic in x, and its slope at the mean is a
    constant e: the mean is z(t) = z0 - e t, with e = k (1 - a) z(T). The curvature P solves P' = P^2 - 2 c,
    P(T) = k."""
    c, k, a, T, z0, s0 = 1.0, 2.0, 0.5, 0.5, 0.5, 0.3
    x = np.linspace(-3.0, 3.0, 121)
    G = PotentialCost(lambda x: 0.5 * k * (1.0 - a) * x[0] ** 2) + InteractionCost(Square(0.5 * k * a))
    problem = posed(
        grid([(-3.0, 3.0)], (121,)), m_initial=lambda x: np.exp(-((x[0] - z0) ** 2) / (2 * s0**2)) / (s0 * np.sqrt(2 * np.pi)),
        T=T, Nt=40, volatility=0.4, coupling_cost=InteractionCost(Square(c)), terminal_coupling=G,
    )  # fmt: skip
    solver = FixedPointIterator(
        problem, HJBFDMSolver(problem), FPFDMSolver(problem), damping=DampingPolicy.constant(0.7)
    )
    result = solver.solve(max_iterations=60, tolerance=1e-6, verbose=False)
    assert result.converged
    e = k * (1.0 - a) * z0 / (1.0 + k * (1.0 - a) * T)
    mean = result.M @ (trapezoid(x) * x)
    np.testing.assert_allclose(mean, z0 - e * np.linspace(0.0, T, 41), rtol=0, atol=0.02)
    root = np.sqrt(2.0 * c)
    P = root * np.tanh(root * T + np.arctanh(k / root)) if k < root else root / np.tanh(root * T + np.arctanh(root / k))
    near = np.abs(x - z0) < 0.8
    slope = np.gradient(result.U[0], x)
    np.testing.assert_allclose(slope[near], (P * (x - z0) + e)[near], rtol=0, atol=0.04)
