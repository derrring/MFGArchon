"""A mean field game on a network: its Hamiltonian, its two HJB solvers and its FP solver.

On a graph with weights ``W``, Laplacian ``L`` and ``D = sigma^2 / 2``, node i's equations are

    -du_i/dt + rho_i(t) u_i + sum_j W_ij max(u_i - u_j, 0)^2 / 2 + D (L u)_i = V_i(t) + f_i(t, m),
    dm_i/dt = sum_j (a_ji m_j - a_ij m_i) - D (L m)_i,    a_ij = W_ij max(u_i - u_j, 0).

A value function is chosen and V computed from it, by the step that a solver takes, written here. The density has no
source on a network, so its reference is the step's own matrix.
"""

from __future__ import annotations

import re

import pytest

import numpy as np
from scipy.sparse import csr_matrix

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling import FictitiousPlayIterator, FixedPointIterator, NewtonMFGSolver
from mfgarchon.alg.numerical.coupling.graph_coupling import AdjacencyCoupling
from mfgarchon.alg.numerical.coupling.graph_mfg_solver import GraphMFGSolver
from mfgarchon.alg.numerical.coupling.multi_population_iterator import MultiPopulationIterator
from mfgarchon.alg.numerical.coupling.regime_switching_iterator import RegimeSwitchingIterator
from mfgarchon.alg.numerical.network_solvers.fp_network import FPNetworkSolver
from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver, NetworkPolicyIterationHJBSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.multi_population import MultiPopulationProblem
from mfgarchon.core.regime_switching import RegimeSwitchingConfig
from mfgarchon.extensions.topology import NetworkHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.boundary.applicator_graph import GraphBCConfig, GraphBCType, NodeBC
from mfgarchon.geometry.graph.network_geometry import CustomNetwork
from mfgarchon.utils.exceptions import ConvergenceError, NumericalInstabilityError

pytestmark = pytest.mark.filterwarnings("ignore")

N, NT, T, SIGMA = 6, 6, 0.3, 0.6
DT, D = T / NT, SIGMA**2 / 2
NODES, TIMES = np.arange(N), np.linspace(0.0, T, NT + 1)
W = np.zeros((N, N))
for _i, _j, _w in ((0, 1, 1.0), (1, 2, 0.6), (2, 3, 1.7), (3, 4, 0.9), (4, 5, 1.3), (0, 5, 0.4), (1, 4, 2.1)):
    W[_i, _j] = W[_j, _i] = _w
L = np.diag(W.sum(axis=1)) - W


def value(t):
    return (1.0 + 2.0 * t) * np.cos(1.3 * NODES + 0.4) + np.sin(6.0 * t)


def density(t):
    return (1.0 + 0.5 * np.sin(NODES + 3.0 * t)) / N


def rates(u):
    return W * np.maximum(u[:, None] - u, 0.0)


def control_part(u):
    return (rates(u) ** 2 / np.where(W > 0, W, 1.0)).sum(axis=1) / 2


def crowd(t, node, m):
    return (1.0 + t) * m[node] * m[(node + 1) % N]


def coupling(t, m, own):
    return np.array([crowd(t, i, m) for i in NODES]) if own else m**2 / 2


def network(kind=None, given=0.0, *, node=0):
    # An edge's two weights differ by one rounding, as they do in a matrix that was computed
    net = CustomNetwork(csr_matrix(np.triu(W) + np.nextafter(np.tril(W), 2.0 * np.tril(W))))
    if kind is not None:
        what = {"rule": given} if kind is GraphBCType.CUSTOM else {"value": given}
        net.set_boundary_conditions(GraphBCConfig(node_bcs=[NodeBC(nodes=[node], bc_type=kind, **what)]))
    return net


def rate(t, x):
    return (1.0 + t) * (-1.0) ** x * (1.0 + 0.5 * x)


def problem(hamiltonian=None, domain=None, *, sigma=SIGMA, m0=lambda x: 1.0 / N, u_T=lambda x: 0.0, rate=None, **given):
    return MFGProblem(
        model=Model(hamiltonian=hamiltonian or NetworkHamiltonian(), volatility=sigma, discount_rate=rate),
        domain=domain or network(),
        conditions=Conditions(m_initial=m0, u_terminal=u_T, T=T),
        Nt=NT,
        **given,
    )


# --- The Hamiltonian --------------------------------------------------------------------------------------------------


def test_the_hamiltonian_is_the_legendre_transform_of_the_cost_of_the_rates():
    """``L(a) = sum_j a_j^2 / (2 W_ij)`` over the rates a >= 0 along node i's edges."""
    rng, u, m = np.random.default_rng(0), value(0.1), density(0.1)
    V = np.sin(2.0 * NODES)
    H = NetworkHamiltonian(node_potential_func=lambda t, node: t * V[node], node_interaction_func=crowd).bind(network())
    for i in NODES:
        at = {"t": 0.1, "x": int(i), "p": u, "m": m}
        cost = np.where(W[i] > 0, 1.0 / (2.0 * np.where(W[i] > 0, W[i], 1.0)), np.inf)
        source = 0.1 * V[i] + crowd(0.1, i, m)
        best = H.optimal_control(**at)
        moved = np.where(W[i] > 0, best + rng.uniform(-0.3, 0.3, (200, N)), 0.0).clip(0.0)
        gains = [a @ (u[i] - u) - (np.where(a > 0, cost, 0.0) * a**2).sum() for a in (best, *moved)]
        np.testing.assert_allclose(H(**at) + source, gains[0], rtol=1e-13)
        assert max(gains) == gains[0]
        np.testing.assert_allclose(H.dp(**at), best.sum() * np.eye(N)[i] - best, rtol=1e-13)
        np.testing.assert_allclose(H.dm(**at), -1.1 * m[(i + 1) % N], rtol=1e-7)
        np.testing.assert_allclose(H.source_term(t=0.1, x=int(i), m=m), source, rtol=1e-13)


@pytest.mark.parametrize("population", [0, 1])
def test_a_population_of_a_stacked_density_reads_its_own(population):
    def product(t, node, m):
        return m[node] * m[N + node]

    default, given = (
        NetworkHamiltonian(node_interaction_func=f, population_index=population).bind(network())
        for f in (None, product)
    )
    stacked = np.r_[density(0.0), density(0.4)]
    own, other = (stacked[k * N :][:N] for k in (population, 1 - population))
    for i in range(N):
        at = {"t": 0.0, "x": i, "p": np.zeros(N), "m": stacked}
        np.testing.assert_allclose(default.source_term(t=0.0, x=i, m=stacked), own[i] ** 2 / 2, rtol=1e-14)
        np.testing.assert_allclose(default.dm(**at), -own[i], rtol=1e-14)
        np.testing.assert_allclose(given.dm(**at), -other[i], rtol=1e-7)


@pytest.mark.parametrize("node", [2, np.int64(2), np.array([2])], ids=["an int", "a numpy int", "one entry"])
def test_a_node_is_read_as_that_node(node):
    H = NetworkHamiltonian(node_potential_func=lambda t, node: 10.0 * node).bind(network())
    assert H.node_potential_value(t=0.0, x=node) == 20.0


@pytest.mark.parametrize("node", [np.array([1, 2]), np.array([2.0]), 2.5, True, -1, N], ids=str)
def test_what_is_not_one_of_the_nodes_is_refused(node):
    with pytest.raises((TypeError, ValueError), match="optimal_control"):
        NetworkHamiltonian().bind(network()).optimal_control(t=0.0, x=node, p=value(0.0), m=density(0.0))


# --- The value function -----------------------------------------------------------------------------------------------


def an_own_hamiltonian(t, node, neighbors, p, m):
    """Twice the built-in control part, with the crowd's cost in it."""
    part = sum(W[node, j] * max(p[node] - p[j], 0.0) ** 2 for j in neighbors)
    return part - crowd(t, node, m) - ode_potential(t, node, part=2.0, own=True)


def ode_potential(t, node, *, part=1.0, own, sigma=SIGMA, rho=0.0):
    step = min(int(t / DT), NT - 1)
    slope = 2.0 * np.cos(1.3 * NODES + 0.4) + 6.0 * np.cos(6.0 * t)
    left = -slope + rho * value(t) + part * control_part(value(t)) + sigma**2 / 2 * (L @ value(t))
    return float((left - coupling(t, density(TIMES[step + 1]), own))[node])


@pytest.mark.parametrize("scheme", ["RK45", "BDF"])
@pytest.mark.parametrize(
    "given",
    ["the default coupling", "a coupling", "a whole Hamiltonian", "no diffusion", "a discount", "a solve's discount"],
)
def test_the_value_function_solves_the_nodes_equations(given, scheme):
    own, sigma = given != "the default coupling", 0.0 if given == "no diffusion" else SIGMA
    discounted = given in ("a discount", "a solve's discount")
    if given == "a whole Hamiltonian":
        H = NetworkHamiltonian(an_own_hamiltonian)
    else:
        H = NetworkHamiltonian(
            node_potential_func=lambda t, node: ode_potential(
                t, node, own=own, sigma=sigma, rho=rate(t, node) if discounted else 0.0
            ),
            node_interaction_func=crowd if own else None,
        )
    built = problem(H, sigma=sigma, rate={"a discount": rate, "a solve's discount": 1.5}.get(given))
    solver = NetworkHJBSolver(built, scheme=scheme, tolerance=1e-9)
    of_solve = {"discount_rate": rate} if given == "a solve's discount" else {}
    solved = solver.solve_hjb_system(np.array([density(t) for t in TIMES]), value(T), **of_solve)
    np.testing.assert_allclose(solved, [value(t) for t in TIMES], rtol=0, atol=1e-6)


def test_a_cost_that_lasts_one_step_is_paid():
    """Longer steps of the integrator, which nothing else calls for here, pass over it."""
    H = NetworkHamiltonian(
        node_potential_func=lambda t, node: 8.0 * (TIMES[2] < t < TIMES[3]),
        node_interaction_func=lambda t, node, m: 0.0,
    )
    solved = NetworkHJBSolver(problem(H), scheme="BDF").solve_hjb_system(np.ones((NT + 1, N)) / N, np.zeros(N))
    np.testing.assert_allclose(solved[0], 8.0 * DT, rtol=1e-3)


def held_value(t, node):
    return float(value(t)[node])


@pytest.mark.parametrize("sigma", ["the problem's", "the solve's", "none"])
@pytest.mark.parametrize("kind", [None, *(k for k in GraphBCType if k is not GraphBCType.CUSTOM)], ids=str)
@pytest.mark.parametrize("own", [False, True], ids=["the default coupling", "a coupling and a discount"])
def test_policy_iteration_solves_each_implicit_step(own, kind, sigma):
    """At a node whose value a condition holds, the potential is off by 50, and no other node reads that. A condition of
    another kind leaves its node as the others, and its value is off instead."""
    held = kind in (GraphBCType.DIRICHLET, GraphBCType.ABSORBING)
    own_sigma = {"the problem's": SIGMA, "the solve's": 0.1, "none": 0.0}[sigma]
    diffusion = 0.0 if sigma == "none" else D

    def potential(t, node):
        left = (value(t) - value(t + DT)) / DT + control_part(value(t)) + diffusion * (L @ value(t))
        if own:
            left += rate(t, node) * value(t + DT)
        off = -50.0 if held and node == 0 else 0.0
        return float((left - coupling(t, density(t + DT), own))[node]) + off

    H = NetworkHamiltonian(node_potential_func=potential, node_interaction_func=crowd if own else None)
    given = held_value if held else 0.0
    of_solve = {"volatility": SIGMA, "discount_rate": rate if own else 0.0} if sigma == "the solve's" else {}
    built = problem(H, network(kind, given), sigma=own_sigma, rate=1.5 if of_solve else rate if own else None)
    solved = NetworkPolicyIterationHJBSolver(built).solve_hjb_system(
        np.array([density(t) for t in TIMES]), value(T), **of_solve
    )
    np.testing.assert_allclose(solved, [value(t) for t in TIMES], rtol=0, atol=1e-10)


def test_a_rule_at_a_node_is_applied_to_the_values_of_its_step():
    def rule(t, node, field):
        return field[node] + (10.0 * field[1] if t == 0.0 else 0.0)

    solve = [
        NetworkPolicyIterationHJBSolver(problem(domain=domain)).solve_hjb_system(np.ones((NT + 1, N)), value(T))
        for domain in (network(), network(GraphBCType.CUSTOM, rule))
    ]
    np.testing.assert_allclose(solve[1][0], solve[0][0] + 10.0 * solve[0][0, 1] * (NODES == 0), rtol=1e-13)
    np.testing.assert_array_equal(solve[1][1:], solve[0][1:])


def test_a_step_that_does_not_reach_its_policy_is_an_error_or_is_recorded():
    built, m = problem(), np.ones((NT + 1, N))
    with pytest.raises(ConvergenceError, match="policy iteration"):
        NetworkPolicyIterationHJBSolver(built, max_policy_iterations=1).solve_hjb_system(m, value(T))
    recording = NetworkPolicyIterationHJBSolver(built, max_policy_iterations=1, on_inner_failure="record")
    recording.solve_hjb_system(m, value(T))
    assert recording.inner_solve_failures()
    default = NetworkPolicyIterationHJBSolver(built)
    default.solve_hjb_system(m, value(T))
    assert not default.inner_solve_failures()


def test_an_integration_that_stops_short_is_an_error():
    """The integral of the potential diverges at t = 0.1."""
    H = NetworkHamiltonian(node_potential_func=lambda t, node: 1.0 / (t - 0.1) ** 2)
    with pytest.raises(NumericalInstabilityError, match=r"t = 0\.1"):
        NetworkHJBSolver(problem(H)).solve_hjb_system(np.ones((NT + 1, N)), np.zeros(N))


# --- The density ------------------------------------------------------------------------------------------------------


def entering(t, node):
    return 0.1 + t + 0.01 * node


NODE_CONDITIONS = {
    "none": (None, 0.0, lambda t, m: m),
    "an exit": (GraphBCType.ABSORBING, 0.0, lambda t, m: np.where(NODES == 0, 0.0, m)),
    "an entry": (GraphBCType.SOURCE, entering, lambda t, m: np.where(NODES == 0, entering(t, 0), m)),
    "a rule": (
        GraphBCType.CUSTOM,
        lambda t, node, field: t * field[node + 1],
        lambda t, m: np.where(NODES == 0, t * m[1], m),
    ),
    "a held value": (GraphBCType.DIRICHLET, 5.0, lambda t, m: m),
}


@pytest.mark.parametrize("sigma", ["the problem's", "the solve's"])
@pytest.mark.parametrize("condition", list(NODE_CONDITIONS))
@pytest.mark.parametrize("scheme", ["explicit", "implicit"])
def test_the_density_moves_by_the_rates_and_the_laplacian(scheme, condition, sigma):
    """The rates are read at the step's start, and a node's condition at the step's end."""
    kind, given, at_the_node = NODE_CONDITIONS[condition]
    u = np.array([value(t) for t in TIMES])
    m = [density(0.0)]
    for n in range(NT):
        a = rates(u[n])
        moved = m[n] + DT * (a.T @ m[n] - a.sum(axis=1) * m[n])
        spread = moved - DT * D * (L @ m[n]) if scheme == "explicit" else np.linalg.solve(np.eye(N) + DT * D * L, moved)
        m.append(at_the_node(TIMES[n + 1], spread))
    built = problem(domain=network(kind, given), sigma=SIGMA if sigma == "the problem's" else 0.1)
    solver = FPNetworkSolver(built, scheme=scheme)
    solved = solver.solve_fp_system(m[0], u, **({} if sigma == "the problem's" else {"volatility": SIGMA}))
    np.testing.assert_allclose(solved, m, rtol=1e-12)
    if condition in ("none", "a held value"):
        np.testing.assert_allclose(solved.sum(axis=1), m[0].sum(), rtol=1e-13)


def test_a_solve_with_no_density_given_starts_from_the_problems():
    built = problem(m0=lambda x: density(0.0)[x])
    solver = FPNetworkSolver(built)
    np.testing.assert_array_equal(solver.solve(), solver.solve_fp_system(density(0.0)))


# --- The problem ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("entry", [float, np.atleast_1d], ids=["a number", "one entry"])
def test_a_condition_is_read_at_each_node(entry):
    built = problem(m0=lambda x: entry([0.3, 0.1, 0.2, 0.15, 0.05, 0.4][x]), u_T=lambda x: entry(0.5 * x))
    np.testing.assert_array_equal(built.get_m_initial(), [0.3, 0.1, 0.2, 0.15, 0.05, 0.4])
    np.testing.assert_array_equal(built.get_u_terminal(), 0.5 * NODES)
    np.testing.assert_array_equal(built.terminal_value(None), 0.5 * NODES)
    assert (built.initial_mass, built.initial_mass_measure) == (pytest.approx(1.2), "node-sum")


# --- What is refused --------------------------------------------------------------------------------------------------

SOLVERS = {s.__name__: s for s in (NetworkHJBSolver, NetworkPolicyIterationHJBSolver, FPNetworkSolver)}
RATE_READERS = ("NetworkPolicyIterationHJBSolver", "FPNetworkSolver")


class _Own(NetworkHamiltonian):
    def optimal_control(self, t, x, p, m):
        return 0.0 * p


def _directed():
    graph = W.copy()
    graph[0, 1] *= 1.0 + 1e-9
    return CustomNetwork(csr_matrix(graph))


def _by_components(**given):
    components = MFGComponents(m_initial=lambda x: 1.0 / N, u_terminal=lambda x: 0.0, **given)
    return MFGProblem(geometry=network(), components=components, T=T, Nt=NT, volatility=SIGMA)


REFUSED_PROBLEMS = {
    "a grid's Hamiltonian": (
        lambda: problem(SeparableHamiltonian(QuadraticControlCost(1.0))),
        TypeError,
        "SeparableHamiltonian",
    ),
    "a class of the user's": (lambda: problem(_Own()), TypeError, "_Own"),
    "a graph with directions": (lambda: problem(domain=_directed()), ValueError, "symmetric"),
    "conditions in the components": (
        lambda: _by_components(hamiltonian=NetworkHamiltonian(), boundary_conditions=no_flux_bc(dimension=1)),
        ValueError,
        "boundary_conditions",
    ),
    "a text at a node": (lambda: problem(m0=lambda x: "0.2" if x == 2 else 0.2), TypeError, "node 2"),
    "an index that is no node": (lambda: network().node_x(-1), ValueError, "-1"),
    "two entries at a node": (lambda: problem(m0=lambda x: np.array([0.1, 0.2])), ValueError, "node 0"),
    "a whole Hamiltonian beside a potential": (
        lambda: NetworkHamiltonian(an_own_hamiltonian, node_potential_func=lambda t, node: 0.0),
        ValueError,
        "hamiltonian_func",
    ),
    "a read with no graph": (lambda: NetworkHamiltonian().source_term(0.0, 0, np.ones(N)), RuntimeError, "bound to no"),
}


@pytest.mark.parametrize("what", list(REFUSED_PROBLEMS))
def test_a_problem_that_its_solvers_would_misread_is_refused(what):
    build, error, named = REFUSED_PROBLEMS[what]
    with pytest.raises(error, match=named):
        build()


def _on_a_grid():
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[N], boundary_conditions=no_flux_bc(dimension=1))
    return problem(SeparableHamiltonian(QuadraticControlCost(1.0)), grid)


REFUSED_SOLVERS = {
    **{f"{s}: a problem on a grid": (s, _on_a_grid, {}, "TensorProductGrid|network_solver") for s in SOLVERS},
    **{
        f"{s}: a population of a stack": (s, lambda: problem(NetworkHamiltonian(population_index=1)), {}, "population")
        for s in SOLVERS
    },
    **{
        f"{s}: a whole Hamiltonian": (
            s,
            lambda: problem(NetworkHamiltonian(an_own_hamiltonian)),
            {},
            "hamiltonian_func",
        )
        for s in RATE_READERS
    },
    **{
        f"{s}: a source": (s, lambda: problem(source_term_hjb=lambda t, x, v, m: 1.0), {}, "source_term_hjb=")
        for s in ("NetworkHJBSolver", "NetworkPolicyIterationHJBSolver")
    },
    **{
        f"{s}: an operator": (s, lambda: problem(nonlocal_operator=np.eye(N)), {}, "nonlocal_operator=")
        for s in ("NetworkHJBSolver", "NetworkPolicyIterationHJBSolver")
    },
    "FPNetworkSolver: a source": (
        "FPNetworkSolver",
        lambda: problem(source_term_fp=lambda t, x, v, m: 1.0),
        {},
        "source_term_fp=",
    ),
    "NetworkHJBSolver: a node's condition": (
        "NetworkHJBSolver",
        lambda: problem(domain=network(GraphBCType.DIRICHLET, 1.0)),
        {},
        "node boundary conditions",
    ),
    "NetworkPolicyIterationHJBSolver: a tolerance that nothing reads": (
        "NetworkPolicyIterationHJBSolver",
        problem,
        {"policy_tolerance": 1e-3},
        "policy_tolerance",
    ),
    **{
        f"FPNetworkSolver: {name}": ("FPNetworkSolver", problem, {name: given}, name)
        for name, given in (("scheme", "upwind"), ("max_iterations", 5), ("tolerance", 1e-3))
    },
    "FPNetworkSolver: another diffusion": (
        "FPNetworkSolver",
        problem,
        {"diffusion_coefficient": 0.1},
        "diffusion_coefficient",
    ),
}


@pytest.mark.parametrize("what", list(REFUSED_SOLVERS))
def test_a_solver_refuses_what_it_would_not_read(what):
    solver, build, given, named = REFUSED_SOLVERS[what]
    built = build()
    with pytest.raises((NotImplementedError, ValueError), match=named):
        SOLVERS[solver](built, **given)


@pytest.mark.parametrize("solver", list(SOLVERS))
@pytest.mark.parametrize(
    "given",
    [{"volatility": np.full(N, 0.3), "volatility_kind": "field"}, {"volatility": lambda t, x: 0.3}],
    ids=["a field", "a function"],
)
def test_a_volatility_that_varies_is_refused(solver, given):
    built = SOLVERS[solver](problem())
    solve = built.solve_fp_system if solver == "FPNetworkSolver" else built.solve_hjb_system
    first = density(0.0) if solver == "FPNetworkSolver" else np.ones((NT + 1, N))
    second = np.zeros((NT + 1, N)) if solver == "FPNetworkSolver" else np.zeros(N)
    with pytest.raises(NotImplementedError, match="volatility"):
        solve(first, second, **given)


def test_an_fp_solve_refuses_a_step_that_takes_more_than_a_node_holds():
    with pytest.raises(ValueError, match="explicit"):
        FPNetworkSolver(problem(sigma=6.0)).solve_fp_system(np.eye(N)[0])


def test_the_fp_solver_does_not_name_the_density_that_a_nodes_condition_holds():
    assert FPNetworkSolver(problem()).prescribed_density(1) is None
    with pytest.raises(NotImplementedError, match="prescribed_density"):
        FPNetworkSolver(problem(domain=network(GraphBCType.ABSORBING))).prescribed_density(1)


def _coupled(route):
    problems = [problem(), problem()]
    hjbs = [NetworkPolicyIterationHJBSolver(p) for p in problems]
    fps = [FPNetworkSolver(p) for p in problems]
    exchange = np.array([[-0.5, 0.5], [0.5, -0.5]])
    if route == "Graph":
        return GraphMFGSolver(problems, AdjacencyCoupling(np.maximum(exchange, 0.0)), hjbs, fps).solve()
    if route == "RegimeSwitching":
        return RegimeSwitchingIterator(problems, RegimeSwitchingConfig(transition_matrix=exchange), hjbs, fps).solve()
    if route.startswith("MultiPopulation"):
        k = int(route[-1])
        many = MultiPopulationProblem(populations=problems[:k], population_names=["a", "b"][:k])
        return MultiPopulationIterator(many, hjbs[:k], fps[:k]).solve()
    coupler = {"FixedPoint": FixedPointIterator, "FictitiousPlay": FictitiousPlayIterator, "Newton": NewtonMFGSolver}
    return coupler[route](problems[0], hjbs[0], fps[0]).solve(verbose=False)


@pytest.mark.parametrize(
    "route",
    ["FixedPoint", "FictitiousPlay", "Newton", "Graph", "RegimeSwitching", "MultiPopulation, 1", "MultiPopulation, 2"],
)
def test_no_coupled_solve_takes_a_network(route):
    """This one has dimension 1, as an interval has."""
    with pytest.raises((ValueError, NotImplementedError), match=re.escape("CustomNetwork") + "|CartesianGrid"):
        _coupled(route)
