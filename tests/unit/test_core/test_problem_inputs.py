"""What a problem is built from (#3088): each input is read as it is at the build, one that no solve reads is refused,
and nothing that another problem derived from its own inputs is taken for an input.

A problem's price of a place is read from the Hamiltonian and the Lagrangian that its solvers read: with no momentum
H = -V - f, and with no control L = V + f, so both hold V(t, x) + f(m) and the soft wall, written here.
"""

from __future__ import annotations

import copy
import dataclasses
import pickle
import re

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling.lions_correction import create_lions_source
from mfgarchon.alg.numerical.coupling.source_composition import compose_hjb_source
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.config import MFGSolverConfig, PicardConfig
from mfgarchon.core.coupling_costs import CombinedCost, InteractionCost, PotentialCost
from mfgarchon.core.hamiltonian import (
    L1ControlCost,
    QuadraticControlCost,
    SeparableHamiltonian,
    SeparableLagrangian,
)
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.mfg_problem import CouplingBinding
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import dirichlet_bc, no_flux_bc
from mfgarchon.geometry.meshes import Mesh1D
from mfgarchon.operators.interaction import GaussianKernel
from mfgarchon.operators.interaction.energy_functionals import PotentialEnergy
from mfgarchon.types.callable_protocols import CallableRefusedError
from mfgarchon.utils.validation import ValidationError

pytestmark = pytest.mark.filterwarnings("ignore")

X = np.linspace(0.0, 1.0, 11)
ONE = np.ones(11)


def V(t, x):
    return 0.4 * x[0] + t


def f(m):
    return 0.5 * m**2


def df(m):
    return 1.0 * m


def m_initial(x):
    return 1.0 + 0.5 * np.cos(np.pi * np.asarray(x[0]))


def u_terminal(x):
    return (np.asarray(x[0]) - 0.3) ** 2


def wall(x):
    return np.where(np.asarray(x[0]) < 0.15, 1.0, 0.0)


WALL = {"state_penalty": wall, "state_penalty_scale": 5.0}
AT_WALL = 5.0 * (X < 0.15)
PRICE = 0.4 * X + 0.3 + 0.5  # at t = 0.3 and m = 1


def H(cost=None, potential=V):
    return SeparableHamiltonian(cost or QuadraticControlCost(1.0), potential=potential, coupling=f, coupling_dm=df)


def L(potential=V):
    return SeparableLagrangian(QuadraticControlCost(1.0), potential=potential, coupling=f)


def grid(bounds=(0.0, 1.0), n=11, bc=None):
    return TensorProductGrid(bounds=[bounds], Nx_points=[n], boundary_conditions=bc or no_flux_bc(dimension=1))


def components(**given):
    return MFGComponents(m_initial=m_initial, u_terminal=u_terminal, **(given or {"hamiltonian": H()}))


def by_components(given=None, **inputs):
    inputs = {"geometry": grid(), "volatility": 0.3, "T": 0.4, "Nt": 4, **inputs}
    return MFGProblem(components=given or components(), **inputs)


def by_model(model=None, domain=None, conditions=None, Nt=4, **inputs):
    return MFGProblem(
        model=model or Model(hamiltonian=H(), volatility=0.3),
        domain=domain or grid(),
        conditions=conditions or Conditions(m_initial=m_initial, u_terminal=u_terminal, T=0.4),
        Nt=Nt,
        **inputs,
    )


def assert_priced(problem, price):
    """A Lagrangian takes one point at a time."""
    hamiltonian, lagrangian = problem.hamiltonian_class, problem.lagrangian_class
    read = -hamiltonian(t=0.3, x=(X,), p=np.zeros((11, 1)), m=ONE)
    np.testing.assert_allclose(read, price, rtol=0, atol=1e-13)
    read = [np.ravel(lagrangian(t=0.3, x=(x,), alpha=np.zeros(1), m=1.0))[0] for x in X]
    np.testing.assert_allclose(read, price, rtol=0, atol=1e-13)


# ---- one description of the game, as it is at the build --------------------------------------------------------------


def set_beside():
    given = components(hamiltonian=H())
    given.lagrangian = L()
    return by_components(given)


@pytest.mark.parametrize(
    "build",
    [lambda: Model(hamiltonian=H(), lagrangian=L()), lambda: components(hamiltonian=H(), lagrangian=L()), set_beside],
    ids=["Model", "MFGComponents", "one set beside the other"],
)
def test_a_hamiltonian_and_a_lagrangian_are_not_given_together(build):
    with pytest.raises(ValueError, match="lagrangian"):
        build()


@pytest.mark.parametrize(
    ("first", "changed"),
    [
        ({"hamiltonian": H(potential=None)}, {"hamiltonian": H()}),
        ({"lagrangian": L(potential=None)}, {"lagrangian": L()}),
        ({"lagrangian": L(potential=None)}, {"lagrangian": None, "hamiltonian": H()}),
        ({"hamiltonian": H(potential=None)}, {"hamiltonian": None, "lagrangian": L()}),
    ],
    ids=["H", "L", "L, then H", "H, then L"],
)
def test_components_are_read_as_they_are_at_the_build(first, changed):
    given = components(**first)
    for name, value in changed.items():
        setattr(given, name, value)
    assert_priced(by_components(given), PRICE)


def test_a_mesh_is_built_on_the_parameters_that_it_holds_at_the_build():
    mesh = Mesh1D(bounds=(0.0, 1.0), num_elements=10)
    mesh.generate_mesh()
    mesh.num_elements = 40
    np.testing.assert_allclose(by_components(geometry=mesh).geometry.get_spatial_grid()[:, 0], np.linspace(0, 1, 41))


# ---- an input that no solve reads --------------------------------------------------------------------------------------


UNREAD = {
    "constraints": [{"constraints": [wall]}, {"constraints": []}],
    "drift": [{"drift": d} for d in (lambda t, x, m: 0.0 * x[0], 0.05, 0.0, np.zeros(11))],
    "state_penalty_scale": [{"state_penalty_scale": 3.0}, {"state_penalty_scale": 0.5}],
    "suppress_warnings": [{"suppress_warnings": True}],
}


@pytest.mark.parametrize("build", [by_model, by_components])
@pytest.mark.parametrize(("name", "given"), [(name, row) for name, rows in UNREAD.items() for row in rows])
def test_an_input_that_no_solve_reads_is_refused(build, name, given):
    with pytest.raises(ValueError, match=re.escape(f"{name}=")):
        build(**given)


@pytest.mark.parametrize("domain", [grid(), None], ids=["a grid", "the default"])
@pytest.mark.parametrize("intervals", [[40], []])
def test_a_number_of_intervals_is_refused_without_the_bounds(domain, intervals):
    with pytest.raises(ValueError, match="spatial_discretization="):
        by_components(geometry=domain, spatial_discretization=intervals)


def test_a_drift_beside_a_model_is_refused():
    with pytest.raises(ValueError, match="drift_field"):
        Model(hamiltonian=H(), drift_field=lambda t, x, m: 0.0 * x[0])


@pytest.mark.parametrize("name", ["hamiltonian", "dH_dm", "dH_dp", "running_cost", "potential", "xmin", "Lx"])
def test_a_parameter_that_once_was_an_input_is_refused(name):
    given = MFGComponents(hamiltonian=H(), m_initial=m_initial, u_terminal=u_terminal, parameters={name: 2.0})
    with pytest.raises(ValueError, match=f"'{name}'"):
        by_components(given)


# ---- what a problem derived is not another problem's input -----------------------------------------------------------


CARRIERS = {
    "itself": lambda c: c,
    "copy.copy": copy.copy,
    "copy.deepcopy": copy.deepcopy,
    "replace": dataclasses.replace,
    "pickle": lambda c: pickle.loads(pickle.dumps(c)),
}


@pytest.mark.parametrize("carrier", list(CARRIERS))
@pytest.mark.parametrize("kind", ["hamiltonian", "lagrangian"])
def test_components_handed_on_carry_no_wall_of_the_first_problem(kind, carrier):
    """The wall is a cost, `state_penalty_scale` times the function, in H and in L alike, and each problem holds its
    own."""
    given = components(**{kind: H() if kind == "hamiltonian" else L()})
    before = dict(vars(given))
    first = by_components(given, **WALL)
    handed = CARRIERS[carrier](first.components)
    assert_priced(by_components(handed), PRICE)
    assert_priced(by_components(handed, **WALL), PRICE + AT_WALL)
    assert_priced(by_components(given, **WALL), PRICE + AT_WALL)
    assert_priced(first, PRICE + AT_WALL)
    assert vars(given) == before


@pytest.mark.parametrize("carrier", list(CARRIERS))
def test_the_components_of_the_other_form_are_refused(carrier):
    """They hold no field for the Model's coupling cost and volatility, which a problem built from them would lose."""
    first = by_model(Model(hamiltonian=H(), volatility=0.3, coupling_cost=PotentialCost(u_terminal)))
    with pytest.raises(ValueError, match=re.escape("MFGProblem(components=")):
        by_components(CARRIERS[carrier](first.components))


COMPOSED = {
    "H": lambda p: p.hamiltonian_class,
    "L": lambda p: p.lagrangian_class,
    "L's H": lambda p: p.lagrangian_class.as_hamiltonian(),
    "H's L": lambda p: p.hamiltonian_class.legendre_transform(),
    "L's H, by its transform": lambda p: p.lagrangian_class.legendre_transform(),
    "H's L's H": lambda p: p.hamiltonian_class.legendre_transform().legendre_transform(),
    "a smoothed H": lambda p: by_components(components(hamiltonian=H(L1ControlCost(1.0))), **WALL)
    .hamiltonian_class.regularize(0.05),
    "H's potential": lambda p: H(potential=p.hamiltonian_class._potential),
    "a copy's H": lambda p: copy.copy(p).hamiltonian_class,
    "a deep copy's H": lambda p: copy.deepcopy(p).hamiltonian_class,
}  # fmt: skip


@pytest.mark.parametrize("made", list(COMPOSED))
def test_an_operator_that_holds_a_problems_wall_is_refused_as_an_input(made):
    operator = COMPOSED[made](by_components(**WALL))
    kind = "lagrangian" if isinstance(operator, SeparableLagrangian) or made == "H's L" else "hamiltonian"
    with pytest.raises(ValueError, match=re.escape(f"MFGComponents({kind}=")):
        components(**{kind: operator})
    if kind == "hamiltonian":
        with pytest.raises(ValueError, match=re.escape("Model(hamiltonian=")):
            Model(hamiltonian=operator)
    components(**{kind: COMPOSED[made](by_components())} if made != "a smoothed H" else {"hamiltonian": H()})


@pytest.mark.parametrize("handed", ["the components", "the components' H", "the problem's H"])
def test_a_second_problem_on_another_network_reads_its_own(handed):
    from mfgarchon.extensions.topology import NetworkHamiltonian
    from mfgarchon.geometry.graph.network_geometry import GridNetwork

    def on(network, given):
        network.create_network()
        return MFGProblem(geometry=network, components=given, T=0.4, Nt=4)

    def given(hamiltonian):
        return MFGComponents(hamiltonian=hamiltonian, m_initial=lambda x: 1.0 + 0.5 * x, u_terminal=lambda x: 0.2 * x)

    shared = given(NetworkHamiltonian())
    first = on(GridNetwork(width=2, height=2), shared)
    second = on(
        GridNetwork(width=4, height=1),
        {
            "the components": shared,
            "the components' H": given(first.components.hamiltonian),
            "the problem's H": given(first.hamiltonian_class),
        }[handed],
    )
    for problem in (first, second):
        assert problem.hamiltonian_class.network_data is problem.geometry.network_data


# ---- a problem with one input changed --------------------------------------------------------------------------------


REBUILT = {
    "with_model": (lambda p, c: p.with_model(c), {"model": Model(hamiltonian=H(potential=None), volatility=0.45)}),
    "with_domain": (lambda p, c: p.with_domain(c), {"domain": grid(bc=dirichlet_bc(dimension=1, value=0.2))}),
    "with_conditions": (
        lambda p, c: p.with_conditions(c),
        {"conditions": Conditions(m_initial=lambda x: 0.0 * x[0] + 1.0, u_terminal=lambda x: 0.5 * x[0], T=0.7)},
    ),
    "solve(Nt=)": (lambda p, c: p, {"Nt": 8}),
}


@pytest.mark.parametrize("name", list(REBUILT))
def test_a_problem_with_one_input_changed_is_the_fresh_build_of_all_of_them(name):
    """Each of the other inputs moves the solve, so one that the change dropped would show."""
    change, changed = REBUILT[name]
    beside = {
        "source_term_hjb": lambda t, x, v, m: 3.0 * x[0],
        "source_term_fp": lambda t, x, v, m: 0.2 * (0.5 - x[0]),
        "nonlocal_operator": 0.3 * np.eye(11),
        **WALL,
    }

    def solved(problem, **given):
        result = problem.solve(max_iterations=2, tolerance=1e-6, verbose=False, **given)
        return np.concatenate([np.ravel(result.U), np.ravel(result.M)])

    rebuilt = change(by_model(**beside), *changed.values())
    built = by_model(**changed, **beside)
    fresh = solved(built)
    np.testing.assert_array_equal(solved(rebuilt, **({"Nt": 8} if name == "solve(Nt=)" else {})), fresh)
    if name == "solve(Nt=)":
        pair = {"hjb_solver": HJBFDMSolver(built), "fp_solver": FPFDMSolver(built)}
        np.testing.assert_array_equal(solved(rebuilt, Nt=8, **pair), fresh)
    for left_out in ("source_term_hjb", "source_term_fp", "nonlocal_operator", "state_penalty_scale"):
        less = {k: v for k, v in beside.items() if k != left_out}
        assert np.abs(solved(by_model(**changed, **less)) - fresh).max() > 1e-4


@pytest.mark.parametrize(
    ("named", "call"),
    [
        ("Nt=", lambda: by_model().solve(Nt=8, hjb_solver=HJBFDMSolver(by_model()), fp_solver=FPFDMSolver(by_model()))),
        (
            "nonlocal_operator",
            lambda: by_model(nonlocal_operator=np.ones((1, by_model().geometry.num_spatial_points))).solve(
                max_iterations=1, verbose=False
            ),
        ),
        ("state_penalty", lambda: by_model(state_penalty=lambda x: np.maximum(0.0, x - 0.5))),
        ("state_penalty", lambda: by_model(state_penalty=lambda x: x[2])),
        ("state_penalty", lambda: by_model(state_penalty=lambda x: np.emath.sqrt(x[0] - 0.5))),
    ],
    ids=[
        "solvers of the problem's own number of steps",
        "an operator that returns one number",
        "a wall of a number x",
        "a wall of a third coordinate",
        "a wall of complex values",
    ],
)
def test_a_part_that_does_not_fit_the_problem_is_refused(named, call):
    with pytest.raises((ValueError, ValidationError, CallableRefusedError), match=re.escape(named)):
        call()


@pytest.mark.parametrize(
    "given",
    [
        {"scheme": "fvm_upwind"},
        {"config": MFGSolverConfig(picard=PicardConfig(max_iterations=1))},
        {"tolerance": 0.5},
        {"tolerance": 0.5, "absolute_tolerance": 1e-3},
    ],
    ids=["scheme", "config", "tolerance", "absolute_tolerance"],
)
def test_a_solve_on_another_number_of_steps_takes_each_of_its_settings(given):
    def solved(problem, **given):
        return np.ravel(problem.solve(verbose=False, **given).U)

    fresh = by_model(Nt=8)
    expected = solved(fresh, **given)
    np.testing.assert_array_equal(solved(by_model(), Nt=8, **given), expected)
    assert np.abs(solved(fresh, **dict(list(given.items())[:-1])) - expected).max() > 1e-8


# ---- a coupling cost bound to another problem ------------------------------------------------------------------------


class Kept:
    """A user's cost that binds once, and hands that energy to every problem after."""

    def __init__(self, cost):
        self.cost, self.energy = cost, None

    def bind(self, problem):
        if self.energy is None:
            self.energy = self.cost.bind(problem)
        return self.energy


def interaction():
    return InteractionCost(GaussianKernel(amplitude=1.0, length_scale=0.25))


COSTS = {
    "a potential": lambda: PotentialCost(u_terminal),
    "an interaction": interaction,
    "their sum": lambda: CombinedCost([PotentialCost(u_terminal), interaction()]),
}


@pytest.mark.parametrize("field", ["coupling_cost", "terminal_coupling"])
@pytest.mark.parametrize("cost", list(COSTS))
def test_an_energy_bound_on_another_domain_is_refused(cost, field):
    """On the shifted domain the weights are the same but for rounding, and the nodes tell. A cost that binds afresh is
    taken on either."""

    def moved(cost, bounds):
        return by_model(Model(hamiltonian=H(), volatility=0.3, **{field: cost})).with_domain(grid(bounds))

    kept = Kept(COSTS[cost]())
    in_a_sum = CombinedCost([Kept(COSTS[cost]()), PotentialCost(u_terminal)])
    for refused, bounds in ((kept, (0.0, 2.0)), (kept, (1.0, 2.0)), (in_a_sum, (1.0, 2.0))):
        moved(COSTS[cost](), bounds)
        with pytest.raises(ValueError, match=re.escape(f"Model({field}=")):
            moved(refused, bounds)
    by_model(Model(hamiltonian=H(), volatility=0.3, **{field: kept}))


def test_an_energy_that_a_user_built_is_compared_by_its_weights():
    """A refusal leaves nothing on it: its own domain takes it after another refused it."""

    class Built:
        energy = PotentialEnergy(np.sin(3.0 * X), np.r_[0.05, np.full(9, 0.1), 0.05])

        def bind(self, problem):
            return self.energy

    model = Model(hamiltonian=H(), volatility=0.3, coupling_cost=Built())
    with pytest.raises(ValueError, match="Built"):
        by_model(model, grid((0.0, 2.0)))
    assert by_model(model).coupling_energy is Built.energy
    with pytest.raises(ValueError, match=re.escape("create_lions_source(energy)")):
        by_components(geometry=grid((0.0, 2.0)), source_term_hjb=create_lions_source(Built.energy))


GRIDS = {
    "a plane": lambda: TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 2.0)], Nx_points=[9, 7], boundary_conditions=no_flux_bc(dimension=2)
    ),
    "graded": lambda: TensorProductGrid(
        bounds=[(0.0, 1.0)], Nx_points=[11], spacing_type="custom", custom_coordinates=[X**2],
        boundary_conditions=no_flux_bc(dimension=1),
    ),
    "periodic": lambda: TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], periodic_dims=(0,)),
}  # fmt: skip


@pytest.mark.parametrize(
    ("domain", "cost"), [("a plane", "their sum"), ("graded", "their sum"), ("periodic", "a potential")]
)
def test_each_library_cost_is_bound_on_the_problems_own_measure(domain, cost):
    def wave(x):
        return np.cos(2 * np.pi * np.asarray(x[0]))

    parts = PotentialCost(wave) if cost == "a potential" else PotentialCost(wave) + interaction()
    model = Model(
        hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0)), volatility=0.3,
        coupling_cost=parts, terminal_coupling=parts,
    )  # fmt: skip
    problem = by_model(model, GRIDS[domain](), Conditions(m_initial=lambda x: 1.0 + 0.0 * x[0], u_terminal=wave, T=0.4))
    weights = np.ravel(problem.spatial_measure().weights)
    for energy in (problem.coupling_energy, problem.terminal_energy):
        np.testing.assert_array_equal(np.ravel(energy.weights), weights)


def test_a_binding_that_is_handed_over_is_the_problems_own():
    def costed():
        cost = PotentialCost(lambda x: 0.5 * x[0])
        return by_model(Model(hamiltonian=H(), volatility=0.3, coupling_cost=cost, terminal_coupling=cost))

    problem, another = costed(), costed()
    x, levels = X[:, None], np.ones((5, 11))

    def terminal(p):
        return CouplingBinding(p.terminal_energy, x, p.declared_terminal_coupling)

    def running(p):
        return CouplingBinding(p.coupling_energy, x, p.declared_coupling_cost)

    np.testing.assert_allclose(problem.terminal_value(ONE, binding=terminal(problem)), u_terminal((X,)) + 0.5 * X)
    source = compose_hjb_source(problem, levels, 0.0 * levels, binding=running(problem))
    np.testing.assert_allclose(source(0.0, x, hjb_step=0), 0.5 * X, rtol=0, atol=1e-14)
    with pytest.raises(NotImplementedError, match="terminal coupling"):
        problem.terminal_value(ONE, binding=terminal(another))
    with pytest.raises(NotImplementedError, match="coupling cost"):
        compose_hjb_source(problem, levels, 0.0 * levels, binding=running(another))


def test_a_solvers_binding_on_the_nodes_of_another_mesh_is_refused():
    import skfem

    from mfgarchon.alg.numerical.fem import HJBFEMSolver
    from mfgarchon.alg.numerical.fem.mesh_adapter import skfem_to_meshdata
    from mfgarchon.geometry.meshes.mesh_2d import Mesh2D

    cost = interaction()

    def solver(width):
        made = skfem.MeshTri.init_tensor(width * np.linspace(0, 1, 5), np.linspace(0, 1, 5))
        mesh = Mesh2D(domain_type="rectangle", bounds=(0.0, width, 0.0, 1.0))
        mesh.mesh_data = skfem_to_meshdata(made)
        mesh.boundary_conditions = no_flux_bc(dimension=2)
        model = Model(
            hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0)), volatility=0.3,
            coupling_cost=cost, terminal_coupling=cost,
        )  # fmt: skip
        flat = Conditions(m_initial=lambda x: 1.0 + 0.0 * x[0], u_terminal=lambda x: 0.0 * x[0], T=0.4)
        problem = by_model(model, mesh, flat)
        return problem, HJBFEMSolver(problem, order=1)

    (problem, own), (_, other) = solver(1.0), solver(1.25)
    m = np.ones((5, problem.num_spatial_points))
    problem.terminal_value(m[-1], binding=own.terminal_binding())
    compose_hjb_source(problem, m, 0.0 * m, binding=own.coupling_binding())
    with pytest.raises(ValueError, match=re.escape("Model(terminal_coupling=")):
        problem.terminal_value(m[-1], binding=other.terminal_binding())
    with pytest.raises(ValueError, match=re.escape("Model(coupling_cost=")):
        compose_hjb_source(problem, m, 0.0 * m, binding=other.coupling_binding())


def test_a_source_that_reads_an_energy_reads_this_domains():
    model = Model(hamiltonian=H(), volatility=0.3, coupling_cost=PotentialCost(lambda x: 0.5 * x[0]))
    energy = by_model(model).coupling_energy
    problem = by_components(source_term_hjb=create_lions_source(energy))
    levels = np.ones((5, 11))
    source = compose_hjb_source(problem, levels, 0.0 * levels)
    np.testing.assert_allclose(source(0.0, X[:, None], hjb_step=0), 0.5 * X, rtol=0, atol=1e-14)
    for bounds in ((0.0, 2.0), (1.0, 2.0)):
        for name in ("source_term_hjb", "source_term_fp"):
            with pytest.raises(ValueError, match=re.escape("create_lions_source(energy)")):
                by_components(geometry=grid(bounds), **{name: create_lions_source(energy)})
