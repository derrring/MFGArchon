"""A problem after its build (#3088): what it holds refuses a change, and each route that solves it refuses an input that
it would not read.

Solvers read a problem's inputs in several places, some of them once and some at each step. So a write to one after the
build, or a subclass's own version of one, would have some of them solve another problem, with no error.
"""

from __future__ import annotations

import array
import collections
import copy
import copyreg
import dataclasses
import functools
import pickle
import re
import types
import typing

import pytest

import numpy as np
import scipy.sparse as sp

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling import FixedPointIterator
from mfgarchon.alg.numerical.coupling.graph_mfg_solver import GraphMFGSolver
from mfgarchon.alg.numerical.coupling.lions_correction import create_lions_source, create_nonlocal_source
from mfgarchon.alg.numerical.coupling.mfg_residual import MFGResidual
from mfgarchon.alg.numerical.coupling.multi_population_iterator import MultiPopulationIterator
from mfgarchon.alg.numerical.coupling.regime_switching_iterator import RegimeSwitchingIterator
from mfgarchon.alg.numerical.coupling.source_composition import compose_hjb_source
from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
from mfgarchon.alg.numerical.hjb_solvers.hjb_howard import HJBHowardSolver
from mfgarchon.alg.optimization.optimal_transport.wasserstein_solver import WassersteinSolverConfig
from mfgarchon.config import PicardConfig
from mfgarchon.core.base_problem import MFGProblemProtocol
from mfgarchon.core.coupling_costs import PotentialCost
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.geometry import PointCloudGeometry, TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, dirichlet_bc, no_flux_bc
from mfgarchon.geometry.implicit import Hypersphere
from mfgarchon.geometry.meshes import Mesh1D
from mfgarchon.operators.integro_diff.levy_integro_diff import LevyIntegroDiffOperator
from mfgarchon.operators.integro_diff.levy_measures import GaussianJumps

pytestmark = pytest.mark.filterwarnings("ignore")

X = np.linspace(0.0, 1.0, 11)
EXIT = BoundaryConditions(
    dimension=1,
    segments=[BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=0.0, region={0: (0.9, 1.0)})],
    default_bc=BCType.NO_FLUX,
)

SHAPED = BoundaryConditions(
    dimension=1,
    segments=[
        BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=0.0, sdf_region=Hypersphere([1.0], 0.1).signed_distance)
    ],
    default_bc=BCType.NO_FLUX,
)


def V(t, x):
    return 0.4 * x[0]


def flat(x):
    return 1.0 + 0.0 * np.asarray(x[0])


def u_terminal(x):
    return (np.asarray(x[0]) - 0.3) ** 2


def grid(bc=EXIT):
    return TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=bc)


def H():
    return SeparableHamiltonian(QuadraticControlCost(1.0), potential=V)


def components(**given):
    return MFGComponents(**{"hamiltonian": H(), "m_initial": flat, "u_terminal": u_terminal, **given})


def by_components(cls=MFGProblem, **inputs):
    inputs = {"components": components(), "geometry": grid(), "volatility": 0.3, "T": 0.4, "Nt": 4, **inputs}
    return cls(**{name: value for name, value in inputs.items() if value is not None})


def by_model(cls=MFGProblem, *, domain=None, **model):
    model = Model(**{"hamiltonian": H(), "volatility": 0.3, **model})
    conditions = Conditions(m_initial=flat, u_terminal=u_terminal, T=0.4)
    return cls(model=model, domain=domain or grid(), conditions=conditions, Nt=4)


def solved(problem, **given):
    return np.asarray(problem.solve(max_iterations=2, tolerance=1e-6, verbose=False, **given).U)


def refused(name):
    return pytest.raises(NotImplementedError, match=rf"\b{re.escape(name)}\b")


# ---- a write to the problem --------------------------------------------------------------------------------------------


def mesh():
    made = Mesh1D(bounds=(0.0, 1.0), num_elements=10)
    made.generate_mesh()
    return made


def jumps():
    return LevyIntegroDiffOperator(X, GaussianJumps(sigma=0.1))


def names_held(obj):
    return sorted((set(getattr(obj, "__dict__", {})) | set(copyreg._slotnames(type(obj)))) - {"_writes_refused"})


def names_of_every_problem():
    """`graph_data` is a network's, which needs igraph."""
    held = by_model(), by_model(domain=mesh()), by_components(geometry=None, spatial_bounds=[(0.0, 1.0)])
    return sorted({n for p in held for n in names_held(p) if not n.endswith("_binding")} | {"graph_data"})


@pytest.mark.parametrize("name", names_of_every_problem())
def test_a_name_that_the_constructor_writes_is_written_there_alone(name):
    """A subclass that writes it before the constructor, or while it runs, would lose the value or have the rest derived
    from another."""

    class Before(MFGProblem):
        def __init__(self, **inputs):
            setattr(self, name, 0.6)
            super().__init__(**inputs)

    class Within(MFGProblem):
        def _detect_solver_compatibility(self):
            super()._detect_solver_compatibility()
            setattr(self, name, 0.6)

    for build in (by_components, by_model):
        problem = build()
        held = vars(problem).get(name)
        with refused(name):
            setattr(problem, name, 0.6)
        assert vars(problem).get(name) is held
        for cls in (Before, Within):
            with refused(name):
                build(cls)


@pytest.mark.parametrize("build", [by_components, by_model])
def test_a_built_problem_refuses_every_other_name(build):
    problem = build()
    for name in ("label", "_mine", "H", "sigma", "get_problem_info", "Nt_points", "__dict__", "__class__"):
        with refused(name):
            setattr(problem, name, 0.6)
    with pytest.raises(TypeError, match="T"):
        del problem.T
    with refused("__setstate__"):
        problem.__setstate__(problem.__getstate__())


class Labelled(MFGProblem):
    def __init__(self, **inputs):
        self.label = "mine"
        super().__init__(**inputs)


class LabelledWithin(MFGProblem):
    def _detect_solver_compatibility(self):
        super()._detect_solver_compatibility()
        self.label = "mine"


class LabelledByNew(MFGProblem):
    def __new__(cls, **inputs):
        made = super().__new__(cls)
        made.label = "mine"
        return made


class LabelledOnDemand(MFGProblem):
    @functools.cached_property
    def label(self):
        return "mine"


@dataclasses.dataclass(eq=False)
class LabelledByAField(MFGProblem):
    label: str = "mine"

    def __post_init__(self):
        super().__init__(components=components(), geometry=grid(), volatility=0.3, T=0.4, Nt=4)


@pytest.mark.parametrize("cls", [Labelled, LabelledWithin, LabelledByNew, LabelledOnDemand, LabelledByAField])
def test_a_subclass_may_hold_data_of_its_own(cls):
    problem = cls() if cls is LabelledByAField else by_components(cls)
    assert problem.label == "mine"
    np.testing.assert_array_equal(solved(problem), solved(by_components()))


class LabelledLate(MFGProblem):
    def __init__(self, **inputs):
        super().__init__(**inputs)
        self.label = "mine"


class WithASetter(MFGProblem):
    @property
    def label(self):
        return self._label

    @label.setter
    def label(self, value):
        self._label = value


class WithAHorizon(MFGProblem):
    @property
    def horizon(self):
        return self.T

    @horizon.setter
    def horizon(self, value):
        self.T = value


class OwnT(MFGProblem):
    T = property(lambda self: 0.3, lambda self, value: None)


class ReadOnlyT(MFGProblem):
    T = property(lambda self: 0.3)


class Twice(MFGProblem):
    def __init__(self, **inputs):
        super().__init__(**inputs)
        super().__init__(**{**inputs, "T": 0.6})


@dataclasses.dataclass(eq=False)
class WithAFieldT(MFGProblem):
    T: float = 0.6

    def __post_init__(self):
        super().__init__(components=components(), geometry=grid(), volatility=0.3, Nt=4)


class RestoredByName(MFGProblem):
    def __setstate__(self, state):
        for name, value in state.items():
            setattr(self, name, value)


@pytest.mark.parametrize(
    ("change", "name"),
    [
        (lambda: by_components(LabelledLate), "label"),
        (lambda: setattr(by_components(WithASetter), "label", 1), "_label"),
        (lambda: setattr(by_components(WithAHorizon), "horizon", 0.6), "T"),
        (lambda: by_components(OwnT), "T"),
        (lambda: by_components(ReadOnlyT), "T"),
        (lambda: by_components(Twice), "Twice"),
        (lambda: WithAFieldT(), "WithAFieldT"),
        (lambda: copy.copy(by_components(RestoredByName)), "RestoredByName"),
    ],
    ids=["after the constructor", "a setter's private name", "a setter's input", "a property for an input",
         "a read-only property for an input", "a second construction", "a dataclass field for an input",
         "a restored state"],
)  # fmt: skip
def test_a_subclass_does_not_write_past_the_build(change, name):
    with refused(name):
        change()


LOADED = {
    "copy.copy": copy.copy,
    "copy.deepcopy": copy.deepcopy,
    "pickle": lambda problem: pickle.loads(pickle.dumps(problem)),
}


@pytest.mark.parametrize("how", list(LOADED))
def test_a_problem_that_was_copied_or_loaded_is_a_built_one(how):
    """With an operator whose class the build seals, too: a pickle finds a class by its name."""
    problem = by_components(nonlocal_operator=jumps())
    loaded = LOADED[how](problem)
    np.testing.assert_array_equal(solved(loaded), solved(problem))
    with refused("T"):
        loaded.T = 0.6
    with refused("u_terminal"):
        loaded.components.u_terminal = flat
    with pytest.raises(TypeError, match="control_cost"):
        loaded.hamiltonian_class.control_cost = QuadraticControlCost(2.0)


# ---- a write to what the problem holds ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name", [f.name for f in dataclasses.fields(MFGComponents)] + ["mine"])
def test_a_built_problems_components_refuse_every_field_but_one(name):
    """The boundary conditions are the one, for a domain that holds none (see below). What the caller gave stays the
    caller's, and so does a copy."""
    given = components()
    for problem in (by_components(components=given), by_model()):
        if name != "boundary_conditions":
            with refused(name):
                setattr(problem.components, name, None)
        for own in (copy.copy(problem.components), copy.deepcopy(problem.components)):
            setattr(own, name, None)
    given.boundary_conditions = no_flux_bc(dimension=1)
    assert by_components(components=given).components is not given
    problem = by_components(components=given)
    setattr(given, name, None)
    assert name in ("lagrangian", "mine") or getattr(problem.components, name) is not None


def read_only(array_given):
    """A view that refuses a write, of an array that the caller can still write."""
    view = array_given.view()
    view.flags.writeable = False
    return view


def test_the_callers_arrays_are_copied_and_the_problems_refuse_a_write():
    field, dense, entries = np.full(11, 0.3), 0.1 * np.eye(11), np.array([1.0, 2.0, 4.0])
    sparse = sp.csr_matrix((entries, [1, 1, 0], [0, 3] + [3] * 10), shape=(11, 11))
    sparse.data = read_only(entries)
    points, start, kernel = X[:, None].copy(), 1.0 + X, np.ones((11, 11))
    parameters = {"nested": [(start, {"deep": start})], "proxy": types.MappingProxyType({"deep": start})}
    given = components(m_initial=start, u_terminal=start, parameters=parameters)
    problem = by_components(
        components=given, volatility=read_only(field), volatility_kind="field", nonlocal_operator=dense,
        source_term_hjb=create_nonlocal_source(kernel, start),
    )  # fmt: skip
    modelled = MFGProblem(
        model=Model(hamiltonian=H(), volatility=field, volatility_kind="field"), domain=grid(), Nt=4,
        conditions=Conditions(m_initial=flat, u_terminal=u_terminal, T=0.4), nonlocal_operator=dense,
    )  # fmt: skip
    cloud = by_components(
        components=components(boundary_conditions=no_flux_bc(dimension=1)), geometry=PointCloudGeometry(points),
        nonlocal_operator=sparse,
    )  # fmt: skip
    for array_given in (field, dense, entries, points, start, kernel):
        array_given *= 7.0
    source = compose_hjb_source(problem, np.ones((5, 11)), np.zeros((5, 11)))
    np.testing.assert_allclose(source(0.0, X[:, None], hjb_step=0), 16.5, rtol=1e-14)
    rebuilt = modelled.with_conditions(modelled._v1_conditions)
    held = problem.components.parameters
    for own, value in (
        (problem.volatility, 0.3),
        (problem.nonlocal_operator, 0.1 * np.eye(11)),
        (rebuilt.volatility, 0.3),
        (rebuilt.nonlocal_operator, 0.1 * np.eye(11)),
        (problem.m_initial, 1.0 + X),
        (problem.u_terminal, 1.0 + X),
        (problem.components.m_initial, 1.0 + X),
        (held["nested"][0][0], 1.0 + X),
        (held["nested"][0][1]["deep"], 1.0 + X),
        (held["proxy"]["deep"], 1.0 + X),
        (cloud.geometry.positions, X[:, None]),
    ):
        np.testing.assert_array_equal(own, np.broadcast_to(value, own.shape))
        with pytest.raises(ValueError, match="read-only"):
            own *= 2.0
    assert [cloud.nonlocal_operator[0, 1], cloud.nonlocal_operator.max()] == [3.0, 4.0]
    for part in ("data", "indices", "indptr"):
        with pytest.raises(ValueError, match="read-only"):
            getattr(cloud.nonlocal_operator, part)[:] = 0


class Counting(LevyIntegroDiffOperator):
    applied = 0

    def _matvec(self, u):
        self.applied += 1
        return super()._matvec(u)


def test_what_a_callers_own_function_or_object_keeps_stays_writable():
    """The problem holds it, and does not reach into it."""
    kept, operator = [], Counting(X, GaussianJumps(sigma=0.1))

    def potential(t, x):
        kept.append(t)
        return V(t, x)

    given = components(hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0), potential=potential))
    problem = by_components(components=given, nonlocal_operator=operator)
    kept.clear()
    np.testing.assert_array_equal(solved(problem), solved(by_components(nonlocal_operator=jumps())))
    assert kept
    assert problem.nonlocal_operator is operator
    assert operator.applied > 0


class OwnHamiltonian(SeparableHamiltonian):
    pass


def cells(fn):
    return [cell.cell_contents for cell in fn.__closure__]


def costed():
    return by_model(coupling_cost=PotentialCost(u_terminal))


def on(geometry, **given):
    return by_components(geometry=geometry, components=components(boundary_conditions=no_flux_bc(dimension=1)), **given)


def on_a_network():
    from mfgarchon.extensions.topology import NetworkHamiltonian
    from mfgarchon.geometry.graph.network_geometry import GridNetwork

    pytest.importorskip("igraph")
    network = GridNetwork(width=3, height=3)
    given = MFGComponents(hamiltonian=NetworkHamiltonian(), m_initial=lambda x: 1 / 9, u_terminal=lambda x: 0.0)
    return by_components(components=given, geometry=network)


# Each holds what a solver reads; a function that the library composed holds the user's in a cell or a default
HELD = {
    "the grid": lambda: by_components().geometry,
    "its boundary conditions": lambda: by_components().geometry.get_boundary_conditions(),
    "an exit": lambda: by_components().geometry.get_boundary_conditions().segments[0],
    "a shape whose distance an exit reads": lambda: by_components(geometry=grid(SHAPED))
    .geometry.get_boundary_conditions().segments[0].sdf_region.__self__,
    "the Hamiltonian": lambda: by_components().hamiltonian_class,
    "the Lagrangian": lambda: by_components().lagrangian_class,
    "a Hamiltonian of the caller's class": lambda: by_components(
        components=components(hamiltonian=OwnHamiltonian(QuadraticControlCost(1.0), potential=V))
    ).hamiltonian_class,
    "the Hamiltonian as given": lambda: by_components(state_penalty=flat).components.hamiltonian,
    "the control cost": lambda: by_components().hamiltonian_class.control_cost,
    "the potential, inside the wall's": lambda: next(
        c for c in cells(by_components(state_penalty=flat).hamiltonian_class._potential) if hasattr(c, "fn")
    ),
    "the coupling's energy": lambda: costed().coupling_energy,
    "the potential, inside the energy's": lambda: next(c for c in cells(costed().coupling_energy._V_at) if hasattr(c, "fn")),
    "the energy that a source reads": lambda: next(
        c for c in cells(by_components(source_term_hjb=create_lions_source(costed().coupling_energy)).source_term_hjb)
        if hasattr(c, "weights")
    ),
    "a diffusion function": lambda: by_components(volatility=None, diffusion=lambda t, x, m: 0.05 + 0.0 * x[0])
    .volatility.__kwdefaults__["_D"],
    "an operator": lambda: by_components(nonlocal_operator=jumps()).nonlocal_operator,
    "an operator's measure": lambda: by_components(nonlocal_operator=jumps()).nonlocal_operator._levy,
    "a point cloud": lambda: on(PointCloudGeometry(X[:, None])).geometry,
    "a mesh": lambda: on(mesh()).geometry,
    "a mesh's data": lambda: on(mesh()).geometry.mesh_data,
    "a network": lambda: on_a_network().geometry,
    "a network's data": lambda: on_a_network().geometry.network_data,
    "a network's Hamiltonian": lambda: on_a_network().hamiltonian_class,
}  # fmt: skip


@pytest.mark.parametrize("what", list(HELD))
def test_an_object_that_a_built_problem_holds_refuses_a_write(what):
    held = HELD[what]()
    names = names_held(held)
    assert names
    for name in names:
        for change in (lambda n=name: setattr(held, n, 0.5), lambda n=name: delattr(held, n)):
            with pytest.raises((TypeError, dataclasses.FrozenInstanceError), match=re.escape(name)):
                change()
    own = copy.copy(held)
    assert type(own).__name__ == type(held).__name__
    if not getattr(type(held), "__dataclass_params__", None) or not type(held).__dataclass_params__.frozen:
        setattr(own, names[0], 0.5)


CHANGES = {
    list: [
        lambda c: c.__setitem__(0, 9), lambda c: c.__delitem__(0), lambda c: c.__iadd__([9]), lambda c: c.__imul__(2),
        lambda c: c.append(9), lambda c: c.extend([9]), lambda c: c.insert(0, 9), lambda c: c.pop(),
        lambda c: c.remove(1), lambda c: c.clear(), lambda c: c.sort(reverse=True), lambda c: c.reverse(),
        lambda c: c.__init__([9]),
    ],
    dict: [
        lambda c: c.__setitem__("a", 9), lambda c: c.__delitem__("a"), lambda c: c.__ior__({"a": 9}),
        lambda c: c.update(a=9), lambda c: c.setdefault("z", 9), lambda c: c.pop("a"), lambda c: c.popitem(),
        lambda c: c.clear(), lambda c: c.__init__({"z": 9}),
    ],
    set: [
        lambda c: c.add(9), lambda c: c.discard(1), lambda c: c.remove(1), lambda c: c.pop(), lambda c: c.clear(),
        lambda c: c.update({9}), lambda c: c.__ior__({9}), lambda c: c.__iand__({9}), lambda c: c.__isub__({1}),
        lambda c: c.__ixor__({1}), lambda c: c.difference_update({1}), lambda c: c.intersection_update({9}),
        lambda c: c.symmetric_difference_update({1}), lambda c: c.__init__({9}),
    ],
}  # fmt: skip


@pytest.mark.parametrize("kind", [list, dict, set])
def test_a_list_a_dict_and_a_set_that_a_built_problem_holds_refuse_every_change(kind):
    given = {list: [1, 2, 3], dict: {"a": 1, "b": 2}, set: {1, 2, 3}}[kind]
    held = by_components(components=components(parameters={"mine": given})).components.parameters["mine"]
    assert held == given
    for change in CHANGES[kind]:
        with pytest.raises(TypeError, match=re.escape("MFGComponents.parameters")):
            change(held)
        assert held == given
        for own in (copy.copy(held), copy.deepcopy(held), pickle.loads(pickle.dumps(held)), kind(held)):
            assert type(own) is kind
            change(own)
    CHANGES[kind][-1](given)
    assert held != given


def test_a_change_names_where_the_problem_holds_it():
    built = by_components().geometry
    with pytest.raises(TypeError, match=re.escape("TensorProductGrid.spacing")):
        built.spacing[0] = 0.2
    with pytest.raises(TypeError, match=re.escape("BCSegment.region")):
        built.get_boundary_conditions().segments[0].region[0] = (0.0, 1.0)


@pytest.mark.parametrize(
    "value",
    [collections.deque([1]), bytearray(b"1"), array.array("d", [1.0]), collections.OrderedDict(a=1), PicardConfig(),
     WassersteinSolverConfig()],
    ids=lambda value: type(value).__name__,
)  # fmt: skip
def test_what_cannot_refuse_a_change_is_refused_at_the_build(value):
    with pytest.raises(TypeError, match=rf"MFGComponents\.parameters\b.*\b{type(value).__name__}\b"):
        by_components(components=components(parameters={"mine": value}))


# ---- what a route refuses ------------------------------------------------------------------------------------------------


def overriding(name):
    return type(f"Own_{name}", (MFGProblem,), {name: lambda self, *args, **given: 0.0})


INPUTS = (
    "H", "hamiltonian_class", "lagrangian_class", "dH_dp", "running_cost", "declared_coupling_cost", "coupling_energy",
    "declared_terminal_coupling", "terminal_energy", "get_m_initial", "get_u_terminal", "terminal_value",
    "get_boundary_conditions", "spatial_measure", "domain_type", "is_network", "get_diffusion_coefficient_field",
    "volatility", "volatility_kind", "nu", "diffusion", "validate_solver_type",
)  # fmt: skip
NO_LONGER_READ = (
    "terminal_cost", "hamiltonian", "g", "rho0", "initial_density", "f", "sigma", "setup_components", "Dx", "dH_dm",
    "get_hjb_residual_m_coupling_term",
)  # fmt: skip


@pytest.mark.parametrize("name", INPUTS + NO_LONGER_READ)
def test_a_problems_own_version_of_an_input_is_refused(name):
    """However the problem comes by it. Some routes would read it, and others the input that the constructor took."""
    static = getattr(MFGProblem, name, None)

    class Own(MFGProblem):
        pass

    def own(self, *args, **given):
        return static(self, *args, **given)

    setattr(Own, name, property(static.fget) if isinstance(static, property) else own if static is not None else 0.1)
    for cls in (Own, type("Inherits", (Own,), {})):
        with refused(name):
            by_components(cls).solve()

    class First(MFGProblem):
        def __init__(self, **inputs):
            setattr(self, name, functools.partial(own, self) if callable(static) else 0.0)
            super().__init__(**inputs)

    if not isinstance(static, property):
        with refused(name):
            by_components(First).solve()


@pytest.mark.parametrize("name", ["Dx", "nu"])
def test_a_name_that_a_problem_supplies_on_demand_is_refused(name):
    class Supplying(MFGProblem):
        def __getattr__(self, asked):
            if asked == name:
                return 0.1
            raise AttributeError(asked)

    with refused(name):
        by_components(Supplying).solve()


ROUTES = {
    "problem.solve": lambda own, plain: own.solve(),
    "a solver": lambda own, plain: HJBFDMSolver(own),
    "an iterator": lambda own, plain: FixedPointIterator(own, HJBFDMSolver(plain), FPFDMSolver(plain)),
    "the residual": lambda own, plain: MFGResidual(own, HJBFDMSolver(plain), FPFDMSolver(plain)),
    "Howard's solver": lambda own, plain: HJBHowardSolver(own, None),
    "a graph's node": lambda own, plain: GraphMFGSolver([plain, own], None, [], []),
    "a regime": lambda own, plain: RegimeSwitchingIterator([plain, own], None, [], []),
    "a population": lambda own, plain: MultiPopulationIterator(types.SimpleNamespace(populations=[plain, own]), [], []),
    "with_model": lambda own, plain: own.with_model(Model(hamiltonian=H())),
    "with_domain": lambda own, plain: own.with_domain(grid()),
    "with_conditions": lambda own, plain: own.with_conditions(plain._v1_conditions),
}


@pytest.mark.parametrize("route", list(ROUTES))
def test_every_route_refuses_a_problems_own_version_of_an_input(route):
    with refused("H"):
        ROUTES[route](by_model(overriding("H")), by_model())


class Described:
    def describe(self):
        return "mine"


class Declared(typing.Protocol):
    def label(self) -> str: ...


@pytest.mark.parametrize("first", [Described, Declared, MFGProblemProtocol])
def test_a_class_that_defines_no_input_may_stand_before_the_problems(first):
    problem = by_components(type("Listed", (first, MFGProblem), dict.fromkeys(NO_LONGER_READ)))
    np.testing.assert_array_equal(solved(problem), solved(by_components()))


# ---- the boundary conditions of a domain that holds none ------------------------------------------------------------------


def on_a_cloud(problem):
    from mfgarchon.alg.numerical.meshless_galerkin.fp_solver import MeshlessGalerkinFPSolver

    return MeshlessGalerkinFPSolver(problem, X[:, None], delta=0.35).solve_fp_system(np.ones(11), np.zeros((5, 11)))


def by_fem(side):
    def run(problem):
        pytest.importorskip("skfem")
        from mfgarchon.alg.numerical.fem import FPFEMSolver, HJBFEMSolver

        n = problem.num_spatial_points
        if side == "FP":
            return FPFEMSolver(problem).solve_fp_system(np.ones(n), np.zeros((5, n)))
        return HJBFEMSolver(problem).solve_hjb_system(np.ones((5, n)), np.ones(n), np.zeros((5, n)))

    return run


@pytest.mark.parametrize(
    ("domain", "run"),
    [(mesh, solved), (mesh, by_fem("HJB")), (mesh, by_fem("FP")), (lambda: PointCloudGeometry(X[:, None]), on_a_cloud)],
    ids=["problem.solve", "HJB-FEM", "FP-FEM", "a point cloud"],
)
def test_boundary_conditions_set_after_the_build_are_read(domain, run):
    """The model's form has no other place for them (#2684)."""
    results = []
    for bc in (no_flux_bc(dimension=1), dirichlet_bc(dimension=1, value=0.5)):
        problem = by_model(domain=domain())
        problem.components.boundary_conditions = bc
        results.append(np.asarray(run(problem)))
    assert np.abs(results[0] - results[1]).max() > 0.1


def test_a_route_that_does_not_read_them_refuses_them():
    """Each time it is built, from the problem as it then is."""
    from mfgarchon.alg.numerical.network_solvers.fp_network import FPNetworkSolver
    from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver, NetworkPolicyIterationHJBSolver

    network, model = on_a_network(), by_model(domain=mesh())
    for solver in (NetworkHJBSolver, NetworkPolicyIterationHJBSolver, FPNetworkSolver):
        solver(network)
    for problem in (network, model):
        problem.components.boundary_conditions = no_flux_bc(dimension=1)
    for route in (
        *(lambda s=s: s(network) for s in (NetworkHJBSolver, NetworkPolicyIterationHJBSolver, FPNetworkSolver)),
        lambda: model.with_model(Model(hamiltonian=H())),
        lambda: model.with_domain(mesh()),
        lambda: model.with_conditions(model._v1_conditions),
        lambda: model.solve(Nt=8),
    ):
        with refused("components.boundary_conditions"):
            route()
    with refused("components.boundary_conditions"):
        copy.copy(model).solve(Nt=8)
