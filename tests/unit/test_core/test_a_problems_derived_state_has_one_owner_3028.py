"""A problem's derived state has one derivation, its construction, and is read only with the inputs it was derived from
(#3028).

The owner is ``MFGProblem``'s construction. It derives the Hamiltonian and Lagrangian every route reads, once, from the
fields its own components hold then (`derive_the_hamiltonian_and_lagrangian`, core/model.py), and holds them as
``_hamiltonian`` and ``_lagrangian``. One deriver, `_derive_what_the_routes_read`, derives every piece of that state:
the model form's components' mark, H and L, a network's binding and the soft wall's composition, for a problem built
and for one unpickled or copied. In the components= form nothing derived is written into the components; the model
form's are the construction's own, refused at the components= form's door (M8). Whether a coupling cost's binding, or
an energy handed in as a source (M9), is this problem's is decided by one comparison, of its nodes and weights within a
stated tolerance.

**Structural**, each shown to fail on a planted case, over ``mfgarchon/``:
- no function reads or writes ``_hamiltonian_class`` or ``_lagrangian_class``, on any receiver, but the migration of a
  problem pickled before this change, in ``MFGProblem.__setstate__``;
- every piece of derived state is written from the one deriver, which ``__init__`` and ``__setstate__`` alone call;
- the three binding places call the one check, and no other function compares a binding's cost, or reads a binding's
  nodes beside the problem's points.
The finder reads attribute accesses, string constants and calls by name. It cannot follow a ``getattr`` with a computed
name, a call through an alias, or a comparison written another way.

**Pins**, on the axes the census named (#3028 plan v2 § 3, amendment 1, A7): a components field reassigned before the
build (M5); a second problem built from a walled problem's components, in both forms, given a Hamiltonian or a
Lagrangian, on the default scheme and on HJB-SL's DPP path (M1); a composed operator given as an input (M2); a network
Hamiltonian handed to a problem on another network (M3); the components-form record (M4); a binding kept, handed or
returned on a grid and off it (M6); a Lagrangian in each form (M7); a problem pickled before this change, or copied;
operators built from a composed one (review 1); the model form's components (M8, plan v3); an energy handed in as a
source, from another grid or from its own within rounding (M9, plans v3.1 and v4); and, plan v5's, a part a cost kept
inside a sum, an `InteractionCost`'s kept binding, and a construction that refuses a user-built energy.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import logging
import pickle
import types
import warnings
from pathlib import Path

import pytest

import numpy as np

from mfgarchon import MFGProblem
from mfgarchon.core import hamiltonian as hm
from mfgarchon.core.coupling_costs import CombinedCost, InteractionCost, PotentialCost
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.model import _COMPOSED_BY_A_PROBLEM, Conditions, Model
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc, periodic_bc
from mfgarchon.operators.interaction import GaussianKernel
from mfgarchon.operators.interaction.energy_functionals import PotentialEnergy, nodes_an_energy_was_bound_on

PACKAGE = Path(__file__).resolve().parents[3] / "mfgarchon"
PICKLED_AT_8BE0C154 = Path(__file__).resolve().parent / "fixtures" / "problem_pickled_at_8be0c154_3028.pickle"


# Module-level, so a problem built from them pickles by reference (the old-pickle pin).
def m0(x):
    return np.exp(-8 * (np.asarray(x[0], dtype=float) - 0.4) ** 2)


def g(x):
    return 0.3 * (np.asarray(x[0], dtype=float) - 0.5) ** 2


def V(t, x):
    return 0.4 * np.asarray(x[0], dtype=float)


def cost_potential(x):
    """An autonomous potential for the coupling costs M8 and M9 bind."""
    return 0.4 * np.asarray(x[0], dtype=float)


def wall(x):
    return (np.asarray(x[0], dtype=float) < 0.15).astype(float)


WALL = {"state_penalty": wall, "state_penalty_scale": 5.0}


def _grid():
    return TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1))


def _H(potential=None, cost=None):
    return hm.SeparableHamiltonian(
        cost or hm.QuadraticControlCost(control_cost=1.0), **({"potential": potential} if potential else {})
    )


def _L(potential=None):
    return hm.SeparableLagrangian(
        control_cost=hm.QuadraticControlCost(control_cost=1.0), **({"potential": potential} if potential else {})
    )


def _components(**fields):
    return MFGComponents(m_initial=m0, u_terminal=g, **fields)


def _quiet(build):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.CRITICAL)
        try:
            return build()
        finally:
            logging.disable(logging.NOTSET)


def _problem(components, walled=False):
    return _quiet(
        lambda: MFGProblem(
            geometry=_grid(), T=0.5, Nt=10, volatility=0.3, components=components, **(WALL if walled else {})
        )
    )


def _model_problem(hamiltonian, walled=False, **model):
    return _quiet(
        lambda: MFGProblem(
            model=Model(hamiltonian=hamiltonian, volatility=0.3, **model),
            domain=_grid(),
            conditions=Conditions(m_initial=m0, u_terminal=g, T=0.5),
            Nt=10,
            **(WALL if walled else {}),
        )
    )


def _U(problem):
    return _quiet(lambda: np.asarray(problem.solve(max_iterations=4, tolerance=1e-6, verbose=False).U, dtype=float))


# ---------------------------------------------------------------------------------------------------------------------
# Structural
# ---------------------------------------------------------------------------------------------------------------------

_SLOTS = {"_hamiltonian_class", "_lagrangian_class"}


def _functions(tree):
    """Each function of the module ``tree`` by its qualified name, with its node."""
    out = []

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}{child.name}"
                out.append((name, child))
                walk(child, f"{name}.<locals>.")
            elif isinstance(child, ast.ClassDef):
                walk(child, f"{prefix}{child.name}.")
            else:
                walk(child, prefix)

    walk(tree, "")
    return out


def _owned(source: str):
    """Each node of ``source``, parsed once, with the qualified name of the innermost function holding it, and the
    functions themselves."""
    tree = ast.parse(source)
    functions = _functions(tree)
    owner: dict[int, str] = {}
    for name, fn in sorted(functions, key=lambda item: len(item[0])):
        for node in ast.walk(fn):
            owner[id(node)] = name
    return [(node, owner.get(id(node), "<module>")) for node in ast.walk(tree)], functions


def _library():
    return [(str(p.relative_to(PACKAGE.parent)), p.read_text()) for p in sorted(PACKAGE.rglob("*.py"))]


def _slot_sites(modules):
    sites = set()
    for path, source in modules:
        for node, owner in _owned(source)[0]:
            if (isinstance(node, ast.Attribute) and node.attr in _SLOTS) or (
                isinstance(node, ast.Constant) and node.value in _SLOTS
            ):
                sites.add((path, owner))
    return sites


def _callers(modules, callee):
    sites = set()
    for path, source in modules:
        for node, owner in _owned(source)[0]:
            if isinstance(node, ast.Call):
                f = node.func
                if (f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)) == callee:
                    sites.add((path, owner))
    return sites


def _binding_comparers(modules):
    """Functions that compare a ``.cost`` by identity or equality, or read a ``.nodes`` beside the problem's points."""
    sites = set()
    for path, source in modules:
        for name, fn in _owned(source)[1]:
            nodes = list(ast.walk(fn))
            compares_a_cost = any(
                isinstance(n, ast.Compare)
                and any(isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)) for op in n.ops)
                and any(isinstance(side, ast.Attribute) and side.attr == "cost" for side in [n.left, *n.comparators])
                for n in nodes
            )
            reads_nodes = any(isinstance(n, ast.Attribute) and n.attr == "nodes" for n in nodes)
            reads_points = any(isinstance(n, ast.Attribute) and n.attr == "get_spatial_grid" for n in nodes)
            if compares_a_cost or (reads_nodes and reads_points):
                sites.add((path, name))
    return sites


_PLANTED = """
def plant(problem, binding, components):
    h = components._hamiltonian_class
    getattr(components, "_lagrangian_class", None)
    derive_the_hamiltonian_and_lagrangian(h, None)
    _refuse_a_binding_not_this_problems("coupling_cost", binding, "x")
    if binding.cost is not problem.declared_coupling_cost:
        return np.array_equal(binding.nodes, problem.geometry.get_spatial_grid())
"""


def test_no_library_function_reads_the_components_derived_slots_but_the_old_pickles_migration():
    planted = _slot_sites([("planted.py", _PLANTED)])
    assert planted == {("planted.py", "plant")}, f"the finder misses a planted read: {planted}"
    allowance = {("mfgarchon/core/mfg_problem.py", "MFGProblem.__setstate__")}
    sites = _slot_sites(_library())
    assert sites == allowance, (
        f"_hamiltonian_class or _lagrangian_class is read or written outside the old pickle's migration: "
        f"{sorted(sites - allowance)}; an allowance that covers nothing: {sorted(allowance - sites)} (#3028)"
    )


_MP = "mfgarchon/core/mfg_problem.py"
#: The calls that write a piece of the state the construction derives (plan v4 (b)), beside a hold of `_hamiltonian` or
#: `_lagrangian`
_DERIVING_CALLS = (
    "derive_the_hamiltonian_and_lagrangian",
    "mark_as_composed_by_a_problem",
    "mark_as_built_from_a_model",
)
_ONE_DERIVER = {
    (_MP, "MFGProblem._derive_what_the_routes_read"),
    (_MP, "MFGProblem._bind_a_network_hamiltonian"),
    (_MP, "MFGProblem._compose_state_penalty_into_potential"),
}


def _derivers(modules):
    """Each function that writes a piece of the state the construction derives: it holds `_hamiltonian` or `_lagrangian`,
    or calls one of `_DERIVING_CALLS`."""
    sites = set()
    for callee in _DERIVING_CALLS:
        sites |= _callers(modules, callee)
    for path, source in modules:
        for node, owner in _owned(source)[0]:
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "attr", None) == "_hold"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in ("_hamiltonian", "_lagrangian")
            ):
                sites.add((path, owner))
    return sites


def test_every_piece_of_derived_state_is_written_from_the_one_deriver():
    """Plan v4 (b): the one deriver, `_derive_what_the_routes_read`, and the two steps it alone calls write every piece of
    the state the construction derives (H, L, the model form's components' mark, a network's binding, the wall and its
    marks), and the construction and `__setstate__` alone call it, so a derivation added later reaches a problem
    unpickled or copied too. A planted second deriver is found."""
    planted = "class P:\n    def plant(self, h):\n        self._hold('_hamiltonian', h)\n        mark_as_built_from_a_model(h)\n"
    assert _derivers([("planted.py", planted)]) == {("planted.py", "P.plant")}
    sites = _derivers(_library())
    assert sites == _ONE_DERIVER, sites
    for step in ("_bind_a_network_hamiltonian", "_compose_state_penalty_into_potential"):
        assert _callers(_library(), step) == {(_MP, "MFGProblem._derive_what_the_routes_read")}, step
    callers = _callers(_library(), "_derive_what_the_routes_read")
    assert callers == {(_MP, "MFGProblem.__init__"), (_MP, "MFGProblem.__setstate__")}, callers


def test_the_three_binding_places_call_the_one_check_and_nothing_else_compares_a_binding():
    planted = [("planted.py", _PLANTED)]
    assert _callers(planted, "_refuse_a_binding_not_this_problems") == {("planted.py", "plant")}
    assert _binding_comparers(planted) == {("planted.py", "plant")}
    check = ("mfgarchon/core/mfg_problem.py", "MFGProblem._refuse_a_binding_not_this_problems")
    callers = _callers(_library(), "_refuse_a_binding_not_this_problems")
    assert callers == {
        ("mfgarchon/core/mfg_problem.py", "MFGProblem._bind_cost"),
        ("mfgarchon/core/mfg_problem.py", "MFGProblem.terminal_value"),
        ("mfgarchon/alg/numerical/coupling/source_composition.py", "coupling_binding_for"),
    }, callers
    assert _binding_comparers(_library()) == {check}, _binding_comparers(_library())


# ---------------------------------------------------------------------------------------------------------------------
# M5: a components field reassigned after MFGComponents.__post_init__, before the problem is built
# ---------------------------------------------------------------------------------------------------------------------

REASSIGNED = {
    "hamiltonian -> H with a potential": ({"hamiltonian": _H()}, {"hamiltonian": _H(V)}),
    "lagrangian -> L with a potential": ({"lagrangian": _L()}, {"lagrangian": _L(V)}),
    "L given, then hamiltonian set and lagrangian cleared": (
        {"lagrangian": _L()},
        {"hamiltonian": _H(V), "lagrangian": None},
    ),
}


@pytest.mark.parametrize("case", list(REASSIGNED))
def test_a_field_reassigned_before_the_build_is_read_at_it(case):
    """M5: the problem derives from the fields as they are when it is built. Before #3028 it read slots
    ``__post_init__`` had derived from the fields first given: 1.6175e-01 against a fresh build on each row, at
    8be0c154. Control: the first fields solve differently."""
    given, changes = REASSIGNED[case]
    components = _components(**given)
    for name, value in changes.items():
        setattr(components, name, value)
    final = {k: v for k, v in {**given, **changes}.items() if v is not None}
    fresh = _U(_problem(_components(**final)))
    np.testing.assert_array_equal(_U(_problem(components)), fresh)
    assert np.max(np.abs(_U(_problem(_components(**given))) - fresh)) > 1e-3, "the fixture does not see the change"


def test_two_descriptions_set_before_the_build_are_refused_at_it():
    """M5: a Lagrangian set beside the Hamiltonian given is refused where the problem is built, as fresh components
    refuse it. Before #3028 the problem built, reading the Hamiltonian alone."""
    components = _components(hamiltonian=_H())
    components.lagrangian = _L(V)
    with pytest.raises(ValueError, match=r"Provide hamiltonian OR lagrangian, not both"):
        _problem(components)


# ---------------------------------------------------------------------------------------------------------------------
# M1: a second problem built from a walled problem's components
# ---------------------------------------------------------------------------------------------------------------------


def _walled(form):
    if form == "components form, H":
        return _problem(_components(hamiltonian=_H(V)), walled=True)
    if form == "components form, L":
        return _problem(_components(lagrangian=_L(V)), walled=True)
    return _model_problem(_H(V), walled=True)


def _fresh(form, walled):
    given = {"lagrangian": _L(V)} if form == "components form, L" else {"hamiltonian": _H(V)}
    return _problem(_components(**given), walled=walled)


CARRIERS = {
    "problem.components": lambda c: c,
    "copy.copy": copy.copy,
    "copy.deepcopy": copy.deepcopy,
    "dataclasses.replace": dataclasses.replace,
}


@pytest.mark.parametrize("walled", [True, False], ids=["walled second", "unwalled second"])
@pytest.mark.parametrize("carrier", list(CARRIERS))
@pytest.mark.parametrize("form", ["components form, H", "components form, L", "model form, H"])
def test_a_problem_built_from_a_walled_problems_components_solves_as_a_fresh_one(form, carrier, walled):
    """M1: the components carry no composed wall, so a second problem holds its own wall or none. At 8be0c154, with
    this file's fixture, the default solve was off by 5.4255e-01 for an unwalled second and 2.1962e-01 for a walled
    one, on every components-form and model-form row; `dataclasses.replace` gave 0, and stays here as the control
    row. The model form's components are the construction's, so the components form now refuses them (M8, plan v3
    § 4.7); its rows assert that refusal."""
    handed = CARRIERS[carrier](_walled(form).components)
    if form.startswith("model form"):
        with pytest.raises(ValueError, match=r"the components a model/domain/conditions problem's construction built"):
            _problem(handed, walled=walled)
        return
    np.testing.assert_array_equal(_U(_problem(handed, walled=walled)), _U(_fresh(form, walled)))


def _dpp_backward(problem):
    from mfgarchon.alg.numerical.hjb_solvers.hjb_semi_lagrangian import HJBSemiLagrangianSolver

    solver = HJBSemiLagrangianSolver(problem)
    n = problem.spatial_shape[0]
    u = solver.solve_hjb_system(np.ones((problem.Nt + 1, n)), np.zeros(n), np.zeros((problem.Nt + 1, n)))
    return solver._use_dpp, np.asarray(u, dtype=float)


@pytest.mark.parametrize("walled", [True, False], ids=["walled second", "unwalled second"])
@pytest.mark.parametrize("carrier", ["problem.components", "copy.copy", "dataclasses.replace"])
def test_hjb_sl_dpp_reads_one_wall_from_a_walled_problems_components(carrier, walled):
    """M1 on HJB-SL's DPP path, which an L1 control cost takes and which reads the Lagrangian: one backward solve.
    At 8be0c154 it was off by 9.2268e-01 unwalled and 6.5758e-01 walled."""

    def l1():
        return _components(hamiltonian=_H(V, hm.L1ControlCost(control_cost=1.0)))

    first = _problem(l1(), walled=True)
    dpp, u = _quiet(lambda: _dpp_backward(_problem(CARRIERS[carrier](first.components), walled=walled)))
    assert dpp, "the fixture does not take the DPP path"
    _, fresh = _quiet(lambda: _dpp_backward(_problem(l1(), walled=walled)))
    np.testing.assert_array_equal(u, fresh)


# ---------------------------------------------------------------------------------------------------------------------
# M2: a Hamiltonian or Lagrangian a problem composed, given as an input
# ---------------------------------------------------------------------------------------------------------------------

DOORS = {
    "Model(hamiltonian=)": lambda p: Model(hamiltonian=p.hamiltonian_class, volatility=0.3),
    "MFGComponents(hamiltonian=)": lambda p: _components(hamiltonian=p.hamiltonian_class),
    "MFGComponents(lagrangian=)": lambda p: _components(lagrangian=p.lagrangian_class),
}


@pytest.mark.parametrize("door", list(DOORS))
def test_an_operator_a_problem_composed_is_refused_as_an_input(door):
    """M2: the accessors hand out the composed operator, which carries the first problem's wall into a second. At
    8be0c154, with this file's fixture, each door built, off by 5.4255e-01 unwalled and 2.1962e-01 walled. Control: an
    unwalled problem's operators carry no composition, and each door takes them."""
    walled = _problem(_components(hamiltonian=_H(V)), walled=True)
    with pytest.raises(ValueError, match=r"carries what a problem composed with its soft wall"):
        DOORS[door](walled)
    DOORS[door](_problem(_components(hamiltonian=_H(V))))


def _l1_walled():
    return _problem(_components(hamiltonian=_H(V, hm.L1ControlCost(control_cost=1.0))), walled=True)


CARRIERS_OF_THE_WALL = {
    "L.as_hamiltonian()": lambda q: ("hamiltonian", q.lagrangian_class.as_hamiltonian()),
    "H.regularize(0.05), an L1 cost": lambda q: ("hamiltonian", _l1_walled().hamiltonian_class.regularize(0.05)),
    "H.legendre_transform()": lambda q: ("lagrangian", q.hamiltonian_class.legendre_transform()),
    "L.legendre_transform()": lambda q: ("hamiltonian", q.lagrangian_class.legendre_transform()),
    "H.legendre_transform().legendre_transform(), two levels": lambda q: (
        "hamiltonian",
        q.hamiltonian_class.legendre_transform().legendre_transform(),
    ),
    # The composed potential handed in directly carries its own mark (plan v3, exclusion (c)); a closure or a partial
    # over it is the user's own object, which the walk does not enter
    "SeparableHamiltonian(cost, potential=H._potential)": lambda q: (
        "hamiltonian",
        hm.SeparableHamiltonian(q.hamiltonian_class.control_cost, potential=q.hamiltonian_class._potential),
    ),
}


@pytest.mark.parametrize("carrier", list(CARRIERS_OF_THE_WALL))
def test_an_operator_built_from_a_composed_one_is_refused_as_an_input(carrier):
    """M2's carriers (review 1, the approver's ruling (a)): a method applied to what the accessors hand out builds a new
    operator around the composed potential, a dual holds the composed operator, and a chain holds it two levels down.
    The composition marks the potential too, and the refusal walks every operator held, transitively. At 8be0c154 and
    at b216c445 each was accepted, carrying the first problem's wall: 5.4255e-01 for `as_hamiltonian` and 8.3306e-01
    for an L1 `regularize`, unwalled, on the default solve (the review's probe)."""
    field, operator = CARRIERS_OF_THE_WALL[carrier](_problem(_components(hamiltonian=_H(V)), walled=True))
    with pytest.raises(ValueError, match=r"carries what a problem composed with its soft wall"):
        _components(**{field: operator})


@pytest.mark.parametrize("given", ["hamiltonian", "lagrangian"])
@pytest.mark.parametrize("handed", ["hamiltonian", "lagrangian"])
def test_the_composed_operators_refusal_advice_run_as_worded(given, handed):
    """M2's advice: give the description that problem was given, problem.components.hamiltonian or
    problem.components.lagrangian, whichever is not None, and its wall as state_penalty=. Built so, the second problem
    solves as the first, whichever operator was handed out and whichever description the first was given (review 1:
    the advice once named the handed-out kind, which is None for a derived operator). The model form holds its
    Hamiltonian in its components too."""
    first = _problem(_components(**{given: _H(V) if given == "hamiltonian" else _L(V)}), walled=True)
    with pytest.raises(ValueError, match=r"whichever is not None"):
        _components(**{handed: getattr(first, f"{handed}_class")})
    description = (
        first.components.hamiltonian if first.components.hamiltonian is not None else first.components.lagrangian
    )
    second = _problem(_components(**{given: description}), walled=True)
    np.testing.assert_array_equal(_U(second), _U(first))
    if given == "hamiltonian":
        model_first = _model_problem(_H(V), walled=True)
        model_second = _model_problem(model_first.components.hamiltonian, walled=True)
        np.testing.assert_array_equal(_U(model_second), _U(model_first))


@pytest.mark.parametrize("given", ["hamiltonian", "lagrangian"])
def test_the_composed_operators_refusal_advice_at_models_door_run_as_worded(given):
    """M2's advice at `Model(hamiltonian=)`: the model form takes no Lagrangian (#2429), so for a problem given one it
    advises the components= form, MFGComponents(lagrangian=problem.components.lagrangian), with the wall as
    state_penalty=; for one given a Hamiltonian, problem.components.hamiltonian. Each is run as worded (review 2's F2)."""
    first = _problem(_components(**{given: _H(V) if given == "hamiltonian" else _L(V)}), walled=True)
    advice = {
        "hamiltonian": r"problem\.components\.hamiltonian, or, for a problem given a Lagrangian",
        "lagrangian": r"MFGComponents\(lagrangian=problem\.components\.lagrangian\) in the components= form",
    }[given]
    with pytest.raises(ValueError, match=advice):
        Model(hamiltonian=first.hamiltonian_class, volatility=0.3)
    if given == "hamiltonian":
        second = _quiet(
            lambda: MFGProblem(
                model=Model(hamiltonian=first.components.hamiltonian, volatility=0.3),
                domain=_grid(),
                conditions=Conditions(m_initial=m0, u_terminal=g, T=0.5),
                Nt=10,
                **WALL,
            )
        )
    else:
        second = _problem(_components(lagrangian=first.components.lagrangian), walled=True)
    np.testing.assert_allclose(_U(second), _U(first), rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------------------------------------------------
# M3: a network Hamiltonian handed to a problem on another network
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("handed", ["the components' hamiltonian", "problem.hamiltonian_class"])
def test_a_second_problem_on_another_network_reads_its_own_graph(handed):
    """M3: the network binding writes the problem's own Hamiltonian, so a problem on network B binds to B whatever it
    was handed, and leaves the first on A."""
    pytest.importorskip("igraph")
    from mfgarchon.extensions.topology import NetworkHamiltonian
    from mfgarchon.geometry.graph.network_geometry import GridNetwork
    from tests.conftest import NETWORK_VOLATILITY, network_model_form

    a, b = GridNetwork(width=3, height=3), GridNetwork(width=4, height=2)
    a.create_network()
    b.create_network()
    first = network_model_form(a, T=0.2, Nt=4, volatility=NETWORK_VOLATILITY, hamiltonian=NetworkHamiltonian())
    given = first.components.hamiltonian if handed == "the components' hamiltonian" else first.hamiltonian_class
    second = network_model_form(b, T=0.2, Nt=4, volatility=NETWORK_VOLATILITY, hamiltonian=given)
    assert second.hamiltonian_class.geometry is b
    assert first.hamiltonian_class.geometry is a


# ---------------------------------------------------------------------------------------------------------------------
# M4: the components-form record
# ---------------------------------------------------------------------------------------------------------------------


def test_the_record_a_rebuild_replays_holds_the_problems_own_components():
    """M4: a rebuild replays the problem's own copy, so a change the caller makes to their object afterwards does not
    reach it. At 8be0c154 the record held the caller's object: the rebuilt initial density differed by 9.4387e-01."""
    given = _components(hamiltonian=_H(V))
    problem = _problem(given)
    assert problem._components_inputs["components"] is problem.components
    given.m_initial = lambda x: 1.0 + 0.0 * np.asarray(x[0], dtype=float)
    rebuilt = _quiet(lambda: problem._rebuilt(Nt=12))
    np.testing.assert_array_equal(rebuilt.get_m_initial(), problem.get_m_initial())


# ---------------------------------------------------------------------------------------------------------------------
# M6: whether a binding is this problem's
# ---------------------------------------------------------------------------------------------------------------------


class _KeepsItsFirstBinding:
    """A user's cost that binds once and hands that energy to every problem after."""

    def __init__(self, cost=None):
        self.cost = PotentialCost(lambda x: np.sin(3.0 * np.asarray(x[0], dtype=float))) if cost is None else cost
        self.kept = None

    def bind(self, problem):
        if self.kept is None:
            self.kept = self.cost.bind(problem)
        return self.kept


@pytest.mark.parametrize("bounds", [(0.0, 2.0), (1.0, 2.0)], ids=["wider", "shifted, the same spacing"])
@pytest.mark.parametrize("field", ["coupling_cost", "terminal_coupling"])
def test_a_kept_binding_is_refused_on_another_domain(field, bounds):
    """M6 at `_bind_cost`: before #3028 it compared the weights' count alone, and a kept coupling_cost binding solved
    with another domain's weights (through [0, 2], 7.7098e-01 from a fresh cost's on that domain, at 8be0c154). Both
    rows are refused through the grid nodes the library cost built the energy on (plan v4, moved in v5): on the shifted
    grid, at the same spacing, its weights differ from the problem's by rounding alone, within the comparison's
    tolerance."""
    problem = _model_problem(_H(), **{field: _KeepsItsFirstBinding()})
    domain = TensorProductGrid(bounds=[bounds], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1))
    with pytest.raises(
        ValueError,
        match=rf"bind\(problem\): a binding of Model\({field}=\.\.\.\)'s energy was built on grid nodes that are not this "
        r"problem's points",
    ):
        _quiet(lambda: problem.with_domain(domain))


def test_an_interaction_costs_kept_binding_is_refused_on_a_shifted_domain():
    """`InteractionCost` builds its energy from a problem's grid and records the nodes too (plan v5): one kept and moved
    to a domain shifted at the same spacing is refused through them, where its weights, built from the spacing, differ
    from the problem's by rounding alone."""
    kept = _KeepsItsFirstBinding(InteractionCost(GaussianKernel(amplitude=1.0, length_scale=0.2)))
    shifted = TensorProductGrid(bounds=[(1.0, 2.0)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1))
    with pytest.raises(ValueError, match=r"'s energy was built on grid nodes that are not this problem's points"):
        _quiet(lambda: _model_problem(_H(), coupling_cost=kept).with_domain(shifted))


@pytest.mark.parametrize("field", ["coupling_cost", "terminal_coupling"])
def test_a_kept_part_of_a_sum_is_refused_on_another_domain(field):
    """M6's binding read through a sum (plan v5, review 3's P-1): a part a cost kept, summed by `CombinedCost` with a
    library cost, moved to a domain shifted at the same spacing. The one check compares each part a `CombinedEnergy`
    sums. Before, it read the sum alone: accepted at 8be0c154 and 982178c4, the coupling cost 8.2503e-01 and the
    terminal coupling 1.9949e+00 from a fresh build (review 3's `kept_in_a_sum.py`, #3028 plan v5's evidence). The
    control: a sum of library costs, bound afresh on the shifted domain, is accepted."""
    shifted = TensorProductGrid(bounds=[(1.0, 2.0)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1))
    kept = CombinedCost([_KeepsItsFirstBinding(), PotentialCost(lambda x: 0.2 * np.asarray(x[0], dtype=float))])
    with pytest.raises(
        ValueError,
        match=r"'s summed PotentialEnergy \(number 1 of the energies it sums, nested sums included\) was built on grid nodes",
    ):
        _quiet(lambda: _model_problem(_H(), **{field: kept}).with_domain(shifted))
    library = CombinedCost(
        [PotentialCost(cost_potential), PotentialCost(lambda x: 0.2 * np.asarray(x[0], dtype=float))]
    )
    _quiet(lambda: _model_problem(_H(), **{field: library}).with_domain(shifted))


class _HandsAUserBuiltEnergy:
    """A user's cost whose ``bind`` returns one energy the user built for [0, 1] at 21 nodes, whatever it binds to."""

    def __init__(self):
        nodes = np.linspace(0.0, 1.0, 21)
        weights = np.full(21, 0.05)
        weights[[0, -1]] = 0.025
        self.energy = PotentialEnergy(np.sin(3.0 * nodes), weights)

    def bind(self, problem):
        return self.energy


def test_a_refused_construction_stamps_nothing_and_the_energys_own_grid_accepts_it():
    """Review 3's B-1: v4 stamped the energy `_bind_cost` was handed before the one check ran, so a construction on
    [0, 2] that refused a user-built energy stamped [0, 2]'s nodes on it, and its own [0, 1] problem was then refused,
    "was bound on nodes" it never was (at 982178c4; accepted at 8be0c154). Plan v5 stamps only where a library cost
    builds the energy on a grid, so a user-built energy carries none and is compared on its weights (#3035)."""
    cost = _HandsAUserBuiltEnergy()
    wider = TensorProductGrid(bounds=[(0.0, 2.0)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1))
    with pytest.raises(ValueError, match=r"'s energy's weights are not this problem's measure"):
        _quiet(lambda: _model_problem(_H(), coupling_cost=cost).with_domain(wider))
    assert nodes_an_energy_was_bound_on(cost.energy) is None
    assert _model_problem(_H(), coupling_cost=cost).coupling_energy is cost.energy


GRIDS = {
    "1-D": lambda: _grid(),
    "2-D": lambda: TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 2.0)], Nx_points=[9, 7], boundary_conditions=no_flux_bc(dimension=2)
    ),
    "graded": lambda: TensorProductGrid(
        bounds=[(0.0, 1.0)],
        Nx_points=[21],
        spacing_type="custom",
        custom_coordinates=[np.linspace(0.0, 1.0, 21) ** 2],
        boundary_conditions=no_flux_bc(dimension=1),
    ),
    "periodic": lambda: TensorProductGrid(
        bounds=[(0.0, 1.0)], Nx_points=[21], boundary_conditions=periodic_bc(dimension=1)
    ),
}
COSTS = {
    "PotentialCost": lambda: PotentialCost(lambda x: 0.5 * np.asarray(x[0], dtype=float)),
    "InteractionCost": lambda: InteractionCost(GaussianKernel(amplitude=1.0, length_scale=0.25)),
    "their sum": lambda: (
        PotentialCost(lambda x: 0.5 * np.asarray(x[0], dtype=float))
        + InteractionCost(GaussianKernel(amplitude=1.0, length_scale=0.25))
    ),
}


@pytest.mark.parametrize("field", ["coupling_cost", "terminal_coupling"])
@pytest.mark.parametrize("cost", list(COSTS))
@pytest.mark.parametrize("grid", list(GRIDS))
def test_every_library_cost_is_this_problems_on_each_grid(grid, cost, field):
    """The control of the check's weights: every library cost binds on the problem's measure, bitwise, on a 1-D, a 2-D,
    a graded and a periodic grid. An InteractionCost on a periodic axis is refused by its own refusal, before the
    check, at 8be0c154 as here."""
    if grid == "periodic" and cost != "PotentialCost":
        with pytest.raises(ValueError, match=r"this convolution is Euclidean"):
            _quiet(lambda: _domain_problem(GRIDS[grid](), **{field: COSTS[cost]()}))
        return
    problem = _quiet(lambda: _domain_problem(GRIDS[grid](), **{field: COSTS[cost]()}))
    energy = problem.coupling_energy if field == "coupling_cost" else problem.terminal_energy
    np.testing.assert_array_equal(
        np.asarray(energy.weights, dtype=float).ravel(),
        np.asarray(problem.spatial_measure().weights, dtype=float).ravel(order="C"),
    )


def _domain_problem(domain, **model):
    return MFGProblem(
        model=Model(hamiltonian=_H(), volatility=0.3, **model),
        domain=domain,
        conditions=Conditions(
            m_initial=lambda x: 1.0 + 0.0 * np.asarray(x[0], dtype=float),
            u_terminal=lambda x: 0.0 * np.asarray(x[0], dtype=float),
            T=0.2,
        ),
        Nt=4,
    )


def _mesh(kind):
    import skfem

    from mfgarchon.alg.numerical.fem.mesh_adapter import skfem_to_meshdata
    from mfgarchon.geometry.meshes.mesh_2d import Mesh2D

    axis = np.linspace(0.0, 1.0, 7)
    base = skfem.MeshTri.init_tensor(axis, axis)
    p, t = base.p.copy(), base.t.copy()
    if kind == "stretched":
        p = p * np.array([[1.25], [1.0]])
    mesh = Mesh2D(domain_type="rectangle", bounds=(0.0, float(p[0].max()), 0.0, 1.0))
    mesh.mesh_data = skfem_to_meshdata(skfem.MeshTri(p, t))
    mesh.boundary_conditions = no_flux_bc(dimension=2)
    return mesh


def _mesh_problem(mesh, cost):
    return _quiet(
        lambda: MFGProblem(
            model=Model(hamiltonian=_H(), volatility=0.25, coupling_cost=cost, terminal_coupling=cost),
            domain=mesh,
            conditions=Conditions(
                m_initial=lambda x: np.exp(-6 * sum((xi - 0.35) ** 2 for xi in x)),
                u_terminal=lambda x: 0.2 * sum(x),
                T=0.4,
            ),
            Nt=5,
        )
    )


def test_a_solver_binding_on_other_nodes_is_refused_on_both_routes_off_a_grid():
    """M6 off a grid: an HJB-FEM P1 binding from a stretched mesh with the same vertex count, of the same cost object.
    At 8be0c154 `terminal_value` refused it and the coupling route accepted it, off by 8.4238e-02. Control: the
    problem's own solver's binding is accepted on both."""
    pytest.importorskip("skfem")
    from mfgarchon.alg.numerical.coupling.source_composition import compose_hjb_source
    from mfgarchon.alg.numerical.fem import HJBFEMSolver

    cost = InteractionCost(GaussianKernel(amplitude=1.0, length_scale=0.25))
    problem = _mesh_problem(_mesh("plain"), cost)
    own = HJBFEMSolver(problem, order=1)
    other = HJBFEMSolver(_mesh_problem(_mesh("stretched"), cost), order=1)
    x = np.asarray(problem.geometry.get_spatial_grid(), dtype=float)
    m_T = np.exp(-4 * np.sum((x - 0.45) ** 2, axis=1))
    M = np.tile(m_T, (problem.Nt + 1, 1))
    problem.terminal_value(m_T, binding=own.terminal_binding())
    compose_hjb_source(problem, M, np.zeros_like(M), binding=own.coupling_binding())(0.0, x)
    refused = r"on 49 points that are not this problem's 49, in their order, compared within a relative tolerance"
    with pytest.raises(ValueError, match=refused):
        problem.terminal_value(m_T, binding=other.terminal_binding())
    with pytest.raises(ValueError, match=refused):
        compose_hjb_source(problem, M, np.zeros_like(M), binding=other.coupling_binding())


def test_on_a_grid_a_binding_handed_in_is_judged_and_the_problems_own_is_read():
    """M6 on a grid, A7's outcome: both routes refuse a binding that is not this problem's and accept its own, then read
    its own. At 8be0c154 `terminal_value` refused both, and the coupling route accepted both. The composed HJB source
    hands its own binding back at each evaluation, the default solve's path."""
    from mfgarchon.alg.numerical.coupling.source_composition import compose_hjb_source
    from mfgarchon.core.mfg_problem import CouplingBinding

    def costed():
        cost = PotentialCost(lambda x: 0.5 * np.asarray(x[0], dtype=float))
        return _model_problem(_H(), coupling_cost=cost, terminal_coupling=cost)

    problem, another = costed(), costed()
    x = np.asarray(problem.geometry.get_spatial_grid(), dtype=float)
    m_T = np.exp(-4 * (x[:, 0] - 0.5) ** 2)
    M = np.tile(m_T, (problem.Nt + 1, 1))
    own_terminal = CouplingBinding(problem.terminal_energy, x, problem.declared_terminal_coupling)
    own_coupling = CouplingBinding(problem.coupling_energy, x, problem.declared_coupling_cost)
    np.testing.assert_array_equal(problem.terminal_value(m_T, binding=own_terminal), problem.terminal_value(m_T))
    composed = compose_hjb_source(problem, M, np.zeros_like(M), binding=own_coupling)
    np.testing.assert_array_equal(composed(0.0, x), compose_hjb_source(problem, M, np.zeros_like(M))(0.0, x))
    foreign = CouplingBinding(another.coupling_energy, x, another.declared_coupling_cost)
    with pytest.raises(NotImplementedError, match=r"was handed a binding of another problem's terminal coupling"):
        problem.terminal_value(
            m_T, binding=CouplingBinding(another.terminal_energy, x, another.declared_terminal_coupling)
        )
    with pytest.raises(NotImplementedError, match=r"was handed a binding of another problem's coupling cost"):
        compose_hjb_source(problem, M, np.zeros_like(M), binding=foreign)


# ---------------------------------------------------------------------------------------------------------------------
# M7: a Lagrangian in each form
# ---------------------------------------------------------------------------------------------------------------------


def test_the_model_form_refuses_a_lagrangian_and_both_advised_constructions_solve_alike():
    """M7: H from L is decided in one place. The model form refuses a Lagrangian by name, as at 8be0c154 (#2429); its
    advice is run: Model(hamiltonian=...) and a SeparableLagrangian given to MFGComponents(lagrangian=) build, and solve
    alike."""
    with pytest.raises(
        NotImplementedError,
        match=r"Automatic Legendre transform from Lagrangian to Hamiltonian is not yet implemented in the "
        r"model/domain/conditions form \(#2429\)",
    ):
        _quiet(
            lambda: MFGProblem(
                model=Model(lagrangian=_L(V), volatility=0.3),
                domain=_grid(),
                conditions=Conditions(m_initial=m0, u_terminal=g, T=0.5),
                Nt=10,
            )
        )
    lagrangian = _L(V)
    np.testing.assert_array_equal(
        _U(_model_problem(lagrangian.as_hamiltonian())), _U(_problem(_components(lagrangian=lagrangian)))
    )


@pytest.mark.parametrize("door", ["Model", "MFGComponents"])
def test_a_door_given_neither_description_is_refused_and_its_example_builds(door):
    """Neither description is refused by the one refusals function, with Model's wording; the example it gives builds
    at that door."""
    build = {
        "Model": lambda **kw: Model(volatility=0.3, **kw),
        "MFGComponents": lambda **kw: _components(**kw),
    }[door]
    with pytest.raises(ValueError, match=rf"{door} requires a hamiltonian or a lagrangian"):
        build()
    example = hm.SeparableHamiltonian(control_cost=hm.QuadraticControlCost(control_cost=1.0), coupling=lambda m: m**2)
    build(hamiltonian=example)


@pytest.mark.parametrize("door", ["Model", "MFGComponents"])
def test_a_hamiltonian_that_is_not_one_is_refused_where_it_is_given(door):
    """The one refusals function refuses it at either door. Before #3028 `Model` took it, and the refusal came where the
    problem built its components."""

    def not_a_hamiltonian(t, x, p, m):
        return 0.5 * p**2

    build = {
        "Model": lambda: Model(hamiltonian=not_a_hamiltonian, volatility=0.3),
        "MFGComponents": lambda: _components(hamiltonian=not_a_hamiltonian),
    }[door]
    with pytest.raises(TypeError, match=r"hamiltonian must be a HamiltonianBase instance, got function"):
        build()


# ---------------------------------------------------------------------------------------------------------------------
# A problem pickled before this change
# ---------------------------------------------------------------------------------------------------------------------


def _in_the_8be0c154_layout(problem):
    """``problem``'s state as 8be0c154 pickled it: no ``_hamiltonian`` or ``_lagrangian`` on the problem, and the derived
    operators, carrying no mark, in its components' private slots. Built here, since the standard pickle refuses a walled
    problem's composed potential, a local function (#3031), and cloudpickle, which pickles it, is not declared."""
    state = problem.__getstate__()
    components = copy.copy(state["components"])
    for slot, held in (
        ("_hamiltonian_class", state.pop("_hamiltonian")),
        ("_lagrangian_class", state.pop("_lagrangian")),
    ):
        unmarked = copy.copy(held)
        vars(unmarked).pop(_COMPOSED_BY_A_PROBLEM, None)
        if "_potential" in vars(unmarked):
            # The composed potential as 8be0c154 held it: the same function, with no mark, which did not exist then
            f = vars(unmarked)["_potential"]
            vars(unmarked)["_potential"] = types.FunctionType(
                f.__code__, f.__globals__, f.__name__, f.__defaults__, f.__closure__
            )
        vars(components)[slot] = unmarked
    state["components"] = components
    return state


@pytest.mark.parametrize("load", ["the 8be0c154 layout", "copy.copy", "copy.deepcopy"])
def test_a_walled_problem_derives_what_its_routes_read_when_it_loads(load):
    """§ 4.5 (draw 3's row 5): a problem unpickled or copied derives its Hamiltonian and Lagrangian again, by the
    construction's own steps, from the inputs it holds. The composed operator carries the composition's mark, so it is
    refused as an input, and the wall is composed once. At b216c445 a walled problem cloudpickled at 8be0c154 loaded its
    composed H unmarked, and a walled second problem given it ran the wall twice: 1.6397e-01 (#3028 comment
    7310259689, `walled_pickle_3028.py`)."""
    first = _problem(_components(hamiltonian=_H(V)), walled=True)
    if load == "the 8be0c154 layout":
        loaded = MFGProblem.__new__(MFGProblem)
        loaded.__setstate__(_in_the_8be0c154_layout(first))
    else:
        loaded = getattr(copy, load.split(".")[1])(first)
    with pytest.raises(ValueError, match=r"carries what a problem composed with its soft wall"):
        _components(hamiltonian=loaded.hamiltonian_class)
    np.testing.assert_array_equal(_U(loaded), _U(first))


def test_a_problem_pickled_before_this_change_holds_its_derived_operators():
    """A problem pickled at 8be0c154, when its derived Hamiltonian and Lagrangian sat in its components' private slots,
    holds them as its own when it loads, and its components carry nothing derived. It solves as a fresh build.

    The fixture is an unwalled problem built from this module's module-level callables, written at 8be0c154 by::

        # with this module copied into a checkout of 8be0c154, at the same path, and PYTHONPATH set to it
        import pickle
        from tests.unit.test_core import test_a_problems_derived_state_has_one_owner_3028 as t
        problem = t._problem(t._components(hamiltonian=t._H(t.V)))
        assert problem.components.__dict__["_hamiltonian_class"] is problem.components.hamiltonian
        t.PICKLED_AT_8BE0C154.write_bytes(pickle.dumps(problem))
    """
    problem = pickle.loads(PICKLED_AT_8BE0C154.read_bytes())
    for components in (problem.components, problem._components_inputs["components"]):
        assert "_hamiltonian_class" not in vars(components)
        assert "_lagrangian_class" not in vars(components)
    assert problem.hamiltonian_class is problem.components.hamiltonian
    assert isinstance(problem.lagrangian_class, hm.SeparableLagrangian)
    np.testing.assert_array_equal(_U(problem), _U(_problem(_components(hamiltonian=_H(V)))))


# ---------------------------------------------------------------------------------------------------------------------
# M8 (plan v3, § 4.7): the model form's components, refused at the components form's door
# ---------------------------------------------------------------------------------------------------------------------

M8_MODEL = Model(hamiltonian=_H(V), volatility=0.3, coupling_cost=PotentialCost(cost_potential))
HANDED_ON = {
    "problem.components": lambda c: c,
    "copy.copy": copy.copy,
    "copy.deepcopy": copy.deepcopy,
    "dataclasses.replace": dataclasses.replace,
    "pickle": lambda c: pickle.loads(pickle.dumps(c)),
}


def _m8_model_form():
    return _quiet(
        lambda: MFGProblem(
            model=M8_MODEL, domain=_grid(), conditions=Conditions(m_initial=m0, u_terminal=g, T=0.5), Nt=10
        )
    )


@pytest.mark.parametrize("handed", list(HANDED_ON))
def test_a_model_form_problems_components_are_refused_at_the_components_door(handed):
    """The construction builds a model-form problem's components from its Model and Conditions, and they hold no field
    for the Model's coupling cost, terminal coupling or volatility: a components-form problem built from them, or from a
    copy, a replace or a pickle of them, dropped the Model's coupling cost with no error: with this file's fixture,
    1.5837e-01 on each carrier at 8be0c154 and b216c445 (`fixture_figures_3028.py` version 2, #3028 plan v5's
    evidence). The class is the mark, which each of these keeps. The refusal's advice, run as worded: the Model, domain
    and Conditions that problem was given."""
    first = _m8_model_form()
    with pytest.raises(
        ValueError, match=r"the components a model/domain/conditions problem's construction built"
    ) as refused:
        _problem(HANDED_ON[handed](first.components))
    for name in ("coupling_cost", "terminal_coupling", "volatility", "volatility_kind"):
        assert name in str(refused.value)
    np.testing.assert_array_equal(_U(_m8_model_form()), _U(first))


def test_a_components_form_problems_components_are_handed_on():
    """The control: a components-form problem's components are the caller's description, copied, and a second problem
    built from them, or from a copy of them, solves as the first."""
    first = _problem(_components(hamiltonian=_H(V)))
    for handed in ("problem.components", "copy.copy"):
        np.testing.assert_array_equal(_U(_problem(HANDED_ON[handed](first.components))), _U(first))


# ---------------------------------------------------------------------------------------------------------------------
# M9 (plan v3.1): create_lions_source(energy) of an energy that is not the problem's
# ---------------------------------------------------------------------------------------------------------------------


def _bound_energy(upper):
    return _quiet(
        lambda: MFGProblem(
            model=Model(hamiltonian=_H(), volatility=0.3, coupling_cost=PotentialCost(cost_potential)),
            domain=TensorProductGrid(
                bounds=[(0.0, upper)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1)
            ),
            conditions=Conditions(m_initial=m0, u_terminal=g, T=0.5),
            Nt=10,
        )
    ).coupling_energy


def _sourced(upper, energy):
    from mfgarchon.alg.numerical.coupling.lions_correction import create_lions_source

    return _quiet(
        lambda: MFGProblem(
            geometry=TensorProductGrid(
                bounds=[(0.0, upper)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1)
            ),
            T=0.5,
            Nt=10,
            volatility=0.3,
            components=_components(hamiltonian=_H()),
            source_term_hjb=create_lions_source(energy),
        )
    )


def test_a_lions_source_of_another_grids_energy_is_refused():
    """`create_lions_source(energy)` reads a bound energy's flat derivative, and nothing decided whether the energy was the
    problem's: a problem on [0, 2] given an energy bound on [0, 1], with the same node count, solved off by 1.6518e-01,
    with this file's fixture, with no error at 8be0c154 and b216c445 (`fixture_figures_3028.py`, #3028 plan v4's
    evidence). The construction compares the grid nodes the library cost built the energy on, and its weights, with the problem's,
    the one check's comparison. The control: on its own grid, accepted, and solved as the specification is."""
    with pytest.raises(
        ValueError,
        match=r"create_lions_source\(energy\)\): the energy was built on grid nodes that are not this problem's",
    ):
        _sourced(2.0, _bound_energy(1.0))
    specified = _quiet(
        lambda: MFGProblem(
            model=Model(hamiltonian=_H(), volatility=0.3, coupling_cost=PotentialCost(cost_potential)),
            domain=_grid(),
            conditions=Conditions(m_initial=m0, u_terminal=g, T=0.5),
            Nt=10,
        )
    )
    np.testing.assert_allclose(_U(_sourced(1.0, _bound_energy(1.0))), _U(specified), rtol=0, atol=1e-12)


def test_an_energy_that_carries_no_nodes_is_refused_on_its_weights():
    """An energy a user builds carries no nodes a problem bound it on, so only its weights are compared (plan v4): one
    on [0, 1]'s measure, handed as a source to a problem on [0, 2] with the same node count, is refused on them."""
    from mfgarchon.alg.numerical.coupling.lions_correction import create_lions_source
    from mfgarchon.operators.interaction import PotentialEnergy

    energy = PotentialEnergy(np.ones(21), _problem(_components(hamiltonian=_H())).spatial_measure().weights)
    with pytest.raises(ValueError, match=r"the energy's weights are not this problem's measure"):
        _quiet(
            lambda: MFGProblem(
                geometry=TensorProductGrid(
                    bounds=[(0.0, 2.0)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1)
                ),
                T=0.5,
                Nt=10,
                volatility=0.3,
                components=_components(hamiltonian=_H()),
                source_term_hjb=create_lions_source(energy),
            )
        )


def test_an_energy_on_the_problems_own_grid_is_accepted_within_rounding():
    """Plan v4 (a), review 2's B1: an energy built from the problem's own grid's spacing, whose weights differ from
    `spatial_measure().weights` by rounding alone, is accepted, the comparison being within a relative tolerance of
    1e-12 of the largest weight. Bitwise, 899a7212 refused it, on [0.1, 1.3] with 37 nodes."""
    from mfgarchon.alg.numerical.coupling.lions_correction import create_lions_source
    from mfgarchon.operators.interaction import ConvolutionCouplingOperator, QuadraticInteractionEnergy

    grid = TensorProductGrid(bounds=[(0.1, 1.3)], Nx_points=[37], boundary_conditions=no_flux_bc(dimension=1))
    energy = QuadraticInteractionEnergy(
        ConvolutionCouplingOperator(
            GaussianKernel(amplitude=1.3, length_scale=0.1), grid_shape=(37,), spacings=list(grid.spacing)
        )
    )
    problem = _quiet(
        lambda: MFGProblem(
            geometry=grid,
            T=0.5,
            Nt=10,
            volatility=0.3,
            components=_components(hamiltonian=_H()),
            source_term_hjb=create_lions_source(energy),
        )
    )
    measure = np.asarray(problem.spatial_measure().weights, dtype=float).ravel()
    assert not np.array_equal(np.asarray(energy.weights, dtype=float).ravel(), measure)


def test_a_model_form_problem_loaded_from_the_old_layout_holds_marked_components():
    """Plan v4 (b), review 2's B2: a model-form problem pickled at 8be0c154 held plain `MFGComponents`, and the one
    deriver marks them as it loads, so the components= form refuses them. Built here in that layout: its components'
    class plain."""
    first = _m8_model_form()
    state = first.__getstate__()
    components = copy.copy(state["components"])
    components.__class__ = MFGComponents
    state["components"] = components
    loaded = MFGProblem.__new__(MFGProblem)
    loaded.__setstate__(state)
    with pytest.raises(ValueError, match=r"the components a model/domain/conditions problem's construction built"):
        _problem(loaded.components)


def test_models_advice_for_a_bound_energy_is_run_as_worded():
    """`Model(coupling_cost=<a bound energy>)` is refused, advising the specification it was bound from or, on the grid
    it was bound on, `create_lions_source(energy)` as `source_term_hjb`. Both advised constructions are run: the
    specification builds, and the source on its own grid solves as the specification does."""
    energy = _bound_energy(1.0)
    with pytest.raises(
        TypeError, match=r"on the grid it was bound on, pass create_lions_source\(energy\) as source_term_hjb"
    ):
        Model(hamiltonian=_H(), volatility=0.3, coupling_cost=energy)
    specified = _quiet(
        lambda: MFGProblem(
            model=Model(hamiltonian=_H(), volatility=0.3, coupling_cost=PotentialCost(cost_potential)),
            domain=_grid(),
            conditions=Conditions(m_initial=m0, u_terminal=g, T=0.5),
            Nt=10,
        )
    )
    np.testing.assert_allclose(_U(_sourced(1.0, energy)), _U(specified), rtol=0, atol=1e-12)
