"""#3018: which inputs of a problem a route refuses has one owner, the problem's declaration.

`MFGProblem._inputs_some_route_refuses` lists what a problem holds that some route does not read, from its state when a
route is built, and `refuse_what_this_route_does_not_read` reads it at every route's entry: an override of its own of
each input `route_inputs.INPUTS` lists, and of each name `RETIRED_NAMES` lists, which every route refuses; and
`components.boundary_conditions` set after construction, which the network solvers, `with_*` and `solve(Nt=)` refuse and
the other routes read. An assignment that the problem's constructor did not make is refused at its own line: a name a
constructor writes, at any time; any other public name once MFGProblem.__init__ has returned; and a field of the
problem's own components once it has returned. `Model` and `Conditions` are frozen (#2745).
"""

from __future__ import annotations

import abc
import copy
import dataclasses
import functools
import importlib
import inspect
import pickle
import re
import typing
import warnings

import pytest

import numpy as np

from mfgarchon import MFGProblem
from mfgarchon.core.mfg_components import _FIELD_ADVICE
from mfgarchon.core.mfg_problem import _ABSENT, _PARAMETER_ADVICE

# ---- the pins -------------------------------------------------------------------------------------------------------

NT = 4
# A problem on a mesh or a point cloud, or with a density of mass 2, warns of the density's mass, which is not these pins'
# subject
MASS_IS_NOT_THE_SUBJECT = pytest.mark.filterwarnings("ignore:initial density mass:UserWarning")


def _grid():
    from mfgarchon.geometry import TensorProductGrid
    from mfgarchon.geometry.boundary import no_flux_bc

    return TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1))


def _uniform(x):
    return 1.0


def _zero(x):
    return 0.0


def _components(cost=1.0, u_terminal=_zero, **kw):
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
    from mfgarchon.core.mfg_components import MFGComponents

    # module-level conditions, so a problem can be pickled
    return MFGComponents(
        hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=cost)),
        m_initial=_uniform,
        u_terminal=u_terminal,
        **kw,
    )


def _plain(cls=None, components=None, **kw):
    from mfgarchon import MFGProblem

    kw = {"geometry": _grid(), "T": 0.3, "Nt": NT, "volatility": 0.3, **kw}
    return (cls or MFGProblem)(components=components or _components(), **kw)


def _model(cost=1.0, **kw):
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
    from mfgarchon.core.model import Model

    return Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=cost)), **{"volatility": 0.3, **kw})


def _conditions(**kw):
    from mfgarchon.core.model import Conditions

    return Conditions(**{"m_initial": _uniform, "u_terminal": _zero, "T": 0.3, **kw})


def _in_the_model_form_plain(cls=None, model=None, domain=None, conditions=None, **kw):
    from mfgarchon import MFGProblem

    return (cls or MFGProblem)(
        model=model or _model(), domain=domain or _grid(), conditions=conditions or _conditions(), Nt=NT, **kw
    )


class _PlainOwnFirst(MFGProblem):
    """An MFGProblem that sets names of its own before MFGProblem.__init__ runs."""

    def __init__(self, own, **kwargs):
        for name, value in own.items():
            setattr(self, name, value)
        super().__init__(**kwargs)


def _on_a_network(cls=None, **kw):
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.extensions.topology import NetworkHamiltonian
    from mfgarchon.geometry.graph.network_geometry import GridNetwork

    components = MFGComponents(hamiltonian=NetworkHamiltonian(), m_initial=lambda x: 1 / 9, u_terminal=_zero)
    return (cls or MFGProblem)(
        geometry=GridNetwork(width=3, height=3), components=components, T=0.3, Nt=NT, volatility=0.3, **kw
    )


def _solve(problem, **kw):
    # the Picard tolerance equal to the HJB's Newton default, 1e-6, which a tighter one warns about (#1081)
    return problem.solve(max_iterations=2, tolerance=1e-6, verbose=False, **kw)


def _finite(result):
    return bool(np.all(np.isfinite(np.asarray(result.U))))


def test_the_declaration_is_read_again_by_each_route_built_on_one_problem():
    """Rec S3 of review 1 of #3020: two routes built on one problem, its state changed between them, each read the
    state at its own build. Under line 57 the one change a built problem takes is line 51's allowance: a network solver
    built before its components' boundary_conditions are set builds, and one built after refuses them. Mutant: the
    declaration kept from the first route built."""
    pytest.importorskip("igraph")
    from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver
    from mfgarchon.geometry.boundary import no_flux_bc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = _on_a_network()
        NetworkHJBSolver(problem)
        problem.components.boundary_conditions = no_flux_bc(dimension=1)
        with pytest.raises(NotImplementedError, match=re.escape("components.boundary_conditions")):
            NetworkHJBSolver(problem)


def _half_square(x):
    return 0.5 * np.asarray(x[0], dtype=float) ** 2


def _linear(x):
    return np.asarray(x[0], dtype=float)


def _two(x):
    return 2.0


def _own_g(self, x):
    return 3.0


def _own_method(self, *args, **kwargs):
    raise AssertionError("a retired hook was called")


def test_a_retired_hook_is_refused_on_a_network():
    """On a network too, a `g` of the problem's own is refused by name (#3018)."""
    pytest.importorskip("igraph")
    from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = _on_a_network(cls=_PlainOwnFirst, own={"g": _own_g})
        with pytest.raises(NotImplementedError, match=r"\bg\b"):
            NetworkHJBSolver(problem)


@pytest.mark.parametrize("value", [0.0, np.poly1d([7.0])], ids=["0.0", "poly1d"])
def test_a_terminal_source_of_its_own_is_held_where_it_is_not_none(value):
    """Held means not None: a `terminal_cost` set to 0.0, which is falsy, or to `np.poly1d([7.0])`, callable and of
    length 0, before MFGProblem.__init__ runs, is refused by name as the problem's own."""
    problem = _plain(cls=_PlainOwnFirst, own={"terminal_cost": value})
    with pytest.raises(NotImplementedError, match=re.escape("terminal_cost")):
        _solve(problem)


# ---- stage 2: an override of an input (Q-1, Q-2) ----------------------------------------------------------------------


def _overriding(name):
    """A subclass of MFGProblem with its own ``name``: a method or property that defers to the class's, or, for a name
    no class on its MRO defines, a value."""
    static = inspect.getattr_static(MFGProblem, name, None)
    if static is None:
        own = 0.1
    elif isinstance(static, property):
        own = property(static.fget, static.fset)
    else:

        def own(self, *args, **kwargs):
            return static(self, *args, **kwargs)

    return type(f"Own_{name}", (MFGProblem,), {name: own})


def _inputs():
    from mfgarchon.core.route_inputs import INPUTS

    return INPUTS


@pytest.mark.parametrize("name", sorted(_inputs()))
def test_an_override_of_each_input_is_refused_by_name_on_every_route(name):
    """Q-1 (the user's ruling of 2026-11-30): a subclass's own of each name `INPUTS` lists is refused by name, on a
    plain MFGProblem, by a route of each family: `problem.solve()`, `HJBFDMSolver`, `FPFDMSolver` and
    `FixedPointIterator` over solvers built on another problem. Mutant: an override not declared."""
    from mfgarchon.alg.numerical.coupling import FixedPointIterator
    from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver

    cls = _overriding(name)
    pattern = rf"\b{re.escape(name)}\b"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = _plain(cls=cls)
    with pytest.raises(NotImplementedError, match=pattern):
        _solve(problem)
    with pytest.raises(NotImplementedError, match=pattern):
        HJBFDMSolver(problem)
    with pytest.raises(NotImplementedError, match=pattern):
        FPFDMSolver(problem)
    plain = _plain()
    with pytest.raises(NotImplementedError, match=pattern):
        FixedPointIterator(problem, HJBFDMSolver(plain), FPFDMSolver(plain))


@MASS_IS_NOT_THE_SUBJECT
def test_an_override_is_refused_on_a_mesh_and_on_a_network():
    """Line 49: an override of an input is refused on a mesh and on a network as on a grid: a subclass's own `H` by
    `problem.solve()` on a Mesh1D, and by `NetworkHJBSolver` on a network. Mutant: an override not declared."""
    pytest.importorskip("igraph")
    from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver

    on_a_mesh = _on_a_domain_that_holds_none(_mesh(), cls=_overriding("H"))
    with pytest.raises(NotImplementedError, match=re.escape("Own_H")):
        _solve(on_a_mesh)
    on_a_network = _on_a_network(cls=_overriding("H"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(NotImplementedError, match=r"\bH\b"):
            NetworkHJBSolver(on_a_network)


@pytest.mark.parametrize("name", ["H", "get_u_terminal", "Dx"])
def test_an_input_set_on_the_problem_is_its_own(name):
    """Q-1: an input set on the problem before MFGProblem.__init__ runs, not on its class, is the problem's own as well,
    refused by name by a route. Set on a built problem, it is refused at its own line (line 57). Mutant: an override
    looked up on the class alone."""
    value = 0.1 if name == "Dx" else _own_method
    problem = _plain(cls=_PlainOwnFirst, own={name: value})
    with pytest.raises(NotImplementedError, match=rf"\b{name}\b"):
        _solve(problem)
    with pytest.raises(NotImplementedError, match=re.escape(f"MFGProblem.{name}")):
        setattr(_plain(), name, value)


def _supplying(name):
    """A subclass of MFGProblem whose ``__getattr__`` supplies ``name``, which no class on its MRO defines."""

    def supplies(self, attribute):
        if attribute == name:
            return 0.1
        raise AttributeError(attribute)

    return type(f"Supplies_{name}", (MFGProblem,), {"__getattr__": supplies})


@pytest.mark.parametrize("name", ["Dx", "nu"])
def test_a_name_no_library_class_defines_is_refused_wherever_the_problem_has_it(name):
    """No library class defines `Dx` or `nu`, so a problem's own is held wherever the problem has the name at all, as a
    route that reads it by getattr finds it: through a ``__getattr__`` as well as on the instance or its class."""
    with pytest.raises(NotImplementedError, match=rf"\b{name}\b"):
        _solve(_plain(cls=_supplying(name)))


@MASS_IS_NOT_THE_SUBJECT
def test_the_advice_for_each_kind_of_input_run_as_worded():
    """The advice, run (Q-1): for each kind `INPUT_ADVICE` holds, the input it names, given as it words it, builds an
    MFGProblem that solves. The Hamiltonian: in Model(hamiltonian=), and in the components' hamiltonian or lagrangian.
    The coupling costs: Model(coupling_cost=) and Model(terminal_coupling=). The initial density and the terminal
    condition: in Conditions and in the components. The domain: domain= and geometry=, with boundary conditions. The
    volatility: Model(volatility=, volatility_kind=), and volatility= with volatility_kind=. The choice of solver:
    solve(scheme=), and solve(hjb_solver=, fp_solver=)."""
    from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
    from mfgarchon.core.coupling_costs import PotentialCost
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableLagrangian
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.types import NumericalScheme

    lagrangian = MFGComponents(
        lagrangian=SeparableLagrangian(QuadraticControlCost(control_cost=1.0)), m_initial=_uniform, u_terminal=_zero
    )
    field = np.full(11, 0.3)
    built = [
        _in_the_model_form_plain(),
        _plain(),
        _plain(components=lagrangian),
        _in_the_model_form_plain(model=_model(coupling_cost=PotentialCost(_linear))),
        _in_the_model_form_plain(model=_model(terminal_coupling=PotentialCost(_half_square))),
        _in_the_model_form_plain(conditions=_conditions(m_initial=_two, u_terminal=_half_square)),
        _plain(components=_components(u_terminal=_half_square)),
        _in_the_model_form_plain(model=_model(volatility=field, volatility_kind="field")),
        _plain(volatility=field, volatility_kind="field"),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the density's mass is not this pin's subject
        for problem in built:
            assert _finite(_solve(problem))
        problem = _plain()
        assert _finite(_solve(problem, scheme=NumericalScheme.FDM_UPWIND))
        assert _finite(_solve(problem, hjb_solver=HJBFDMSolver(problem), fp_solver=FPFDMSolver(problem)))


# Each input's kind as design line 50 rules it, and each retired name's as line 55 does (#3018 7271460870, line 55's
# record; `hamiltonian` joined the retired names by #1919 7346783248): what the refusal of a problem's own advises
RULED_KINDS = {
    "the Hamiltonian": (
        "H", "hamiltonian_class", "lagrangian_class", "dH_dp", "running_cost",
    ),
    "the coupling costs": ("declared_coupling_cost", "coupling_energy", "declared_terminal_coupling", "terminal_energy"),
    "the initial density": ("get_m_initial",),
    "the terminal condition": ("get_u_terminal", "terminal_value"),
    "the domain": ("get_boundary_conditions", "spatial_measure", "domain_type", "is_network"),
    "the volatility": ("get_diffusion_coefficient_field", "volatility", "volatility_kind", "nu", "diffusion"),
    "the choice of solver": ("validate_solver_type",),
}  # fmt: skip
RULED_RETIRED = {
    "terminal_cost": "the terminal condition", "hamiltonian": "the Hamiltonian", "g": "the terminal condition",
    "rho0": "the initial density",
    "initial_density": "the initial density", "f": "the running cost", "sigma": "the volatility",
    "setup_components": "the components", "Dx": "the domain", "get_hjb_residual_m_coupling_term": "the Hamiltonian",
    "dH_dm": "the Hamiltonian",
}  # fmt: skip
# The input each kind's advice must name
ADVICE_NAMES = {
    "the Hamiltonian": "Model(hamiltonian=)", "the coupling costs": "Model(coupling_cost=)",
    "the initial density": "m_initial", "the terminal condition": "u_terminal", "the domain": "domain=",
    "the volatility": "volatility=", "the choice of solver": "scheme=",
    "the running cost": "potential=", "the components": "components=",
}  # fmt: skip


def test_each_input_and_retired_name_has_its_ruled_kind():
    """Each name `INPUTS` and `RETIRED_NAMES` list has the kind design lines 50 and 55 rule, so its refusal advises the
    input that gives it. Mutant: a name given another kind."""
    from mfgarchon.core.route_inputs import ADVICE_BY_NAME, INPUT_ADVICE, INPUTS, RETIRED_NAMES

    assert {name: kind for kind, names in RULED_KINDS.items() for name in names} == INPUTS
    assert set(ADVICE_BY_NAME) == {"get_boundary_conditions"}
    assert RETIRED_NAMES == RULED_RETIRED
    assert set(INPUT_ADVICE) == set(ADVICE_NAMES)


# ---- stage 2: a retired name (amendment line 55) ----------------------------------------------------------------------


def _retired_names():
    from mfgarchon.core.route_inputs import RETIRED_NAMES

    return sorted(RETIRED_NAMES)


@pytest.mark.parametrize("name", _retired_names())
def test_a_retired_name_is_refused_by_name_on_every_route(name):
    """Amendment line 55 (the approver's ruling of 2026-11-30): a subclass's own of each name `RETIRED_NAMES` lists,
    which no route reads, was dropped with no error; it is refused by name, by a route of each family, `problem.solve()`, `HJBFDMSolver`, `FPFDMSolver` and
    `FixedPointIterator` over solvers built on another problem; set on the problem before
    MFGProblem.__init__ runs, it is refused too, and set on a built problem, it is refused at its own line (line 57).
    Mutant: the retired names not declared."""
    from mfgarchon import MFGProblem
    from mfgarchon.alg.numerical.coupling import FixedPointIterator
    from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver

    cls = type(f"Own_{name}", (MFGProblem,), {name: _own_method})
    pattern = rf"\b{re.escape(name)}\b"
    problem, plain = _plain(cls=cls), _plain()
    with pytest.raises(NotImplementedError, match=pattern):
        _solve(problem)
    for build in (
        HJBFDMSolver,
        FPFDMSolver,
        lambda q: FixedPointIterator(q, HJBFDMSolver(plain), FPFDMSolver(plain)),
    ):
        with pytest.raises(NotImplementedError, match=pattern):
            build(problem)
    first = _plain(cls=_PlainOwnFirst, own={name: _own_method})
    with pytest.raises(NotImplementedError, match=rf"\b{name}\b"):
        _solve(first)
    with pytest.raises(NotImplementedError, match=re.escape(f"MFGProblem.{name}")):
        setattr(_plain(), name, _own_method)


@MASS_IS_NOT_THE_SUBJECT
def test_the_advice_review_1_corrects_run_as_worded():
    """The advice, run, of review 1's corrections. M1, the boundary conditions: on a domain that takes them, a mesh's
    boundary_conditions set before the problem is built solves; on a point cloud, the components' boundary_conditions
    in the components= form solve (the model form's allowance is pinned below)."""
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.geometry.boundary import no_flux_bc

    mesh = _mesh()
    mesh.boundary_conditions = no_flux_bc(dimension=1)
    assert _finite(_solve(_on_a_domain_that_holds_none(mesh)))
    components = MFGComponents(
        hamiltonian=_components().hamiltonian,
        m_initial=_bump,
        u_terminal=_away,
        boundary_conditions=no_flux_bc(dimension=1),
    )
    on_a_cloud = _plain(geometry=_cloud(), components=components)
    assert np.all(np.isfinite(_fp_meshless(on_a_cloud)))


def test_a_retired_name_is_held_where_it_is_not_none():
    """Line 55 holds a retired name as stage 1 holds a terminal source (MF-2 of review 3 of #3020): a class whose own of
    each is None holds none of them, and solves as the plain problem. Mutants: held read as present; `hamiltonian` listed
    in `INPUTS`, as before `mfgarchon.meta` was deleted (#1919)."""
    from mfgarchon import MFGProblem

    assert "hamiltonian" in _retired_names()
    none_of_them = type("NoneOfThem", (MFGProblem,), dict.fromkeys(_retired_names()))
    np.testing.assert_array_equal(_solve(_plain(cls=none_of_them)).U, _solve(_plain()).U)


def test_the_advice_for_each_retired_name_run_as_worded():
    """The advice, run (line 55), for the two kinds only the retired names have; the terminal condition, the initial
    density and the volatility are run above. The running cost, given in the Hamiltonian as its potential= for a cost in
    (t, x) and its coupling= for one in m, in Model(hamiltonian=) and in the components' hamiltonian, solves. The
    components, given to the constructor as components= and as model=, domain= and conditions=, solve."""
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.core.model import Model

    def with_a_running_cost():
        return SeparableHamiltonian(
            QuadraticControlCost(control_cost=1.0), potential=lambda t, x: x[0], coupling=lambda m: 0.1 * m,
            coupling_dm=lambda m: 0.1,
        )  # fmt: skip

    in_the_components = MFGComponents(hamiltonian=with_a_running_cost(), m_initial=_uniform, u_terminal=_zero)
    for problem in (
        _in_the_model_form_plain(model=Model(hamiltonian=with_a_running_cost(), volatility=0.3)),
        _plain(components=in_the_components),
        _plain(),
        _in_the_model_form_plain(),
    ):
        assert _finite(_solve(problem))


# ---- stage 2: an assignment, refused at its own line (lines 65 to 68; 7280183547) ------------------------------------


def _refused_as_a_table_name(holder, owner, name, advice):
    return re.escape(f"{holder}.{name}")


def _assigned_after(holder, name):
    """The refused input's token, ``holder.name``: a refusal is matched by what it refuses, not by its wording."""
    return re.escape(f"{holder}.{name}")


def _sets_it_first(name):
    def init(self, **kwargs):
        setattr(self, name, 0.6)
        MFGProblem.__init__(self, **kwargs)

    return type("SetsItFirst", (MFGProblem,), {"__init__": init})


def _sets_it_in_a_hook(name):
    def _detect_solver_compatibility(self):
        MFGProblem._detect_solver_compatibility(self)
        setattr(self, name, 0.6)

    return type("SetsItInAHook", (MFGProblem,), {"_detect_solver_compatibility": _detect_solver_compatibility})


@pytest.mark.parametrize("name", sorted(MFGProblem._assigned_by_the_constructor))
def test_a_name_the_constructor_writes_is_refused_at_any_time(name):
    """Line 66, and the approver's ruling 15: each name of MFGProblem's table, public or private, assigned on a built
    problem in either form, in a subclass's constructor before super().__init__(), or in a hook MFGProblem.__init__
    calls while it runs, is refused at its own line, and the problem keeps what its constructor wrote. Mutant: the
    owner's check removed."""
    advice = MFGProblem._assigned_by_the_constructor[name]
    for problem in (_plain(), _in_the_model_form_plain()):
        held = problem.__dict__.get(name, _ABSENT)
        with pytest.raises(
            NotImplementedError, match=_refused_as_a_table_name("MFGProblem", "MFGProblem", name, advice)
        ):
            setattr(problem, name, 0.6)
        assert problem.__dict__.get(name, _ABSENT) is held
    for cls in (_sets_it_first(name), _sets_it_in_a_hook(name)):
        with pytest.raises(
            NotImplementedError, match=_refused_as_a_table_name(cls.__name__, "MFGProblem", name, advice)
        ):
            _plain(cls=cls)


def test_a_private_name_is_refused_once_the_problem_is_built():
    """A private name the constructor does not write is refused once the build has marked the problem (#3092, R-d), and
    `_volatility`, which it writes, is refused too."""
    problem = _plain()
    with pytest.raises(NotImplementedError, match=_assigned_after("MFGProblem", "_mine")):
        problem._mine = 1
    with pytest.raises(NotImplementedError, match=re.escape("MFGProblem._volatility")):
        problem._volatility = 0.5


class _LabelBeforeTheBase(MFGProblem):
    def __init__(self, **kwargs):
        self.label = "mine"
        super().__init__(**kwargs)


class _LabelAfterTheBase(MFGProblem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.label = "mine"


class _OwnInfo(MFGProblem):
    def get_problem_info(self):
        return {"mine": True}


def test_a_public_name_outside_the_table_is_allowed_until_the_constructor_returns():
    """Line 66: a public name outside the table, set before MFGProblem.__init__ returns, in a subclass's constructor
    ahead of super().__init__(), is held, and the problem solves; set once it has returned, by a subclass's constructor
    or on a built problem in either form, it is refused at its own line, naming the class and the name: a name nothing
    defines, an input, a retired name, an accessor and a read-only property. Mutant: the built mark not read."""
    first = _plain(cls=_LabelBeforeTheBase)
    assert first.label == "mine"
    assert _finite(_solve(first))
    with pytest.raises(NotImplementedError, match=_assigned_after("_LabelAfterTheBase", "label")):
        _plain(cls=_LabelAfterTheBase)
    for problem in (_plain(), _in_the_model_form_plain()):
        for name in ("label", "H", "sigma", "get_problem_info", "Nt_points"):
            with pytest.raises(NotImplementedError, match=_assigned_after("MFGProblem", name)):
                setattr(problem, name, 0.6)


def test_the_advice_for_a_public_name_run_as_worded():
    """Line 68, run: data of your own set before super().__init__() is held, and solves (above); given as
    MFGComponents(parameters=) in the components= form it is read back, and the problem solves. A built problem's
    components refuse an in-place change to their parameters, in either form, so an update is refused and leaves them
    as they were (#3092, N3). An accessor defined on a subclass is the subclass's, and the problem solves (the
    approver's S2). A read-only property follows what it derives from: Nt_points is Nt + 1. Mutant: the parameters held
    as the caller's dict."""
    mine = _plain(components=_components(parameters={"mine": 3}))
    assert mine.components.parameters["mine"] == 3
    assert _finite(_solve(mine))
    for problem in (mine, _in_the_model_form_plain()):
        with pytest.raises(TypeError, match=r"\.parameters\b"):  # either form's components class
            problem.components.parameters["more"] = 4
        assert "more" not in problem.components.parameters
    own = _plain(cls=_OwnInfo)
    assert own.get_problem_info() == {"mine": True}
    assert _finite(_solve(own))
    assert _plain(Nt=8).Nt_points == 9


def test_an_augmented_assignment_of_a_held_array_changes_nothing():
    """Line 65, item 11, and #3092: a built problem holds its arrays read-only, so an augmented assignment of one is
    refused in place, before the assignment's own refusal could run, and `problem.m_initial *= 2` leaves the array as it
    was. At 7dc81679d it left the array doubled. Mutant: the build's arrays left writeable."""
    problem = _plain()
    before = np.array(problem.m_initial, copy=True)
    with pytest.raises(ValueError):
        problem.m_initial *= 2
    np.testing.assert_array_equal(problem.m_initial, before)


def _with_density(m_initial):
    from mfgarchon.core.mfg_components import MFGComponents

    return MFGComponents(hamiltonian=_components().hamiltonian, m_initial=m_initial, u_terminal=_zero)


@pytest.mark.parametrize("field", sorted({**_FIELD_ADVICE, "data_of_my_own": None}))
def test_a_field_of_the_problems_own_components_is_refused_once_the_constructor_has_returned(field):
    """Line 66, and the approver's rulings 1 and 14: a field of a built problem's own components, private ones included,
    or a name of one's own on them, assigned in either form, is refused at its own line, with the field's advice (line
    68). The components the caller gave, and a copy of the problem's (`copy.copy`, `copy.deepcopy`,
    `dataclasses.replace`), are ordinary components objects. Mutants: the components' check removed; a private field
    passed; the mark carried by a copy."""
    given = _components()
    for problem in (_plain(components=given), _in_the_model_form_plain()):
        with pytest.raises(
            NotImplementedError,
            match=re.escape(f"MFGComponents.{field}"),
        ):
            setattr(problem.components, field, None)
        for copied in (copy.copy(problem.components), copy.deepcopy(problem.components)):
            setattr(copied, field, None)
        setattr(dataclasses.replace(problem.components), field, None)
    setattr(given, field, None)


@MASS_IS_NOT_THE_SUBJECT
def test_the_advice_for_each_field_of_the_components_run_as_worded():
    """Line 58, run: each field's advice, given as it words it in each form it names, builds a problem whose own
    components hold it: MFGComponents(hamiltonian=, lagrangian=, m_initial=, u_terminal=, parameters=, description=,
    problem_type=) in the components= form, and Model(hamiltonian=), Conditions(m_initial=) and Conditions(u_terminal=)
    in the model/domain/conditions form, each problem solving; and Model(lagrangian=), which the advice says cannot
    yet be assembled, is refused (#2429)."""
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian, SeparableLagrangian
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.core.model import Model

    def hamiltonian():
        return SeparableHamiltonian(QuadraticControlCost(control_cost=2.0))

    H, L = hamiltonian(), SeparableLagrangian(QuadraticControlCost(control_cost=2.0))
    components_form = {
        "hamiltonian": (_plain(components=MFGComponents(hamiltonian=H, m_initial=_uniform, u_terminal=_zero)), H),
        "lagrangian": (_plain(components=MFGComponents(lagrangian=L, m_initial=_uniform, u_terminal=_zero)), L),
        "m_initial": (_plain(components=_with_density(_two)), _two),
        "u_terminal": (_plain(components=_components(u_terminal=_half_square)), _half_square),
        "description": (_plain(components=_components(description="mine")), "mine"),
        "problem_type": (_plain(components=_components(problem_type="mine")), "mine"),
    }
    H2 = hamiltonian()
    model_form = {
        "hamiltonian": (_in_the_model_form_plain(model=Model(hamiltonian=H2, volatility=0.3)), H2),
        "m_initial": (_in_the_model_form_plain(conditions=_conditions(m_initial=_two)), _two),
        "u_terminal": (_in_the_model_form_plain(conditions=_conditions(u_terminal=_half_square)), _half_square),
    }
    for field, (problem, value) in {**components_form, **{f"model: {k}": v for k, v in model_form.items()}}.items():
        assert getattr(problem.components, field.removeprefix("model: ")) is value, field
        assert _finite(_solve(problem)), field
    with pytest.raises(NotImplementedError, match=re.escape("Lagrangian")):
        _in_the_model_form_plain(model=Model(lagrangian=L, volatility=0.3))
    assert _plain(components=_components(parameters={"mine": 3})).components.parameters == {"mine": 3}


def _seven(x):
    return 7.0


def _model_form(model=None, domain=None, conditions=None, **kw):
    return _in_the_model_form_plain(model=model, domain=domain, conditions=conditions, **kw)


def _zeros_source(t, x, m):
    return np.zeros(np.shape(m))


def _ones(v):
    return np.full(np.shape(v), 1.0)


def _operator():
    from scipy.sparse.linalg import LinearOperator

    return LinearOperator((11, 11), matvec=_ones, dtype=float)


def _soft_wall(x):
    return 0.0 * np.asarray(x[0], dtype=float)


@MASS_IS_NOT_THE_SUBJECT
def test_the_advice_for_each_parameter_run_as_worded():
    """Line 58, run: each parameter's advice, given as it words it in each form it names, builds a problem holding what
    it was given, or is refused where the advice says the constructor refuses it. The model/domain/conditions form is
    given model=, domain=, conditions= and Nt=; the components= form geometry=, spatial_bounds= with
    spatial_discretization=, hjb_geometry= with fp_geometry=, T=, Nt=, time_domain=, diffusion=, volatility=,
    volatility_kind= and components=; either form the sources, the operator and the state penalty."""
    # model=, and in the components= form the Hamiltonian in components= and the volatility in volatility=
    model = _model(cost=2.0, volatility=0.2)
    assert _model_form(model=model)._v1_model is model
    by_components = _plain(components=_components(cost=2.0), volatility=0.2)
    assert by_components.volatility == pytest.approx(0.2)
    # domain= or geometry=; conditions=, or T= with the components' densities
    domain = _grid()
    assert _model_form(domain=domain).geometry is domain
    assert _plain(geometry=domain).geometry is domain
    conditions = _conditions(T=0.6, u_terminal=_half_square)
    assert _model_form(conditions=conditions)._v1_conditions is conditions
    assert pytest.approx(0.6) == _plain(T=0.6, components=_components(u_terminal=_half_square)).T
    # refused in either form
    for name, value in (("constraints", [_soft_wall]), ("drift", _zeros_source)):
        for build in (_plain, _model_form):
            with pytest.raises(ValueError, match=re.escape(f"{name}=")):
                build(**{name: value})
    # spatial_bounds= with spatial_discretization=, and suppress_warnings= with them; domain= in the other form
    on_bounds = _plain(geometry=None, spatial_bounds=[(0.0, 1.0)], spatial_discretization=[10])
    assert on_bounds.spatial_shape == (11,)
    _plain(geometry=None, spatial_bounds=[(0.0, 1.0)], spatial_discretization=[10], suppress_warnings=True)
    for build in (_plain, _model_form):
        with pytest.raises(ValueError, match=re.escape("suppress_warnings=True")):
            build(suppress_warnings=True)
    # hjb_geometry= with fp_geometry= the same object, in place of geometry=; the other form takes neither
    shared = _grid()
    dual = _plain(geometry=None, hjb_geometry=shared, fp_geometry=shared)
    assert dual.hjb_geometry is shared
    assert dual.fp_geometry is shared
    with pytest.raises(ValueError, match=re.escape("hjb_geometry")):
        _model_form(hjb_geometry=shared, fp_geometry=shared)
    # T=, or Conditions(T=); Nt=; time_domain=, or Conditions(T=) and Nt=
    for problem in (_plain(T=0.6), _model_form(conditions=_conditions(T=0.6))):
        assert (problem.T, problem.dt) == (pytest.approx(0.6), pytest.approx(0.6 / NT))
    for problem in (_plain(Nt=8), _in_the_model_form_plain_nt(8)):
        assert problem.Nt == 8
    timed = _plain(T=None, Nt=None, time_domain=(0.6, 8))
    assert (timed.T, timed.Nt) == (pytest.approx(0.6), 8)
    # diffusion=, or Model(volatility=) at sqrt(2 * diffusion); volatility= and volatility_kind=, or in Model
    by_diffusion = _plain(volatility=None, diffusion=0.045)
    by_volatility = _model_form(model=_model(volatility=0.3))
    assert by_diffusion.diffusion == pytest.approx(by_volatility.diffusion)
    for problem in (_plain(volatility=0.2), _model_form(model=_model(volatility=0.2))):
        assert problem.volatility == pytest.approx(0.2)
    field = np.full(11, 0.3)
    for problem in (
        _plain(volatility=field, volatility_kind="field"),
        _model_form(model=_model(volatility=field, volatility_kind="field")),
    ):
        assert problem.volatility_kind == "field"
    # components=, or model=, domain= and conditions=
    assert _finite(_solve(_plain(components=_components())))
    assert _finite(_solve(_model_form()))
    # the sources, the operator and the state penalty, in either form
    operator = _operator()
    for name, value in (
        ("source_term_hjb", _zeros_source),
        ("source_term_fp", _zeros_source),
        ("nonlocal_operator", operator),
        ("state_penalty", _soft_wall),
    ):
        for build in (_plain, _model_form):
            assert getattr(build(**{name: value}), name) is value, name
    for build in (_plain, _model_form):
        assert build(state_penalty=_soft_wall, state_penalty_scale=2.0).state_penalty_scale == 2.0


def _in_the_model_form_plain_nt(Nt):
    from mfgarchon import MFGProblem

    return MFGProblem(model=_model(), domain=_grid(), conditions=_conditions(), Nt=Nt)


@MASS_IS_NOT_THE_SUBJECT
def test_the_advice_for_each_derived_value_run_as_worded():
    """Line 58, run: each derived value's advice names the inputs it derives from, and each moves with them as
    MFGProblem.__init__ derives it: `dt` and `tSpace` with T and Nt; `m_initial` and `initial_mass` with the initial
    density, in either form; `u_terminal` with the terminal condition, in either form; `initial_mass_measure`,
    `dimension`, `spatial_shape`, `num_spatial_points`, `solver_compatible` and `solver_recommendations` with the
    geometry; `mesh_data` on a mesh, `collocation_points` off a grid and `graph_data` on a maze; `geometry_projector`
    with hjb_geometry= and fp_geometry=; `is_custom` in either form."""
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.geometry import TensorProductGrid
    from mfgarchon.geometry.boundary import no_flux_bc
    from mfgarchon.geometry.graph.maze_generator import MazeGeometry

    timed = _plain(T=0.6, Nt=8)
    assert timed.dt == pytest.approx(0.075)
    np.testing.assert_allclose(timed.tSpace, np.linspace(0.0, 0.6, 9))
    for problem in (_plain(components=_with_density(_two)), _model_form(conditions=_conditions(m_initial=_two))):
        np.testing.assert_allclose(problem.m_initial, 2.0)
        assert problem.initial_mass == pytest.approx(2.0)
    for problem in (
        _plain(components=_components(u_terminal=_half_square)),
        _model_form(conditions=_conditions(u_terminal=_half_square)),
    ):
        np.testing.assert_allclose(problem.u_terminal, 0.5 * np.linspace(0.0, 1.0, 11) ** 2)
    on_a_grid, on_a_cloud, on_a_mesh = _plain(), _model_form(domain=_cloud()), _model_form(domain=_mesh())
    assert (on_a_grid.initial_mass_measure, on_a_cloud.initial_mass_measure) == ("grid", "uniform-cell")
    assert on_a_grid.solver_compatible != on_a_cloud.solver_compatible
    assert on_a_grid.solver_recommendations != on_a_cloud.solver_recommendations
    assert np.shape(on_a_cloud.collocation_points) == (21, 1)
    assert on_a_mesh.mesh_data is not None
    plane = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 2.0)], Nx_points=[5, 7], boundary_conditions=no_flux_bc(dimension=2)
    )
    in_the_plane = _model_form(domain=plane, conditions=_conditions(m_initial=_uniform, u_terminal=_zero))
    assert (in_the_plane.dimension, in_the_plane.spatial_shape, in_the_plane.num_spatial_points) == (2, (5, 7), 35)
    maze = _plain(
        geometry=MazeGeometry(rows=3, cols=3, seed=1),
        components=MFGComponents(
            hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)),
            m_initial=_uniform,
            u_terminal=_zero,
        ),
    )
    assert set(maze.graph_data) >= {"adjacency_matrix", "node_positions"}
    shared = _grid()
    assert _plain(geometry=None, hjb_geometry=shared, fp_geometry=shared).geometry_projector is not None
    assert on_a_grid.geometry_projector is None
    assert on_a_grid.is_custom
    assert _model_form().is_custom


# ---- stage 2: each class shape beside its base case (line 60; the census's part 3, 7278491963) -----------------------


class _SetsT(MFGProblem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.T = 0.6


class _QuietParent(MFGProblem):
    def __init_subclass__(cls, **kwargs):  # does not call super().__init_subclass__()
        pass


class _QuietLabel(_QuietParent):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.label = "mine"


class _QuietT(_QuietParent):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.T = 0.6


class _BuildsOneFirst(MFGProblem):
    def __init__(self, **kwargs):
        self.inner = _plain()
        super().__init__(**kwargs)


class _BuildsAStaleOne(MFGProblem):
    def __init__(self, **kwargs):
        self.inner = _plain(cls=_SetsT)
        super().__init__(**kwargs)


class _HookSetsALabel(MFGProblem):
    """A method MFGProblem.__init__ calls, overridden to set a new public name while it runs (review 3's MF-1)."""

    def _detect_solver_compatibility(self):
        MFGProblem._detect_solver_compatibility(self)
        self.label = "mine"


class _EqualT(MFGProblem):
    def __init__(self, value, **kwargs):
        super().__init__(**kwargs)
        self.T = value


class _KeepsComponents(MFGProblem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.components = kwargs["components"]


class _LabelsIt:
    """A mixin whose constructor sets an attribute of its own after super().__init__()."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.label = "mine"


class _ChangesT:
    """A mixin whose constructor changes T after super().__init__()."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.T = 0.6


class _TBeforeTheBase(MFGProblem):
    def __init__(self, **kwargs):
        self.T = 0.6
        super().__init__(**kwargs)


class _SubA(MFGProblem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.a = 1


class _SubB(MFGProblem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.b = 2


class _Diamond(_SubA, _SubB):
    pass


class _FirstA(MFGProblem):
    def __init__(self, **kwargs):
        self.a = 1
        super().__init__(**kwargs)


class _FirstB(MFGProblem):
    def __init__(self, **kwargs):
        self.b = 2
        super().__init__(**kwargs)


class _DiamondFirst(_FirstA, _FirstB):
    pass


class _Meta(type):
    pass


class _MetaMixin(metaclass=_Meta):
    pass


class _OwnNew(MFGProblem):
    def __new__(cls, *args, **kwargs):
        obj = super().__new__(cls)
        obj.created = True
        return obj


class _ByName(MFGProblem):
    def __init__(self, **kwargs):
        MFGProblem.__init__(self, **kwargs)
        self.label = "mine"


class _BuiltTwice(MFGProblem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        super().__init__(**{**kwargs, "T": 0.6})


SOLVED: list = []


class _SolvesInside(MFGProblem):
    def __init__(self, change_first, keep, **kwargs):
        super().__init__(**kwargs)
        if change_first:
            self.T = 0.6
        SOLVED.append(self)
        result = _solve(self)
        if keep == "attribute":
            self.result = result
        else:
            self.components.parameters["result"] = result


class _Cached(MFGProblem):
    @functools.cached_property
    def spread(self):
        return float(self.T) * 2


class _PrivateSetter(MFGProblem):
    @property
    def label(self):
        return self._label

    @label.setter
    def label(self, value):
        self._label = value


class _ParameterSetter(MFGProblem):
    @property
    def horizon(self):
        return self.T

    @horizon.setter
    def horizon(self, value):
        self.T = value


RAISED: list = []


class _RaisesAfter(MFGProblem):
    def __init__(self, **kwargs):
        RAISED.append(self)
        super().__init__(**kwargs)
        raise RuntimeError("the subclass's constructor fails after the base is built")


class _RaisesInside(MFGProblem):
    def __init__(self, **kwargs):
        RAISED.append(self)
        super().__init__(**{**kwargs, "constraints": [_soft_wall]})


@dataclasses.dataclass(eq=False)
class _DataclassFieldT(MFGProblem):
    T: float = 0.6

    def __post_init__(self):
        super().__init__(geometry=_grid(), components=_components(), Nt=NT, volatility=0.3)


@dataclasses.dataclass(eq=False)
class _DataclassRenamed(MFGProblem):
    """Ruling 4's advice, run as worded: the field renamed, and its value passed to super().__init__()."""

    horizon: float = 0.6

    def __post_init__(self):
        super().__init__(geometry=_grid(), components=_components(), T=self.horizon, Nt=NT, volatility=0.3)


class _PropertyT(MFGProblem):
    @property
    def T(self):
        return self.__dict__.get("_t", 0.3)

    @T.setter
    def T(self, value):
        self.__dict__["_t"] = value


class _ReadOnlyT(MFGProblem):
    @property
    def T(self):
        return 0.3


class _RestoresBySetattr(MFGProblem):
    def __setstate__(self, state):
        for name, value in state.items():
            setattr(self, name, value)


class _KeepsTheBasesState(MFGProblem):
    def __setstate__(self, state):
        super().__setstate__(state)


_DESCRIPTOR = r"\b{holder}\b"


def _dataclass_problem(then):
    @dataclasses.dataclass(eq=False)
    class DataclassProblem(MFGProblem):
        label: str = "mine"

        def __post_init__(self):
            MFGProblem.__init__(self, geometry=_grid(), components=_components(), T=0.3, Nt=NT, volatility=0.3)
            then(self)

    return DataclassProblem()


def _decorated(name, value):
    def decorate(cls):
        inner = cls.__init__

        def init(self, **kwargs):
            inner(self, **kwargs)
            setattr(self, name, value)

        cls.__init__ = init
        return cls

    @decorate
    class Decorated(MFGProblem):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)

    return _plain(cls=Decorated)


def _label_init(self, **kwargs):
    MFGProblem.__init__(self, **kwargs)
    self.label = "mine"


def _set(problem, name, value):
    setattr(problem, name, value)
    return problem


def _via_new():
    problem = MFGProblem.__new__(MFGProblem)
    MFGProblem.__init__(problem, geometry=_grid(), components=_components(), T=0.3, Nt=NT, volatility=0.3)
    return problem


class _Declares(typing.Protocol):
    def label(self) -> str: ...


class _AnABC(abc.ABC):  # noqa: B024
    pass


_T_ADVICE = _PARAMETER_ADVICE["T"]
_COMPONENTS_ADVICE = _PARAMETER_ADVICE["components"]

# Each class shape lines 60 and 70 name, with the outcome line 66 owes: None where the problem builds, and solves at the T
# it holds, else the refusal it raises at its own line: a NotImplementedError's pattern, or an exception class and its
# pattern
SHAPES = {
    "base: MFGProblem": (lambda: _plain(), None),
    "base: a subclass's own attribute after super()": (lambda: _plain(cls=_LabelAfterTheBase), _assigned_after("_LabelAfterTheBase", "label")),
    "base: a subclass's T after super()": (lambda: _plain(cls=_SetsT), _refused_as_a_table_name("_SetsT", "MFGProblem", "T", _T_ADVICE)),
    "A: an __init_subclass__ without super, label": (lambda: _plain(cls=_QuietLabel), _assigned_after("_QuietLabel", "label")),
    "A: an __init_subclass__ without super, T": (lambda: _plain(cls=_QuietT), _refused_as_a_table_name("_QuietT", "MFGProblem", "T", _T_ADVICE)),
    "B: a problem built in another's constructor": (lambda: _plain(cls=_BuildsOneFirst), None),
    "B: a stale one built in another's constructor": (lambda: _plain(cls=_BuildsAStaleOne), _refused_as_a_table_name("_SetsT", "MFGProblem", "T", _T_ADVICE)),
    "D: a pickle": (lambda: pickle.loads(pickle.dumps(_plain())), None),
    "D: a copy": (lambda: copy.copy(_plain()), None),
    "D: a deep copy": (lambda: copy.deepcopy(_plain()), None),
    "D: a pickle, then T": (lambda: _set(pickle.loads(pickle.dumps(_plain())), "T", 0.6), _refused_as_a_table_name("MFGProblem", "MFGProblem", "T", _T_ADVICE)),
    "D: a copy, then T": (lambda: _set(copy.copy(_plain()), "T", 0.6), _refused_as_a_table_name("MFGProblem", "MFGProblem", "T", _T_ADVICE)),
    "D: a deep copy, then T": (lambda: _set(copy.deepcopy(_plain()), "T", 0.6), _refused_as_a_table_name("MFGProblem", "MFGProblem", "T", _T_ADVICE)),
    "E: __new__, MFGProblem.__init__, then T": (lambda: _set(_via_new(), "T", 0.6), _refused_as_a_table_name("MFGProblem", "MFGProblem", "T", _T_ADVICE)),
    "G: T again, an equal np.float64": (lambda: _plain(cls=_EqualT, value=np.float64(0.3)), _refused_as_a_table_name("_EqualT", "MFGProblem", "T", _T_ADVICE)),
    "G: T again, the same float": (lambda: _plain(cls=_EqualT, value=0.3), _refused_as_a_table_name("_EqualT", "MFGProblem", "T", _T_ADVICE)),
    "G: components again, the object passed": (
        lambda: _plain(cls=_KeepsComponents), _refused_as_a_table_name("_KeepsComponents", "MFGProblem", "components", _COMPONENTS_ADVICE)
    ),
    "H: a dataclass field whose name is not a table name": (lambda: _dataclass_problem(lambda self: None), None),
    "H: a dataclass field named T": (
        lambda: _DataclassFieldT(),
        _refused_as_a_table_name(
            "_DataclassFieldT", "MFGProblem", "T",
            "It is a field of the dataclass _DataclassFieldT: rename the field, and pass the value to super().__init__()",
        ),
    ),
    "H: the advice, a renamed field passed to super().__init__()": (lambda: _DataclassRenamed(), None),
    "5: a property T with a setter": (lambda: _plain(cls=_PropertyT), _DESCRIPTOR.format(holder="_PropertyT")),
    "5: a property T without one": (lambda: _plain(cls=_ReadOnlyT), _DESCRIPTOR.format(holder="_ReadOnlyT")),
    "6: a __setstate__ that restores by setattr": (
        lambda: pickle.loads(pickle.dumps(_plain(cls=_RestoresBySetattr))),
        re.escape("_RestoresBySetattr."),
    ),
    "6: a __setstate__ that keeps the base's": (lambda: pickle.loads(pickle.dumps(_plain(cls=_KeepsTheBasesState))), None),
    "H: a dataclass's __post_init__, an attribute of its own": (
        lambda: _dataclass_problem(lambda self: setattr(self, "extra", 1)), _assigned_after("DataclassProblem", "extra")
    ),
    "H: a dataclass's __post_init__, T": (
        lambda: _dataclass_problem(lambda self: setattr(self, "T", 0.6)), _refused_as_a_table_name("DataclassProblem", "MFGProblem", "T", _T_ADVICE)
    ),
    "I: a protocol listed last": (lambda: _plain(cls=type("Last", (MFGProblem, _Declares), {})), None),
    "I: a protocol listed first": (lambda: _plain(cls=type("First", (_Declares, MFGProblem), {})), None),
    "I: an ABC listed first": (lambda: _plain(cls=type("AfterAnABC", (_AnABC, MFGProblem), {})), None),
    "J: a class decorator, label": (lambda: _decorated("label", "mine"), _assigned_after("Decorated", "label")),
    "J: a class decorator, T": (lambda: _decorated("T", 0.6), _refused_as_a_table_name("Decorated", "MFGProblem", "T", _T_ADVICE)),
    "K: a mixin, label": (lambda: _plain(cls=type("WithALabel", (_LabelsIt, MFGProblem), {})), _assigned_after("WithALabel", "label")),
    "K: a mixin, T": (lambda: _plain(cls=type("WithANewT", (_ChangesT, MFGProblem), {})), _refused_as_a_table_name("WithANewT", "MFGProblem", "T", _T_ADVICE)),
    "L: label before super()": (lambda: _plain(cls=_LabelBeforeTheBase), None),
    "MF-1: a hook MFGProblem.__init__ calls sets a new public name": (lambda: _plain(cls=_HookSetsALabel), None),
    "L: T before super()": (
        lambda: _plain(cls=_TBeforeTheBase), _refused_as_a_table_name("_TBeforeTheBase", "MFGProblem", "T", _T_ADVICE)
    ),
    "15: a hook MFGProblem.__init__ calls, writing T": (
        lambda: _plain(cls=_sets_it_in_a_hook("T")), _refused_as_a_table_name("SetsItInAHook", "MFGProblem", "T", _T_ADVICE)
    ),
    "M: a diamond, its own attributes after super()": (lambda: _plain(cls=_Diamond), _assigned_after("_Diamond", "b")),
    "M: a diamond, its own attributes before super()": (lambda: _plain(cls=_DiamondFirst), None),
    "N: a mixin with a metaclass of its own": (lambda: _plain(cls=type("WithAMeta", (_MetaMixin, MFGProblem), {})), None),
    "O: a __new__ that sets an attribute": (lambda: _plain(cls=_OwnNew), None),
    "P: MFGProblem.__init__ by name, then label": (lambda: _plain(cls=_ByName), _assigned_after("_ByName", "label")),
    "R: a solve inside the constructor, its result in the components' parameters": (
        lambda: _plain(cls=_SolvesInside, change_first=False, keep="parameters"),
        (TypeError, r"MFGComponents\.parameters"),
    ),
    "R: a solve inside the constructor, its result kept as an attribute": (
        lambda: _plain(cls=_SolvesInside, change_first=False, keep="attribute"), _assigned_after("_SolvesInside", "result")
    ),
    "S: a functools.cached_property": (lambda: _plain(cls=_Cached), None),
    "T: a property setter that writes a private name": (
        lambda: _set(_plain(cls=_PrivateSetter), "label", "mine"), _assigned_after("_PrivateSetter", "_label")
    ),
    "T: a property setter that writes a parameter's name": (
        lambda: _set(_plain(cls=_ParameterSetter), "horizon", 0.6), _refused_as_a_table_name("_ParameterSetter", "MFGProblem", "T", _T_ADVICE)
    ),
    "V: a class built with type(), label": (
        lambda: _plain(cls=type("Typed", (MFGProblem,), {"__init__": _label_init})), _assigned_after("Typed", "label")
    ),
}  # fmt: skip


@MASS_IS_NOT_THE_SUBJECT
@pytest.mark.parametrize("shape", list(SHAPES))
def test_each_class_shape_is_judged_at_the_assignment(shape):
    """Lines 60 and 70: each class shape the censuses drew (7278491963, part 3; 7280183547), beside its base case, with
    the outcome line 66 owes. A problem that builds holds the T and the time grid it was built with, and solves to what a
    plain problem of that T solves to; a refused assignment raises at its own line, naming its holder and its name
    (R2-B3's re-set cases, G, among them). At 6d7ac116 each shape that changes T after MFGProblem.__init__
    returned solved at the T it had passed, and so did a hook MFGProblem.__init__ calls that changes it. Mutants: the
    owner's check removed; the built mark not read; a property setter's own assignments not judged; the parameters held
    as the caller's dict (#3092)."""
    build, refused = SHAPES[shape]
    if refused is None:
        problem = build()
        assert problem.Nt * problem.dt == pytest.approx(problem.T)
        np.testing.assert_array_equal(np.asarray(_solve(problem).U), np.asarray(_solve(_plain(T=problem.T)).U))
        return
    raised, pattern = refused if isinstance(refused, tuple) else (NotImplementedError, refused)
    with pytest.raises(raised, match=pattern):
        build()


@MASS_IS_NOT_THE_SUBJECT
def test_the_shapes_whose_outcome_is_more_than_a_build():
    """Line 70's shapes whose outcome a build does not show. C: a constructor that raises after MFGProblem.__init__
    returned, or inside it, leaves an object that refuses T. D: a pickle, a copy and a deep copy keep their components
    held (item 14). O: an attribute a __new__ sets is held. Q: MFGProblem.__init__ run a second time is refused at its
    first write, since the first run marked the problem (#3092). R: T changed before a solve inside the constructor is
    refused before the solve runs. S: the cached property reads the T the problem was built with. Mutants: the
    components' mark dropped from a pickle; T judged only after MFGProblem.__init__ returned; a write by MFGProblem's
    constructor accepted on a built problem."""
    RAISED.clear()
    with pytest.raises(RuntimeError, match=r"fails after the base is built"):
        _plain(cls=_RaisesAfter)
    with pytest.raises(
        NotImplementedError, match=_refused_as_a_table_name("_RaisesAfter", "MFGProblem", "T", _T_ADVICE)
    ):
        RAISED[-1].T = 0.6
    with pytest.raises(ValueError, match=re.escape("constraints=")):
        _plain(cls=_RaisesInside)
    with pytest.raises(
        NotImplementedError, match=_refused_as_a_table_name("_RaisesInside", "MFGProblem", "T", _T_ADVICE)
    ):
        RAISED[-1].T = 0.6
    for carried in (pickle.loads(pickle.dumps(_plain())), copy.copy(_plain()), copy.deepcopy(_plain())):
        with pytest.raises(NotImplementedError, match=re.escape("MFGComponents.u_terminal")):
            carried.components.u_terminal = _seven
    assert _plain(cls=_OwnNew).created
    assert (
        _plain(cls=_HookSetsALabel).label == "mine"
    )  # review 3's MF-1: the mark is set as MFGProblem.__init__ returns
    with pytest.raises(NotImplementedError, match=re.escape("_BuiltTwice.")):
        _plain(cls=_BuiltTwice)
    SOLVED.clear()
    with pytest.raises(
        NotImplementedError, match=_refused_as_a_table_name("_SolvesInside", "MFGProblem", "T", _T_ADVICE)
    ):
        _plain(cls=_SolvesInside, change_first=True, keep="parameters")
    assert SOLVED == []
    assert _plain(cls=_Cached).spread == pytest.approx(0.6)


def test_a_problem_pickled_before_stage_2_loads_built():
    """Line 57's pickle sentence, and review 3: a problem pickled before #3018's stage 2 holds neither the built mark
    nor the boundary conditions as built, and its components no mark. `MFGProblem.__setstate__`, which unpickling calls
    on a new instance, sets the three: the loaded problem refuses `T`, a new public name and a field of its
    components, and solves. Mutant: the built mark not set on such a load (`old-pickle-not-built`)."""
    from mfgarchon.core.mfg_problem import _BOUNDARY_CONDITIONS_AS_BUILT

    problem = _plain()
    state = problem.__getstate__()  # carries no mark (#3092)
    del state[_BOUNDARY_CONDITIONS_AS_BUILT]
    state["components"] = copy.copy(problem.components)  # a copy carries no mark, as a pickle written then did not
    loaded = MFGProblem.__new__(MFGProblem)
    loaded.__setstate__(state)
    with pytest.raises(NotImplementedError, match=r"^MFGProblem\.T assigned: MFGProblem\.__init__ writes it"):
        loaded.T = 0.6
    with pytest.raises(NotImplementedError, match=r"^MFGProblem\.label assigned after MFGProblem\.__init__ returned"):
        loaded.label = "mine"
    with pytest.raises(NotImplementedError, match=r"^MFGComponents\.u_terminal assigned on a problem's own components"):
        loaded.components.u_terminal = _seven
    assert _finite(_solve(loaded))


@MASS_IS_NOT_THE_SUBJECT
def test_a_model_and_its_conditions_are_frozen():
    """Line 67, item 9 and the user's ruling of 2026-11-30 (#2745): a field write to a `Model` or a `Conditions` raises
    at its own line. `dataclasses.replace` gives a varied copy, and `with_model` and `with_conditions` build from it a
    problem that solves as one built from it directly; `solve(Nt=)` solves as a problem built with that Nt. At 6d7ac116
    a write after construction was dropped by `solve()` and read by `solve(Nt=20)` (7280183547). Mutants: `Model` not
    frozen; `Conditions` not frozen."""
    from mfgarchon import MFGProblem

    model, conditions = _model(), _conditions()
    for obj, field, value in ((model, "volatility", 0.5), (model, "terminal_coupling", None), (conditions, "T", 2.0)):
        with pytest.raises(dataclasses.FrozenInstanceError, match=re.escape(f"'{field}'")):
            setattr(obj, field, value)
    problem = _in_the_model_form_plain(model=model, conditions=conditions)
    louder, longer = dataclasses.replace(model, volatility=0.5), dataclasses.replace(conditions, T=0.6)
    for varied, direct in (
        (problem.with_model(louder), _in_the_model_form_plain(model=louder, conditions=conditions)),
        (problem.with_conditions(longer), _in_the_model_form_plain(model=model, conditions=longer)),
    ):
        np.testing.assert_array_equal(np.asarray(_solve(varied).U), np.asarray(_solve(direct).U))
    finer = MFGProblem(model=model, domain=_grid(), conditions=conditions, Nt=2 * NT)
    np.testing.assert_array_equal(np.asarray(_solve(problem, Nt=2 * NT).U), np.asarray(_solve(finer).U))


# ---- line 49: a problem's own is decided against MFGProblem -----------------------------------------------------------


class _Describes:
    """A mixin that defines no input."""

    def describe(self):
        return "mine"


class _GivesH:
    """A mixin that defines an input."""

    def H(self, *args, **kwargs):
        return 0.0


@pytest.mark.parametrize("first", ["LoggingMixin", "MFGProblemProtocol", "CartesianGridMFGProtocol"])
def test_a_library_class_listed_before_mfgproblem_leaves_the_problem_its_inputs(first):
    """An input is compared with MFGProblem's. A class that lists before MFGProblem one of these three, a library
    mixin or Protocol that defines none of the names a route asks about, and that defines nothing of its own, holds no
    input of its own: `problem.solve()` solves as MFGProblem's does, and `HJBFDMSolver` builds. At 3b7b74a3 every
    route refused every input as its own. A library base listed first that defines such a name gives it to the
    problem, refused as its own (#3030). Beside it, a subclass's own `H` is still refused."""
    from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
    from mfgarchon.core import base_problem
    from mfgarchon.utils.mfg_logging import decorators

    base = getattr(base_problem, first, None) or getattr(decorators, first)
    listed = _plain(cls=type("Listed", (base, MFGProblem), {}))
    np.testing.assert_array_equal(np.asarray(_solve(listed).U), np.asarray(_solve(_plain()).U))
    HJBFDMSolver(listed)
    with pytest.raises(NotImplementedError, match=re.escape("Own_H")):
        _solve(_plain(cls=_overriding("H")))


def test_a_mixin_is_compared_with_mfgproblem():
    """A mixin that defines no input leaves the problem solving, and one that defines `H` makes it the problem's own,
    refused. Base case: MFGProblem itself solves."""
    from mfgarchon import MFGProblem

    assert _finite(_solve(_plain()))
    assert _finite(_solve(_plain(cls=type("WithDescribes", (_Describes, MFGProblem), {}))))
    with pytest.raises(NotImplementedError, match=re.escape("WithGivesH")):
        _solve(_plain(cls=type("WithGivesH", (_GivesH, MFGProblem), {})))


# ---- the allowance: a late components.boundary_conditions (the approver's ruling of 2026-11-30 on line 51) -------------


def _mesh():
    from mfgarchon.geometry.meshes import Mesh1D

    mesh = Mesh1D(bounds=(0.0, 1.0), num_elements=10)
    mesh.generate_mesh()
    return mesh


_CLOUD = np.linspace(0.0, 1.0, 21)[:, None]


def _on_a_domain_that_holds_none(domain, cls=None):
    """The model/domain/conditions form on a domain built without boundary conditions, which #2684 gives no input."""
    return _in_the_model_form_plain(cls=cls, domain=domain, conditions=_conditions(m_initial=_bump, u_terminal=_away))


def _bump(x):
    return np.exp(-10 * (np.asarray(x[0]) - 0.3) ** 2)


def _away(x):
    return (np.asarray(x[0]) - 0.7) ** 2


def _fem_pair(problem):
    from mfgarchon.alg.numerical.fem.fp_fem_solver import FPFEMSolver
    from mfgarchon.alg.numerical.fem.hjb_fem_solver import HJBFEMSolver

    return HJBFEMSolver(problem), FPFEMSolver(problem)


def _nodes(problem):
    return np.asarray(problem.geometry.mesh_data.vertices)[:, 0]


def _hjb_fem(problem):
    x = _nodes(problem)
    terminal = (x - 0.7) ** 2
    return _fem_pair(problem)[0].solve_hjb_system(
        M_density=np.ones((NT + 1, x.size)), U_terminal=terminal, U_coupling_prev=np.tile(terminal, (NT + 1, 1)),
        use_newton=False,
    )  # fmt: skip


def _fp_fem(problem):
    x = _nodes(problem)
    return _fem_pair(problem)[1].solve_fp_system(np.exp(-10 * (x - 0.3) ** 2), np.zeros((NT + 1, x.size)))


def _coupler(problem):
    from mfgarchon.alg.numerical.coupling import FixedPointIterator

    return FixedPointIterator(problem, *_fem_pair(problem)).solve(max_iterations=2, verbose=False).U


def _fp_meshless(problem):
    from mfgarchon.alg.numerical.meshless_galerkin.fp_solver import MeshlessGalerkinFPSolver

    return MeshlessGalerkinFPSolver(problem, _CLOUD, delta=0.3).solve_fp_system(
        np.exp(-10 * (_CLOUD[:, 0] - 0.3) ** 2), np.zeros((NT + 1, 21))
    )


def _cloud():
    from mfgarchon.geometry import PointCloudGeometry

    return PointCloudGeometry(_CLOUD.copy())


# One route of each family that reads the problem's boundary conditions, on a domain that holds none
READING_A_LATE_BOUNDARY_CONDITION = {
    "problem.solve()": (_mesh, lambda q: _solve(q).U),
    "FixedPointIterator(HJBFEMSolver, FPFEMSolver)": (_mesh, _coupler),
    "HJBFEMSolver.solve_hjb_system": (_mesh, _hjb_fem),
    "FPFEMSolver.solve_fp_system": (_mesh, _fp_fem),
    "MeshlessGalerkinFPSolver.solve_fp_system, on a point cloud": (_cloud, _fp_meshless),
}


@MASS_IS_NOT_THE_SUBJECT
@pytest.mark.parametrize("route", list(READING_A_LATE_BOUNDARY_CONDITION))
def test_a_late_boundary_condition_is_read_by_one_route_of_each_family(route):
    """The allowance's reading half: on a domain that holds no boundary conditions, a `components.boundary_conditions`
    set after construction is not refused by a route that reads it, and moves its solve, so it is read: a Dirichlet value
    of 0.5 against no flux. Mutant: the allowance removed, so each route refuses it."""
    from mfgarchon.geometry.boundary import dirichlet_bc, no_flux_bc

    domain, run = READING_A_LATE_BOUNDARY_CONDITION[route]
    solved = {}
    for name, bc in (("no flux", no_flux_bc(dimension=1)), ("dirichlet", dirichlet_bc(dimension=1, value=0.5))):
        problem = _on_a_domain_that_holds_none(domain())
        problem.components.boundary_conditions = bc
        solved[name] = np.asarray(run(problem))
    assert np.all(np.isfinite(solved["no flux"]))
    assert np.all(np.isfinite(solved["dirichlet"]))
    assert not np.allclose(solved["no flux"], solved["dirichlet"])


# The routes #3018's census found do not read a problem's components.boundary_conditions (7270339907, part C)
NETWORK_SOLVERS = (
    "mfgarchon.alg.numerical.network_solvers.fp_network.FPNetworkSolver",
    "mfgarchon.alg.numerical.network_solvers.hjb_network.NetworkHJBSolver",
    "mfgarchon.alg.numerical.network_solvers.hjb_network.NetworkPolicyIterationHJBSolver",
)


def test_the_routes_that_refuse_a_late_boundary_condition_are_the_census_s():
    """The allowance's refusing set is the census's part C, the three network solvers, each a class that resolves, so an
    allowance that covers nothing, or a solver dropped from it, fails here. Mutant: a network solver dropped from
    `NOT_READING_A_LATE_BOUNDARY_CONDITION`."""

    from mfgarchon.core.route_inputs import NOT_READING_A_LATE_BOUNDARY_CONDITION

    assert frozenset(NETWORK_SOLVERS) == NOT_READING_A_LATE_BOUNDARY_CONDITION
    for path in NETWORK_SOLVERS:
        module, _, name = path.rpartition(".")
        assert isinstance(getattr(importlib.import_module(module), name), type)


@pytest.mark.parametrize("path", NETWORK_SOLVERS)
def test_a_late_boundary_condition_is_refused_by_each_route_that_does_not_read_it(path):
    """The allowance's refusing half, each of its routes run: a network solver refuses a `components.boundary_conditions`
    set after construction by name. Mutant: a network solver dropped from `NOT_READING_A_LATE_BOUNDARY_CONDITION`."""

    pytest.importorskip("igraph")
    from mfgarchon.core.mfg_components import MFGComponents
    from mfgarchon.extensions.topology import NetworkHamiltonian
    from mfgarchon.geometry.boundary import no_flux_bc
    from mfgarchon.geometry.graph.network_geometry import GridNetwork

    module, _, name = path.rpartition(".")
    solver = getattr(importlib.import_module(module), name)
    components = MFGComponents(hamiltonian=NetworkHamiltonian(), m_initial=lambda x: 1 / 9, u_terminal=_zero)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = _plain(geometry=GridNetwork(width=3, height=3), components=components)
        problem.components.boundary_conditions = no_flux_bc(dimension=1)
        with pytest.raises(
            NotImplementedError,
            match=re.escape("components.boundary_conditions"),
        ):
            solver(problem)


@MASS_IS_NOT_THE_SUBJECT
def test_a_late_boundary_condition_is_refused_by_a_rebuild():
    """The allowance's refusing half for a rebuild: `with_model`, `with_domain`, `with_conditions` and `solve(Nt=)`
    build an MFGProblem from what the constructor was given, which drops it, so each refuses it by name. Mutant: the
    late boundary conditions left out of what a rebuild refuses."""
    from mfgarchon.geometry.boundary import no_flux_bc

    problem = _on_a_domain_that_holds_none(_mesh())
    problem.components.boundary_conditions = no_flux_bc(dimension=1)
    for method, call in (
        ("with_conditions()", lambda: problem.with_conditions(_conditions())),
        ("with_model()", lambda: problem.with_model(_model())),
        ("with_domain()", lambda: problem.with_domain(problem.geometry)),
        ("solve(Nt=)", lambda: _solve(problem, Nt=2 * NT)),
    ):
        with pytest.raises(NotImplementedError, match=re.escape(method)):
            call()
