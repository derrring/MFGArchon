"""What a built problem holds has one owner: the build's walk (#3092 stage 1b).

The build walks from the problem (`mfgarchon.core.build_walk`): it replaces each array it meets by a read-only copy and
marks each library object it meets, so a later write to either is refused. This file checks that walk against an
enumeration that does not share its edges. From each problem it follows `gc.get_referents`, dict keys included, and
stops only at the five stops of plan v4's R1 (#3092 comment 7803526562):

1. a module, a class, a module's namespace and the logging objects;
2. a callable the library did not compose (`_defined_by_the_library`);
3. an object of a class the library does not define, unless it is a container, a closure cell, a callable stop 2 lets
   through, or a `scipy.sparse` matrix, whose arrays it checks;
4. an enum member reached as a dict key;
5. the keys and values of a listed cache.

It fails on a writeable array, on a sparse matrix with a writeable array, and on a library object the build's walk did
not visit. An edge the walk lacks shows up as one of those. The positive control is a run, not a test: with each of
the walk's nine edge kinds removed in turn, the case below that reaches something only through that kind turns red.

The problems walked are:
- the member cases, which together hold every member class of plan v3 §5 (`MEMBERS`, checked below). Each builds two
  problems from one set of inputs and solves both on one route. A build that wrote on an object the first problem
  holds would be refused, so the second problem solves the same game;
- one problem per geometry family;
- the nine edge cases;
- a deep copy and a pickled copy of a problem, which a load marks by the same walk.

The last three tests are refusals plan v5 (option A) adds: an in-place change to a list, dict or set a held object
holds; a build that would hold an object it cannot make refuse writes; and a write to a held point cloud."""

from __future__ import annotations

import collections
import contextlib
import copy
import copyreg
import enum
import functools
import gc
import pickle
import types
import warnings

import pytest

import numpy as np
import scipy.sparse as sp

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core import hamiltonian as hm
from mfgarchon.core import mfg_problem as mfg_problem_module
from mfgarchon.core.build_walk import defines_a_library_class, is_a_stop, listed_caches, visited_by_the_build
from mfgarchon.core.coupling_costs import InteractionCost, PotentialCost
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, no_flux_bc
from mfgarchon.operators.interaction.energy_functionals import potential_reader
from mfgarchon.operators.interaction.kernels import GaussianKernel
from mfgarchon.types.callable_protocols import _defined_by_the_library

N, NT = 21, 5
X = np.linspace(0.0, 1.0, N)

#: Plan v3 §5's member classes
MEMBERS = frozenset(
    {
        "QuadraticControlCost",
        "L1ControlCost",
        "BoundedControlCost",
        "_MoreauYosidaControlCost",
        "CongestionHamiltonian",
        "NetworkHamiltonian",
        "_FrozenNoiseHamiltonian",
        "PotentialCost",
        "InteractionCost",
        "CombinedCost",
        "PotentialEnergy",
        "QuadraticInteractionEnergy",
        "CombinedEnergy",
        "ConvolutionCouplingOperator",
        "GaussianKernel",
        "OrnsteinUhlenbeckProcess",
        "BoundCallable",
        "MFGProblem",
        "StochasticMFGProblem",
        "MFGComponents",
        "_ComponentsBuiltFromAModel",
        "SeparableHamiltonian",
        "QuadraticMFGHamiltonian",
        "DualHamiltonian",
        "SeparableLagrangian",
        "DualLagrangian",
    }
)

_ENTERED = (list, tuple, dict, set, frozenset, types.MappingProxyType, types.CellType)
_CALLABLES = (types.FunctionType, types.MethodType, functools.partial)


def _referents(obj):
    """(label, referent, whether it is a dict key) for each object `gc.get_referents` finds from ``obj``. A dict gives its
    keys and values. A library object gives its attributes and slots less its listed caches' (stop 5): its ``__dict__``
    is read first, so that it is one referent, whose items are labelled."""
    if isinstance(obj, dict):
        return [pair for k, v in obj.items() for pair in ((f"{{{k!r}}}", k, True), (f"[{k!r}]", v, False))]
    if not defines_a_library_class(obj):
        return [(f"<{type(r).__name__}>", r, False) for r in gc.get_referents(obj)]
    own = object.__getattribute__(obj, "__dict__") if type(obj).__dictoffset__ else None
    caches = listed_caches(type(obj))
    cached = []  # a listed cache held in a slot, which the referents give by value
    for name in caches - set(own or ()):
        with contextlib.suppress(AttributeError):  # an unset slot
            cached.append(object.__getattribute__(obj, name))
    out = []
    for r in gc.get_referents(obj):
        if r is own:
            out += [(f".{k}", v, False) for k, v in own.items() if k not in caches]
        elif any(r is c for c in cached):
            cached = [c for c in cached if c is not r]
        else:
            out.append((f"<{type(r).__name__}>", r, False))
    return out


def _what_the_build_left(problem):
    """The writeable arrays, sparse matrices with a writeable array, and unvisited library objects that the enumeration
    reaches from ``problem``, each by its path; the names of the library classes it reached; and every object it
    reached, by id."""
    visited = visited_by_the_build(problem)
    left, reached, seen = [], set(), {}
    stack = [(problem, "P", False)]
    while stack:
        obj, path, as_key = stack.pop()
        if id(obj) in seen:
            continue
        seen[id(obj)] = obj
        if isinstance(obj, np.ndarray):
            if obj.flags.writeable:
                left.append(f"{path}: a writeable array")
            continue
        if sp.issparse(obj):
            for name in ("data", "indices", "indptr"):
                array = getattr(obj, name, None)
                if isinstance(array, np.ndarray) and array.flags.writeable:
                    left.append(f"{path}.{name}: a sparse matrix's writeable array")
            continue
        if as_key and isinstance(obj, enum.Enum):
            continue  # stop 4
        if defines_a_library_class(obj):
            reached.add(type(obj).__name__)
            if id(obj) not in visited:
                left.append(f"{path}: a {type(obj).__qualname__} the build did not visit")
        if is_a_stop(obj):
            continue  # stop 1; an enum member reached otherwise is checked above and not entered
        if isinstance(obj, _CALLABLES):
            if not _defined_by_the_library(obj):
                continue  # stop 2
        elif not (defines_a_library_class(obj) or isinstance(obj, _ENTERED)):
            continue  # stop 3
        for label, referent, as_key in _referents(obj):
            stack.append((referent, path + label, as_key))
    return left, reached, seen


def _held_alone(problem):
    """Fail on whatever the enumeration finds that the build left; return the library classes it reached."""
    left, reached, _seen = _what_the_build_left(problem)
    assert not left, "\n".join(left)
    return reached


# ---- the problems


def _grid(**kw):
    return TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[N], boundary_conditions=no_flux_bc(dimension=1), **kw)


def _m0(x):
    return 1.0 + 0.0 * np.asarray(x[0], dtype=float)


def _ut(x):
    return 2.0 * (np.asarray(x[0], dtype=float) - 0.5) ** 2


def _components(hamiltonian=None, **kw):
    """The inputs of a components-form problem."""
    held = {"hamiltonian": hamiltonian} if hamiltonian is not None else {}
    components = MFGComponents(**held, **kw, m_initial=_m0, u_terminal=_ut)
    return {"geometry": _grid(), "T": 0.5, "Nt": NT, "volatility": 0.3, "components": components}


def _model(**model):
    """The inputs of a model/domain/conditions problem."""
    return {
        "model": Model(volatility=0.3, **model),
        "domain": _grid(),
        "conditions": Conditions(m_initial=_m0, u_terminal=_ut, T=0.5),
        "Nt": NT,
    }


def _hjb(problem):
    m = np.ones((problem.Nt + 1, N))
    return HJBFDMSolver(problem).solve_hjb_system(m, _ut((X,)), np.zeros_like(m))


def _picard(problem):
    return problem.solve(max_iterations=2, tolerance=1e-6, verbose=False).U


def _h_at_a_point(problem):
    """A numerical Legendre step reads one point (stage 1a), and every grid route hands a batch, so its route is the
    problem's H at one point."""
    return problem.hamiltonian_class(t=0.0, x=(0.5,), p=np.array([0.7]), m=1.0)


class _QuadraticL(hm.LagrangianBase):
    """L(a) = a^2 / 2 on (-2, 2), declared convex: the build derives its Hamiltonian by the Legendre step."""

    convex_in_alpha = True

    def __call__(self, t, x, alpha, m):
        return 0.5 * float(np.sum(np.asarray(alpha, dtype=float) ** 2))

    def control_bounds(self):
        return (-2.0, 2.0)


def _quadratic():
    return hm.QuadraticControlCost(control_cost=1.0)


#: name -> (the inputs, built once; the route; the member classes its problems must hold)
CASES = {
    "model form with a coupling and a terminal coupling": (
        lambda: _model(
            hamiltonian=hm.SeparableHamiltonian(_quadratic()),
            coupling_cost=PotentialCost(lambda x: 0.1 * np.asarray(x[0], dtype=float)),
            terminal_coupling=InteractionCost(GaussianKernel(amplitude=1.0, length_scale=0.2))
            + PotentialCost(lambda x: 0.2 * np.asarray(x[0], dtype=float)),
        ),
        _picard,
        {
            "MFGProblem",
            "_ComponentsBuiltFromAModel",
            "SeparableHamiltonian",
            "SeparableLagrangian",
            "QuadraticControlCost",
            "PotentialCost",
            "InteractionCost",
            "CombinedCost",
            "PotentialEnergy",
            "QuadraticInteractionEnergy",
            "CombinedEnergy",
            "ConvolutionCouplingOperator",
            "GaussianKernel",
            "BoundCallable",
        },
    ),
    "L1": (
        lambda: _components(hm.SeparableHamiltonian(hm.L1ControlCost(control_cost=1.0))),
        _hjb,
        {"MFGComponents", "L1ControlCost"},
    ),
    "bounded": (
        lambda: _components(hm.SeparableHamiltonian(hm.BoundedControlCost(control_cost=1.0, max_control=10.0))),
        _hjb,
        {"BoundedControlCost"},
    ),
    "Moreau-Yosida": (
        lambda: _components(
            hm.SeparableHamiltonian(hm._MoreauYosidaControlCost(hm.L1ControlCost(control_cost=1.0), 0.2))
        ),
        _hjb,
        {"_MoreauYosidaControlCost"},
    ),
    "congestion": (
        lambda: _components(hm.CongestionHamiltonian(_quadratic(), congestion_factor=lambda m: 1.0 + 0.1 * m)),
        _hjb,
        {"CongestionHamiltonian"},
    ),
    "quadratic MFG": (
        lambda: _components(hm.QuadraticMFGHamiltonian(coupling_coefficient=1.0)),
        _hjb,
        {"QuadraticMFGHamiltonian"},
    ),
    "a declared convex Lagrangian": (lambda: _components(lagrangian=_QuadraticL()), _h_at_a_point, {"DualHamiltonian"}),
    "a dual Lagrangian": (
        lambda: _components(lagrangian=hm.DualLagrangian(hm.SeparableHamiltonian(_quadratic()), p_bounds=(-5.0, 5.0))),
        _h_at_a_point,
        {"DualLagrangian"},
    ),
}


def _network_inputs():
    from mfgarchon.extensions.topology import NetworkHamiltonian
    from mfgarchon.geometry.graph.network_geometry import GridNetwork

    network = GridNetwork(width=3, height=2)
    n = network.num_nodes
    return {
        "model": Model(hamiltonian=NetworkHamiltonian(), volatility=0.0),
        "domain": network,
        "conditions": Conditions(m_initial=lambda x: 1.0 / n, u_terminal=lambda x: 0.0, T=0.3),
        "Nt": 4,
    }


def _network_hjb(problem):
    from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver

    n = problem.geometry.num_nodes
    m = np.full((problem.Nt + 1, n), 1.0 / n)
    return NetworkHJBSolver(problem).solve_hjb_system(M_density=m, U_terminal=np.zeros(n), volatility=0.2)


CASES["network"] = (_network_inputs, _network_hjb, {"NetworkHamiltonian"})


def _two_problems(inputs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MFGProblem(**inputs), MFGProblem(**inputs)


@pytest.mark.parametrize("case", list(CASES))
def test_two_problems_built_from_one_set_of_inputs_each_hold_alone_what_they_hold_and_solve_alike(case):
    """Each problem holds, read-only and visited, all the enumeration reaches; the second build writes nothing on what
    the first holds, so both solve to the same values. Mutants: an edge kind removed from the walk (the positive control's
    runs); a build that writes on a held input, which the second build then refuses."""
    make, route, members = CASES[case]
    first, second = _two_problems(make())
    for problem in (first, second):
        reached = _held_alone(problem)
        assert members <= reached, f"{case}: {sorted(members - reached)} not held"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_array_equal(route(first), route(second))


def _stochastic_inputs():
    from mfgarchon.core.stochastic.noise_processes import OrnsteinUhlenbeckProcess

    def conditional_hamiltonian(x, p, m, theta):
        return 0.5 * np.sum(np.asarray(p) ** 2, axis=-1) + theta * m

    return {
        "geometry": _grid(),
        "T": 0.3,
        "Nt": NT,
        "volatility": 0.3,
        "components": MFGComponents(hamiltonian=hm.SeparableHamiltonian(_quadratic()), m_initial=_m0, u_terminal=_ut),
        "noise_process": OrnsteinUhlenbeckProcess(kappa=1.0, mu=0.0, sigma=0.5),
        "conditional_hamiltonian": conditional_hamiltonian,
    }


def test_two_stochastic_problems_built_from_one_noise_process_hold_alone_and_solve_alike(monkeypatch):
    """N1 of plan v4: two `StochasticMFGProblem`s built from one `OrnsteinUhlenbeckProcess`, both solved by
    `CommonNoiseMFGSolver`. The process holds three floats and draws from the solver's seed, so the two solves share no
    state of their own and agree. Each conditional problem the solves build is walked too: it holds the
    `_FrozenNoiseHamiltonian`. Mutant: a write `StochasticMFGProblem.__init__` makes on the process, which the second
    build refuses."""
    from mfgarchon.alg.numerical.stochastic import CommonNoiseMFGSolver
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    built = []
    hold = mfg_problem_module.hold_what_it_holds

    def recorded(problem):
        hold(problem)
        built.append(problem)

    inputs = _stochastic_inputs()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first, second = StochasticMFGProblem(**inputs), StochasticMFGProblem(**inputs)
    assert first.noise_process is inputs["noise_process"] is second.noise_process
    for problem in (first, second):
        assert {"StochasticMFGProblem", "OrnsteinUhlenbeckProcess"} <= _held_alone(problem)
    monkeypatch.setattr(mfg_problem_module, "hold_what_it_holds", recorded)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solved = [CommonNoiseMFGSolver(p, num_noise_samples=2, parallel=False, seed=1).solve() for p in (first, second)]
    np.testing.assert_array_equal(solved[0].u_mean, solved[1].u_mean)
    reached = set().union(*(_held_alone(problem) for problem in built))
    assert "_FrozenNoiseHamiltonian" in reached, sorted(reached)


def test_the_cases_hold_every_member_class():
    """Plan v3 §5: a member class no case holds would leave its walk unchecked. Mutant: a case dropped."""
    named = set().union(*(members for _make, _route, members in CASES.values()))
    named |= {"StochasticMFGProblem", "OrnsteinUhlenbeckProcess", "_FrozenNoiseHamiltonian"}
    assert named == MEMBERS, sorted(named ^ MEMBERS)


# ---- one problem per geometry family


def _mesh1d():
    from mfgarchon.geometry.meshes.mesh_1d import Mesh1D

    mesh = Mesh1D(bounds=(0.0, 1.0), num_elements=16)
    mesh.generate_mesh()
    return mesh


def _mesh2d():
    skfem = pytest.importorskip("skfem")
    from mfgarchon.alg.numerical.fem.mesh_adapter import skfem_to_meshdata
    from mfgarchon.geometry.meshes.mesh_2d import Mesh2D

    mesh = Mesh2D(domain_type="rectangle", bounds=(0.0, 1.0, 0.0, 1.0))
    mesh.mesh_data = skfem_to_meshdata(skfem.MeshTri.init_tensor(np.linspace(0, 1, 5), np.linspace(0, 1, 5)))
    return mesh


def _hyperrectangle():
    from mfgarchon.geometry.implicit.hyperrectangle import Hyperrectangle

    return Hyperrectangle(bounds=np.array([[0.0, 1.0], [0.0, 1.0]]))


@pytest.mark.parametrize("family", [_mesh1d, _mesh2d, _hyperrectangle], ids=["Mesh1D", "Mesh2D", "Hyperrectangle"])
def test_a_problem_on_each_geometry_family_holds_alone_what_it_holds(family):
    """`TensorProductGrid` and `GridNetwork` are the cases' geometries. Mutant: an edge kind removed from the walk."""
    geometry = family()
    dimension = geometry.dimension
    components = MFGComponents(
        hamiltonian=hm.SeparableHamiltonian(_quadratic()),
        m_initial=lambda x: 1.0 + 0.0 * np.asarray(x[0], dtype=float),
        u_terminal=lambda x: 0.0 * np.asarray(x[0], dtype=float),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = MFGProblem(geometry=geometry, T=0.5, Nt=NT, volatility=0.3, components=components)
    assert type(geometry).__name__ in _held_alone(problem), dimension


@pytest.mark.parametrize("change", ["set_mesh_parameters", "an assignment"])
def test_a_mesh_changed_after_it_was_generated_is_built_on_its_new_parameters(change):
    """A mesh no problem holds is generated at the build from its parameters, so 40 elements set after an earlier
    ``generate_mesh()`` give the problem 41 points. Mutant: the build reads any mesh data the mesh holds (#3109 review
    1, B2), which builds on the 11 points of the earlier mesh with no error."""
    from mfgarchon.geometry.meshes.mesh_1d import Mesh1D

    mesh = Mesh1D(bounds=(0.0, 1.0), num_elements=10)
    mesh.generate_mesh()
    if change == "set_mesh_parameters":
        mesh.set_mesh_parameters(num_elements=40)
    else:
        mesh.num_elements = 40
    components = MFGComponents(hamiltonian=hm.SeparableHamiltonian(_quadratic()), m_initial=_m0, u_terminal=_ut)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = MFGProblem(geometry=mesh, T=0.5, Nt=NT, volatility=0.3, components=components)
    assert problem.num_spatial_points == 41


# ---- the edge cases: each reaches a library object or an array only through one kind of edge


def _zero(t, x):
    return 0.0


def _v(x):
    return 0.0 * np.asarray(x[0], dtype=float)


def _planted(name, plant, potential=_zero, **problem_kw):
    """A problem whose Hamiltonian carries ``plant`` under ``name``, an attribute nothing reads."""
    hamiltonian = hm.SeparableHamiltonian(
        hm.BoundedControlCost(control_cost=1.0, max_control=10.0), potential=potential
    )
    object.__setattr__(hamiltonian, name, plant)  # past the refusal a constructed library object makes
    inputs = _components(hamiltonian)
    inputs.update(problem_kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MFGProblem(**inputs)


def _with_attribute():
    held = hm.L1ControlCost(control_cost=1.0)
    return _planted("edge_attribute", held), held


def _through_a_container_item():
    grid = _grid()
    grid.mark_region("left", predicate=lambda x: np.asarray(x[0], dtype=float) < 0.3)
    inputs = _components(hm.SeparableHamiltonian(_quadratic()))
    inputs["geometry"] = grid
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = MFGProblem(**inputs)
    return problem, problem.geometry._regions["left"]


def _through_a_closure_cell():
    read = potential_reader(_v, owner="an edge case")
    (bound,) = [cell.cell_contents for cell in read.__closure__ if type(cell.cell_contents).__name__ == "BoundCallable"]
    return _planted("edge_cell", read), bound


def _through_a_function_attribute():
    read = potential_reader(_v, owner="an edge case")
    held = hm.L1ControlCost(control_cost=1.0)
    read.edge_attribute = held
    return _planted("edge_function_attribute", read), held


def _through_a_positional_default():
    read = potential_reader(_v, owner="an edge case")
    held = hm.L1ControlCost(control_cost=1.0)
    read.__defaults__ = (held,)
    return _planted("edge_positional_default", read), held


def _through_a_keyword_default():
    read = potential_reader(_v, owner="an edge case")
    held = hm.L1ControlCost(control_cost=1.0)
    read.__kwdefaults__ = {"edge": held}
    return _planted("edge_keyword_default", read), held


def _through_a_partial():
    held = hm.BoundedControlCost(control_cost=1.0, max_control=3.0)
    return _planted("edge_partial", functools.partial(hm._check_minimiser, held)), held


def _through_a_bound_method():
    held = hm._MoreauYosidaControlCost(hm.L1ControlCost(control_cost=1.0), 0.2)
    return _planted("edge_bound_method", held.evaluate), held


def _through_a_sparse_matrix():
    problem = MFGProblem(**_network_inputs())
    return problem, problem.geometry.network_data.adjacency_matrix


EDGES = {
    "attribute": _with_attribute,
    "container item": _through_a_container_item,
    "closure cell": _through_a_closure_cell,
    "function attribute": _through_a_function_attribute,
    "positional default": _through_a_positional_default,
    "keyword default": _through_a_keyword_default,
    "partial argument": _through_a_partial,
    "bound method": _through_a_bound_method,
    "sparse matrix": _through_a_sparse_matrix,
}


@pytest.mark.parametrize("edge", list(EDGES))
def test_what_a_problem_reaches_through_each_kind_of_edge_is_held(edge):
    """The positive control's problems: each reaches ``held`` through one kind of edge, so with that kind removed from
    the walk this test turns red. Here the walk has every kind: the enumeration reaches ``held``, which the build
    visited, or holds read-only."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem, held = EDGES[edge]()
    left, _reached, seen = _what_the_build_left(problem)
    assert not left, "\n".join(left)
    assert id(held) in seen, f"{edge}: the enumeration does not reach the {type(held).__name__}"
    if isinstance(held, np.ndarray):
        assert not held.flags.writeable, edge
    elif sp.issparse(held):
        assert not any(getattr(held, name).flags.writeable for name in ("data", "indices", "indptr")), edge
    else:
        assert id(held) in visited_by_the_build(problem), edge


def test_a_problems_two_unvisited_controls_turn_the_check_red():
    """The check's own control: a library object planted on a held object after the build, which the build never saw,
    and a writeable array planted beside it, are both reported, by their paths. Mutant: the enumeration does not reach
    them."""
    problem = MFGProblem(**_components(hm.SeparableHamiltonian(_quadratic())))
    hamiltonian = problem.components.hamiltonian
    object.__setattr__(hamiltonian, "unseen", hm.L1ControlCost(control_cost=1.0))
    object.__setattr__(hamiltonian, "unseen_array", np.zeros(3))
    left, _reached, _seen = _what_the_build_left(problem)
    assert any(".unseen: a L1ControlCost the build did not visit" in line for line in left), left
    assert any(".unseen_array: a writeable array" in line for line in left), left


# ---- the four functions the library composes and a problem holds (plan v3, kind 2)


def _walled():
    hamiltonian = hm.SeparableHamiltonian(_quadratic(), potential=lambda t, x: 0.1 * np.asarray(x[0], dtype=float))
    return MFGProblem(
        **_model(hamiltonian=hamiltonian), state_penalty=lambda x: 5.0 * np.asarray(x[0], dtype=float) ** 2
    )


def _coupled():
    cost = PotentialCost(lambda x: 0.1 * np.asarray(x[0], dtype=float))
    return MFGProblem(**_model(hamiltonian=hm.SeparableHamiltonian(_quadratic()), coupling_cost=cost))


def _lions_sourced():
    """The energy is bound on a problem that does not hold it, so only the sourced problem's build marks it."""
    from mfgarchon.alg.numerical.coupling.lions_correction import create_lions_source

    other = MFGProblem(**_components(hm.SeparableHamiltonian(_quadratic())))
    energy = PotentialCost(lambda x: 0.1 * np.asarray(x[0], dtype=float)).bind(other)
    return MFGProblem(**_components(hm.SeparableHamiltonian(_quadratic())), source_term_hjb=create_lions_source(energy))


def _diffused():
    inputs = _components(hm.SeparableHamiltonian(_quadratic()))
    del inputs["volatility"]
    return MFGProblem(**inputs, diffusion=lambda t, x, m: 0.05 + 0.0 * np.asarray(x[0], dtype=float))


#: case -> (the problem, the composed function's name, the library classes its cells, attributes and defaults hold)
COMPOSED = {
    "a walled Hamiltonian's potential": (_walled, "composed_potential", ["BoundCallable", "BoundCallable"]),
    "a potential energy's reader": (_coupled, "read", ["BoundCallable"]),
    "a Lions source": (_lions_sourced, "source_term_hjb_analytic", ["PotentialEnergy", "PotentialEnergy"]),
    "a volatility from a callable diffusion": (_diffused, "vola_value", ["BoundCallable"]),
}


def _a_name_it_holds(value):
    """An attribute ``value`` holds, in its ``__dict__`` or a slot, other than the mark."""
    names = [*getattr(value, "__dict__", {}), *copyreg._slotnames(type(value))]
    return next(name for name in names if name != "_writes_refused")


def _what_it_holds(fn):
    cells = []
    for cell in fn.__closure__ or ():
        with contextlib.suppress(ValueError):  # an empty cell
            cells.append(cell.cell_contents)
    return [*cells, *vars(fn).values(), *(fn.__defaults__ or ()), *(fn.__kwdefaults__ or {}).values()]


@pytest.mark.parametrize("case", list(COMPOSED))
def test_a_problem_refuses_a_write_to_what_a_function_the_library_composed_holds(case):
    """Plan v3, kind 2: a function the library composes is held, so the build follows its cells, attributes and
    defaults, and marks the library objects there. Each refuses a write and a delete, by its class and the name. A
    delete let through would leave a read of a name its class also defines to the class's value, with no error, such
    as a Dirichlet segment's ``value`` read as 0.0. Mutants: the walk without closure cells (the potential, the
    reader), without keyword defaults (the volatility); the Lions source holds its energy in a cell and an attribute
    both, so it needs both removed; the refusal without its delete half."""
    make, name, classes = COMPOSED[case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = make()
    _left, _reached, seen = _what_the_build_left(problem)
    (fn,) = [
        f for f in seen.values() if isinstance(f, types.FunctionType) and f.__qualname__.endswith(f"<locals>.{name}")
    ]
    held = [v for v in _what_it_holds(fn) if defines_a_library_class(v) and v is not problem]
    assert sorted(type(v).__name__ for v in held) == classes
    for value in held:
        name = _a_name_it_holds(value)
        with pytest.raises(TypeError, match=rf"{type(value).__name__}\b.*\b{name}\b"):
            setattr(value, name, getattr(value, name))  # its own value back: unmarked, it would be accepted
        with pytest.raises(TypeError, match=rf"{type(value).__name__}\b.*\b{name}\b"):
            delattr(value, name)


# ---- a load marks what the copy holds by the same walk


def _picklable():
    return MFGProblem(**_components(hm.SeparableHamiltonian(_quadratic())))


@pytest.mark.parametrize("load", [copy.deepcopy, lambda p: pickle.loads(pickle.dumps(p))], ids=["deepcopy", "pickle"])
def test_a_copy_of_a_built_problem_holds_alone_what_it_holds(load):
    """A clone holds copies, which its load walks and marks. Mutant: `__setstate__` without the walk."""
    problem = _picklable()
    clone = load(problem)
    assert clone.components is not problem.components
    assert {"MFGProblem", "MFGComponents", "SeparableHamiltonian", "QuadraticControlCost"} <= _held_alone(clone)


# ---- what option A refuses (plan v5)


def _with_an_exit_by_region():
    """A grid whose exit is placed by a region, ``{0: (0.9, 1.0)}``, a dict its boundary routes read."""
    exit_ = BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=0.0, region={0: (0.9, 1.0)})
    bc = BoundaryConditions(dimension=1, segments=[exit_], default_bc=BCType.NO_FLUX)
    return TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[N], boundary_conditions=bc)


def _with_a_set():
    grid = _grid()
    object.__setattr__(grid, "planted", {0.25, 0.5})  # no library class a problem holds holds a set
    return grid


#: kind -> (the geometry; the container a built problem holds through it; an in-place change; the holder it names)
IN_PLACE = {
    "list": (_grid, lambda g: g.spacing, lambda c: c.__setitem__(0, 0.2), r"TensorProductGrid\.spacing"),
    "dict": (
        _with_an_exit_by_region,
        lambda g: g.get_boundary_conditions().segments[0].region,
        lambda c: c.__setitem__(0, (0.0, 1.0)),
        r"BCSegment\.region",
    ),
    "set": (_with_a_set, lambda g: g.planted, lambda c: c.add(0.75), r"TensorProductGrid\.planted"),
}


def _built_on(geometry, **components):
    inputs = MFGComponents(
        hamiltonian=hm.SeparableHamiltonian(_quadratic()), m_initial=_m0, u_terminal=_ut, **components
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MFGProblem(geometry=geometry, T=0.5, Nt=NT, volatility=0.3, components=inputs)


@pytest.mark.parametrize("kind", list(IN_PLACE))
def test_an_in_place_change_to_what_a_held_object_holds_is_refused(kind):
    """A list, dict or set a held object holds refuses an in-place change, naming its holder and attribute, and keeps
    its items. Without the refusal the change is accepted, and a route that reads the spacing or the exit's region
    reads the changed value (#3109 review 1, B1)."""
    make, reach, change, holder = IN_PLACE[kind]
    geometry = make()
    _built_on(geometry)
    held = reach(geometry)
    before = copy.copy(held)
    with pytest.raises(TypeError, match=holder):
        change(held)
    assert held == before


class _Unmarked:
    """A class with a library module's name, whose objects neither refuse writes once held nor are frozen."""


_Unmarked.__module__ = "mfgarchon.planted"

#: what -> (the value planted on a grid, the class the refusal names)
REFUSED_AT_THE_BUILD = {
    "an unmarked library class": (_Unmarked, "_Unmarked"),
    "a deque": (lambda: collections.deque([0.25]), "deque"),
}


@pytest.mark.parametrize("what", list(REFUSED_AT_THE_BUILD))
def test_the_build_refuses_to_hold_what_cannot_refuse_writes(what):
    """The build refuses, naming its class and its path, a library object whose class neither refuses writes once held
    nor is frozen, and a mutable container that no held type stands in for. Without the refusal the problem holds it
    writable, as it held a point cloud (#3109 plan v5)."""
    make, name = REFUSED_AT_THE_BUILD[what]
    grid = _grid()
    object.__setattr__(grid, "planted", make())  # past the refusal a constructed grid makes
    with pytest.raises(TypeError, match=rf"TensorProductGrid\.planted\b.*\b{name}\b"):
        _built_on(grid)


def test_a_point_cloud_a_built_problem_holds_refuses_a_write():
    """An assignment to a held point cloud's positions is refused, and the problem's grid stays as built. Without the
    refusal it is accepted, and the problem's spatial grid moves with it, by 2.0 here (#3109 plan v5)."""
    from mfgarchon.geometry.implicit.point_cloud import PointCloudGeometry

    cloud = PointCloudGeometry(np.linspace(0.0, 1.0, 11).reshape(-1, 1))
    problem = _built_on(cloud, boundary_conditions=no_flux_bc(dimension=1))
    before = np.array(problem.geometry.get_spatial_grid(), copy=True)
    with pytest.raises(TypeError, match=r"PointCloudGeometry\b.*\bpositions\b"):
        cloud.positions = np.linspace(0.0, 3.0, 11).reshape(-1, 1)
    np.testing.assert_array_equal(problem.geometry.get_spatial_grid(), before)
