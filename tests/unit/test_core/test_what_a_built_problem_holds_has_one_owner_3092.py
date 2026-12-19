"""What a built problem holds has one owner: the build's walk (#3092 stage 1b). These are its pins:

- a mesh changed after it was generated is built on its new parameters (#3109 review 1, B2);
- a library object that a function the library composed holds refuses a write and a delete (plan v3, kind 2);
- a list, dict or set a held object holds refuses an in-place change, ``__init__`` included; the build refuses what
  cannot refuse writes; and a held point cloud refuses a write (plan v5, option A);
- a held library object whose class neither takes the mixin nor is frozen is sealed by construction, and a held
  Cox-Ingersoll-Ross process refuses a write to its volatility (plan v6, option (b)).

The enumeration that checked the walk against `gc.get_referents` is a structural check: it runs at the head in scratch,
beside the census, and its output is in #3092's evidence comments (AGENTS.md, the class line's item 4)."""

from __future__ import annotations

import collections
import contextlib
import copy
import copyreg
import dataclasses
import warnings

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.config import PicardConfig
from mfgarchon.core import hamiltonian as hm
from mfgarchon.core.build_walk import defines_a_library_class
from mfgarchon.core.coupling_costs import PotentialCost
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, no_flux_bc

N, NT = 21, 5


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


def _quadratic():
    return hm.QuadraticControlCost(control_cost=1.0)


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


#: case -> (the problem, where it holds the composed function, its name, the library classes its cells, attributes and
#: defaults hold)
COMPOSED = {
    "a walled Hamiltonian's potential": (
        _walled,
        lambda p: p._hamiltonian._potential,
        "composed_potential",
        ["BoundCallable", "BoundCallable"],
    ),
    "a potential energy's reader": (_coupled, lambda p: p._coupling_energy._V_at, "read", ["BoundCallable"]),
    "a Lions source": (
        _lions_sourced,
        lambda p: p.source_term_hjb,
        "source_term_hjb_analytic",
        ["PotentialEnergy", "PotentialEnergy"],
    ),
    "a volatility from a callable diffusion": (_diffused, lambda p: p._volatility, "vola_value", ["BoundCallable"]),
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
    make, where, name, classes = COMPOSED[case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = make()
    fn = where(problem)
    assert fn.__qualname__.endswith(f"<locals>.{name}"), fn.__qualname__
    held = [v for v in _what_it_holds(fn) if defines_a_library_class(v) and v is not problem]
    assert sorted(type(v).__name__ for v in held) == classes
    for value in held:
        name = _a_name_it_holds(value)
        with pytest.raises(TypeError, match=rf"{type(value).__name__}\b.*\b{name}\b"):
            setattr(value, name, getattr(value, name))  # its own value back: unmarked, it would be accepted
        with pytest.raises(TypeError, match=rf"{type(value).__name__}\b.*\b{name}\b"):
            delattr(value, name)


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
    "list, by __init__": (_grid, lambda g: g.spacing, lambda c: c.__init__([0.2]), r"TensorProductGrid\.spacing"),
    "dict, by __init__": (
        _with_an_exit_by_region,
        lambda g: g.get_boundary_conditions().segments[0].region,
        lambda c: c.__init__({0: (0.0, 1.0)}),
        r"BCSegment\.region",
    ),
    "set, by __init__": (_with_a_set, lambda g: g.planted, lambda c: c.__init__({0.75}), r"TensorProductGrid\.planted"),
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
    reads the changed value (#3109 review 1, B1). ``__init__`` clears and refills the container in place, so it is
    refused as well (#3109 review 2, M-2)."""
    make, reach, change, holder = IN_PLACE[kind]
    geometry = make()
    _built_on(geometry)
    held = reach(geometry)
    before = copy.copy(held)
    with pytest.raises(TypeError, match=holder):
        change(held)
    assert held == before


class _Unmarked:
    """A class with a library module's name, whose objects neither refuse writes once held nor are frozen. It defines
    its own ``__setattr__``, ``__delattr__`` and ``__getstate__``, as a library operator defines ``__getstate__``, so a
    sealed subclass's MRO reaches them before the mixin's."""

    def __init__(self) -> None:
        self.value = 0.25

    def __setattr__(self, name: str, value: object) -> None:
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        object.__delattr__(self, name)

    def __getstate__(self) -> dict:
        return dict(self.__dict__)


_Unmarked.__module__ = "mfgarchon.planted"


@dataclasses.dataclass
class _ComparedByClass:
    """A library dataclass whose generated ``__eq__`` compares classes: the build cannot seal it by swapping its class."""

    value: float = 0.25


_ComparedByClass.__module__ = "mfgarchon.planted"


def test_the_build_seals_a_library_object_whose_class_does_not_refuse_writes():
    """A held object of a library class that neither takes the mixin nor is frozen is sealed by construction: it is
    still the caller's object, an instance of its class by its name, and it refuses a write and a delete, naming its
    class and the attribute, and keeps its value. Its copy accepts a write. Without the seal the write is accepted,
    and a route reading the object reads the new value; before plan v6 the build refused the object instead (#3109
    review 2, B-1)."""
    planted = _Unmarked()
    grid = _grid()
    object.__setattr__(grid, "planted", planted)  # past the refusal a constructed grid makes
    _built_on(grid)
    assert grid.planted is planted
    assert isinstance(planted, _Unmarked)
    assert type(planted).__name__ == "_Unmarked"
    with pytest.raises(TypeError, match=r"_Unmarked\b.*\bvalue\b"):
        planted.value = 0.5
    with pytest.raises(TypeError, match=r"_Unmarked\b.*\bvalue\b"):
        del planted.value
    assert planted.value == 0.25
    clone = copy.copy(planted)
    clone.value = 0.5
    assert clone.value == 0.5


#: what -> (the value planted on a grid, the class the refusal names)
REFUSED_AT_THE_BUILD = {
    "a library dataclass with a generated __eq__": (_ComparedByClass, "_ComparedByClass"),
    "a pydantic model": (PicardConfig, "PicardConfig"),
    "a deque": (lambda: collections.deque([0.25]), "deque"),
}


@pytest.mark.parametrize("what", list(REFUSED_AT_THE_BUILD))
def test_the_build_refuses_to_hold_what_cannot_refuse_writes(what):
    """The build refuses, naming its class and its path, a library object it cannot seal, here a dataclass whose
    generated ``__eq__`` compares classes and a pydantic model, and a mutable container that no held type stands in
    for. Sealed, the dataclass or the model would compare unequal to an equal one; held, the deque would stay
    writable, as a point cloud was (#3109 plans v5 and v6)."""
    make, name = REFUSED_AT_THE_BUILD[what]
    grid = _grid()
    object.__setattr__(grid, "planted", make())  # past the refusal a constructed grid makes
    with pytest.raises(TypeError, match=rf"TensorProductGrid\.planted\b.*\b{name}\b"):
        _built_on(grid)


def test_a_held_cox_ingersoll_ross_process_refuses_a_write_to_its_volatility():
    """A write to the volatility of a Cox-Ingersoll-Ross process a built problem holds is refused, naming the class and
    the attribute, and the noise path the problem samples at seed 3 is unchanged. Without the refusal the write is
    accepted and moves that path, by 0.7009 at ``b5538810c`` (#3109 review 2, B-1)."""
    from mfgarchon.core.stochastic import CoxIngersollRossProcess
    from mfgarchon.core.stochastic.stochastic_problem import StochasticMFGProblem

    components = MFGComponents(
        hamiltonian=hm.SeparableHamiltonian(_quadratic()),
        m_initial=lambda x: np.exp(-((x[0] - 0.5) ** 2) / 0.02),
        u_terminal=lambda x: 0.0 * x[0],
    )
    process = CoxIngersollRossProcess(kappa=1.5, mu=0.05, sigma=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = StochasticMFGProblem(
            xmin=0.0,
            xmax=1.0,
            Nx=20,
            T=0.2,
            Nt=5,
            volatility=0.3,
            noise_process=process,
            conditional_hamiltonian=lambda x, p, m, theta: 0.5 * p**2,
            components=components,
        )
    before = problem.sample_noise_path(seed=3)
    with pytest.raises(TypeError, match=r"CoxIngersollRossProcess\b.*\bsigma\b"):
        process.sigma = 5.0
    np.testing.assert_array_equal(problem.sample_noise_path(seed=3), before)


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
