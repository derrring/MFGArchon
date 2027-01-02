from __future__ import annotations

import dataclasses
import inspect
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, cast

import numpy as np

from mfgarchon.core.base_problem import checked_time_steps
from mfgarchon.core.build_walk import hold_what_it_holds
from mfgarchon.core.mfg_components import (
    ConditionsMixin,
    HamiltonianMixin,
    MFGComponents,
    _ComponentsBuiltFromAModel,
    mark_as_built_from_a_model,
    own_copy_for_a_problem,
)
from mfgarchon.core.model import Derived, derive_the_hamiltonian_and_lagrangian, read_discount_rate
from mfgarchon.core.route_inputs import (
    ADVICE_BY_NAME,
    INPUT_ADVICE,
    INPUTS,
    LATE_BOUNDARY_CONDITION_ADVICE,
    NOT_READING_A_LATE_BOUNDARY_CONDITION,
    RETIRED_NAMES,
    Refused,
    advice_for,
    refuse_what_this_route_does_not_read,
)
from mfgarchon.geometry.grids.tensor_grid import points_are_grid_nodes
from mfgarchon.geometry.protocol import GeometryProtocol, how_points_differ
from mfgarchon.operators.interaction.energy_functionals import (
    energy_a_source_reads,
    every_energy_summed_in,
    is_built_at_points,
    nodes_an_energy_was_bound_on,
)
from mfgarchon.types.callable_protocols import (
    SOURCE_TERM_SLOTS,
    VOLATILITY_SLOTS,
    bind_user_callable,
    bound_attribute,
    coordinate_tuple,
)
from mfgarchon.types.held import _RefusesWritesOnceBuilt, as_handed, writes_refused
from mfgarchon.types.schemes import GRID_DEFAULT, MESH_DEFAULT
from mfgarchon.utils.numerical.quadrature import integrate_on_weights, trailing_axes

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mfgarchon.core.model import Conditions, CouplingCost, Model
    from mfgarchon.geometry.base import UnstructuredMesh
    from mfgarchon.geometry.boundary import BoundaryConditions
    from mfgarchon.geometry.graph.network_geometry import NetworkGeometry
    from mfgarchon.operators.interaction.energy_functionals import EnergyFunctional
    from mfgarchon.operators.interpolation.projection import GeometryProjector
    from mfgarchon.utils.validation import ValidationResult


@dataclass(frozen=True)
class CouplingBinding:
    """A coupling cost bound for one HJB evaluation: its energy, the points it was bound on, in the order of the density
    the energy reads, and the cost it was bound from, the problem's ``declared_coupling_cost``.

    On a grid it is the problem's, ``problem_coupling_binding`` (below). Off a
    grid the problem binds nothing, since the cost is bound where it is put to use: by the HJB solver that evaluates
    it, on its own points and weights (``BaseHJBSolver.coupling_binding``), which the coupler hands to
    ``compose_hjb_source``. ``cost`` is what ``coupling_binding_for`` compares with the solved problem's, since a
    solver binds the cost of the problem it was built from.
    """

    energy: EnergyFunctional
    nodes: NDArray
    cost: Any


def _call_problem_source(problem: MFGProblem, name: str, *, t: float, x: NDArray, m: NDArray, v: NDArray) -> NDArray:
    """``problem.<name>``, ``source_term_hjb`` or ``source_term_fp``, at one time slice, through its binding."""
    coordinates = coordinate_tuple(x, problem.dimension)
    if np.ndim(m) > 1 and np.size(coordinates[0]) == np.size(m):  # one entry per coordinate, of the density's shape
        coordinates = coordinate_tuple(coordinates, problem.dimension, shape=np.shape(m))
    return bound_attribute(problem, name, SOURCE_TERM_SLOTS, role=name)(x=coordinates, m=m, v=v, t=t)


def problem_coupling_binding(problem: MFGProblem) -> CouplingBinding | None:
    """The problem's own binding of ``Model.coupling_cost``: ``problem.coupling_energy`` on the grid's nodes, the rows
    of ``geometry.get_spatial_grid()``; None where the problem binds none, on a geometry that is not a grid, or with
    no cost."""
    energy = problem.coupling_energy
    if energy is None:
        return None
    return CouplingBinding(
        energy, np.asarray(problem.geometry.get_spatial_grid(), dtype=float), problem.declared_coupling_cost
    )


def wall_values(penalty: Any, x: Any) -> NDArray:
    """The soft wall's values at ``x``, as the Hamiltonian's composed potential reads them: the bound
    ``state_penalty``'s return as floats, so a return that holds no number is NaN there. The one read of the wall,
    which the composition and `_refuse_a_non_finite_source` both make."""
    from mfgarchon.core.hamiltonian import real_values

    try:
        return np.asarray(real_values(penalty(x=x), "state_penalty"), dtype=float)
    except (LookupError, TypeError) as error:
        raise ValueError(
            f"state_penalty(x) raised {type(error).__name__} at x = {x}, one entry per coordinate: {error}"
        ) from error


def _coupling_part(energy: EnergyFunctional, nodes: NDArray, m_t: NDArray, x: NDArray, t: float) -> NDArray:
    """The coupling cost's part of the HJB source: ``delta F / delta m`` at the density slice ``m_t``, evaluated at
    ``x``.

    ``nodes`` are the points F was bound on (`CouplingBinding`): on a grid, the rows of
    ``geometry.get_spatial_grid()`` in the grid's C order; for HJB-FEM, its dofs. ``m_t`` is flattened in that order.
    At those points, in that order, the part is ``flat_derivative``. At other points -- a solver's own, such as
    HJB-GFDM's collocation points, or the nodes in another order -- it is ``flat_derivative_at``, which the bound
    energy has when it is a `PointwiseFlatDerivative` and is refused by name when it is not.
    """
    from mfgarchon.operators.interaction.energy_functionals import PointwiseFlatDerivative

    flat = as_handed(np.asarray(m_t, dtype=float).ravel())
    nodes = np.asarray(nodes, dtype=float).reshape(np.shape(energy.weights)[0], -1)
    if flat.size != len(nodes):
        raise ValueError(
            f"The coupling cost was bound on {len(nodes)} points, and this HJB evaluation passes a density slice of "
            f"{flat.size} values. The density the coupling part reads is the one it was bound on, one value per point "
            "in their order (#1642)."
        )
    if points_are_grid_nodes(x, nodes):
        return np.asarray(energy.flat_derivative(flat, t=t), dtype=float)
    d = nodes.shape[1]
    points = np.asarray(x, dtype=float)
    if points.ndim == 1 and d == 1:
        points = points[:, None]
    if points.ndim != 2 or points.shape[1] != d:
        raise ValueError(
            f"The coupling cost was bound on points in {d}-D, and this HJB evaluation passes x of shape "
            f"{np.shape(x)}, not points of shape (n, {d}) (#1642)."
        )
    if not isinstance(energy, PointwiseFlatDerivative):
        raise NotImplementedError(
            f"The coupling cost's bound energy, {type(energy).__name__}, has no flat_derivative_at(m, x, *, t), so "
            f"it evaluates only at the {len(nodes)} points it was bound on, in their order; this HJB evaluation "
            f"passes {len(points)} other points, such as HJB-GFDM's collocation points. Give the energy a "
            "flat_derivative_at (PointwiseFlatDerivative, in mfgarchon.operators.interaction.energy_functionals), or "
            "solve with a solver that evaluates at the grid's nodes -- HJB-FDM or HJB-SL (#1642)."
        )
    values = np.asarray(energy.flat_derivative_at(flat, as_handed(points), t=t), dtype=float)
    if values.shape != (len(points),):
        raise ValueError(
            f"{type(energy).__name__}.flat_derivative_at at {len(points)} points returned shape {values.shape}, "
            f"not ({len(points)},) (#1642)."
        )
    return values


# What a refusal calls each mode of `_detect_init_mode`.
_MODE_NAMES = {
    "nd_grid": "a grid built from spatial_bounds=",
    "geometry": "a geometry=",
    "default": "the default domain",
}


# ============================================================================
# Unified MFG Problem Class
# ============================================================================


class SpatialMeasure(NamedTuple):
    """How a problem integrates a field over space: its per-node weights, and the name of the measure.

    ``weights`` is shaped like the spatial field. :meth:`integrate` is ``sum(f * weights)`` over the TRAILING axes,
    so a ``(time, *spatial)`` history integrates to one value per time row. A consumer that needs the weights
    themselves reads ``weights`` rather than rebuilding them. Returned by :meth:`MFGProblem.spatial_measure`.

    The norms of a field under this measure have one owner, these methods: :meth:`l1_norm`, :meth:`l2_norm` and
    :meth:`linf_norm`. Each reduces the trailing axes as :meth:`integrate` does. Code below ``core`` cannot import the
    measure, so it takes the norm as a capability from its caller, as `sweep_change` takes ``l2``. :meth:`mean` and
    :meth:`l2_deviation` take ``rows``, a boolean mask of the weights' shape, and are then the measure restricted to
    those rows.
    """

    weights: NDArray
    name: str

    @property
    def is_an_average(self) -> bool:
        """Whether :meth:`integrate` gives a field's average over the points, not its integral, so that a density's mass
        is not known."""
        return self.name == "point-average"

    def integrate(self, field: NDArray) -> Any:
        return integrate_on_weights(field, self.weights, f"the {self.name} measure's weights")

    def l1_norm(self, field: NDArray) -> Any:
        """The L1 norm under this measure: ``integrate(|f|)``."""
        return self.integrate(np.abs(np.asarray(field, dtype=float)))

    def l2_norm(self, field: NDArray) -> Any:
        """The L2 norm under this measure: ``sqrt(integrate(f**2))``."""
        return np.sqrt(self.integrate(np.square(np.asarray(field, dtype=float))))

    def linf_norm(self, field: NDArray) -> Any:
        """The L-infinity norm on this measure's nodes: ``max |f|`` over the trailing axes."""
        arr = np.asarray(field, dtype=float)
        return np.max(np.abs(arr), axis=trailing_axes(arr, self.weights, f"the {self.name} measure's weights"))

    def mean(self, field: NDArray, rows: NDArray | None = None) -> Any:
        """The mean under this measure, ``integrate(f) / integrate(1)``; with ``rows``, over those rows in the measure
        restricted to them. An empty ``rows`` has no mean and is refused."""
        weights = self._restricted_weights(rows)
        if not np.any(weights):
            raise ValueError(f"the {self.name} measure restricted to rows {rows!r} has no mass, so no mean (#1885)")
        what = f"the {self.name} measure's weights"
        return integrate_on_weights(field, weights, what) / float(np.sum(weights))

    def l2_deviation(self, field: NDArray, rows: NDArray | None = None) -> Any:
        """The L2 distance of a field from its mean under this measure, ``l2_norm(f - mean(f))``, which no constant
        changes; with ``rows``, in the measure restricted to them. Over an empty ``rows`` it is 0, the norm in the zero
        measure."""
        weights = self._restricted_weights(rows)
        arr = np.asarray(field, dtype=float)
        what = f"the {self.name} measure's weights"
        axes = trailing_axes(arr, weights, what)
        if not np.any(weights):
            return np.zeros(arr.shape[: axes[0]]) if axes[0] else 0.0
        centred = arr - np.expand_dims(integrate_on_weights(arr, weights, what) / float(np.sum(weights)), axes)
        return np.sqrt(integrate_on_weights(np.square(centred), weights, what))

    def _restricted_weights(self, rows: NDArray | None) -> NDArray:
        """The weights on ``rows`` and 0 elsewhere, or the weights themselves for None. ``rows`` must be a boolean
        array of the weights' shape."""
        weights = np.asarray(self.weights, dtype=float)
        if rows is None:
            return weights
        mask = np.asarray(rows)
        if mask.dtype != np.bool_ or mask.shape != weights.shape:
            raise ValueError(
                f"rows must be a boolean mask of the {self.name} measure's weights' shape {weights.shape}; got dtype "
                f"{mask.dtype} and shape {mask.shape} (#1885)"
            )
        return np.where(mask, weights, 0.0)

    @classmethod
    def point_average(cls, n: int) -> SpatialMeasure:
        """The point-average measure on ``n`` points: weight 1/n each, so a field's integral is its mean."""
        return cls(np.full(n, 1.0 / n), "point-average")


def _same_geometry(a: object, b: object) -> bool:
    """Whether the two geometry arguments are the same object.

    Identity, and not a comparison of what they hold: the geometries share no accessor that states a discretization
    (`get_collocation_points` draws at random on some), and their state changes with use, so a structural
    comparison can call two different discretizations equal. Identity can only refuse a pair that would have been
    fine, and the refusal says how to resolve it.
    """
    return a is b


def _evaluation_shape(x: Any, m: Any) -> tuple[int, ...] | None:
    """The shape of the points a callable volatility was evaluated at, or None if it cannot be read.

    The density's shape when one is given (every solver passes it). Otherwise x's: an array of points
    shaped (..., d) gives its leading axes, a 1-D array its own shape, and a meshgrid list -- d arrays
    of one shape, each with d axes -- that shape. A list of per-axis coordinate vectors is not a set
    of points and gives None.
    """
    if np.ndim(m) > 0:
        return tuple(np.shape(m))
    if isinstance(x, (list, tuple)):
        shapes = {np.shape(axis) for axis in x}
        if len(shapes) == 1 and all(np.ndim(axis) == len(x) for axis in x):
            return next(iter(shapes))
        return None
    return tuple(np.shape(x)[:-1]) if np.ndim(x) >= 2 else tuple(np.shape(x))


def _callable_output_kind(value: Any, declared: str | None, dimension: Any, points: tuple[int, ...] | None) -> str:
    """How a callable volatility's (or diffusion's) output is read: as declared, else per point.

    Per point is how every solver that evaluates a callable volatility reads its array output. The exception is an
    output whose trailing axes are (d, d) and which is not simply one value per evaluation point: a constant (d, d)
    tensor, a per-point tensor, or -- on a d x d grid, where the two readings coincide -- either. There the library
    does not guess. A 3-D grid shaped (Nx, 3, 3) returns one value per point with trailing (3, 3) axes, and is read
    per point.
    """
    if declared is not None:
        return declared
    shape = np.shape(value)
    if not (isinstance(dimension, int) and dimension >= 2 and shape[-2:] == (dimension, dimension)):
        return "field"
    if shape == points and shape != (dimension, dimension):
        return "field"
    raise ValueError(
        f"A callable volatility with no volatility_kind returned an array of shape {shape} at points "
        f"of shape {points if points is not None else 'unknown (pass the density m)'}; its trailing "
        f"({dimension}, {dimension}) axes make it a tensor, or on a "
        f"{dimension} x {dimension} grid either a tensor or a per-point field. Declare "
        "volatility_kind='tensor' (a noise matrix) or 'field' (isotropic per point) on the problem "
        "(#2375 ruling 6)."
    )


_BOUNDARY_CONDITIONS_AS_BUILT = "_boundary_conditions_as_built"
_ABSENT = object()

# Where each parameter of MFGProblem.__init__ is given, in each form, as the refusal of an assignment of it advises
_PARAMETER_ADVICE: dict[str, str] = {
    "model": "Give it as model= in the model/domain/conditions form; in the components= form, the Hamiltonian goes in "
    "components= and the volatility in volatility=",
    "domain": "Give it as domain= in the model/domain/conditions form, or as geometry= in the components= form",
    "conditions": "Give it as conditions= in the model/domain/conditions form; in the components= form, T goes in T= "
    "and the densities in the components' m_initial and u_terminal",
    "constraints": "MFGProblem(constraints=) is refused in either form, since no solve reads it (#2678)",
    "spatial_bounds": "Give it as spatial_bounds=, with spatial_discretization=, in the components= form, or give the "
    "grid as domain= in the model/domain/conditions form",
    "spatial_discretization": "Give it as spatial_discretization=, with spatial_bounds=, in the components= form, or "
    "give the grid as domain= in the model/domain/conditions form",
    "geometry": "Give it as geometry= in the components= form, or as domain= in the model/domain/conditions form",
    "hjb_geometry": "Give it as hjb_geometry=, with fp_geometry= the same object (#1765) and in place of geometry=, in "
    "the components= form; the model/domain/conditions form takes neither",
    "fp_geometry": "Give it as fp_geometry=, with hjb_geometry= the same object (#1765) and in place of geometry=, in "
    "the components= form; the model/domain/conditions form takes neither",
    "T": "Give it as T= in the components= form, or as Conditions(T=) in the model/domain/conditions form",
    "Nt": "Give it as Nt=, in either form",
    "time_domain": "Give it as time_domain=(T, Nt) in the components= form, or as Conditions(T=) and Nt= in the "
    "model/domain/conditions form",
    "diffusion": "Give it as diffusion= in the components= form, or as Model(volatility=) at sqrt(2 * diffusion) in "
    "the model/domain/conditions form",
    "volatility": "Give it as volatility= in the components= form, or as Model(volatility=) in the "
    "model/domain/conditions form",
    "volatility_kind": "Give it as volatility_kind= in the components= form, or as Model(volatility_kind=) in the "
    "model/domain/conditions form",
    "drift": "MFGProblem(drift=) is refused in either form, since no solver reads a problem-level drift; its refusal "
    "names the routes that take one (#2678)",
    "components": "Give them as components= in the components= form, or as model=, domain= and conditions=",
    "suppress_warnings": "Give it as suppress_warnings=, with spatial_bounds=, in the components= form; on a geometry= "
    "or a domain= it is refused, since nothing reads it there (#2678)",
    "source_term_hjb": "Give it as source_term_hjb=, in either form",
    "source_term_fp": "Give it as source_term_fp=, in either form",
    "nonlocal_operator": "Give it as nonlocal_operator=, in either form",
    "state_penalty": "Give it as state_penalty=, in either form",
    "state_penalty_scale": "Give it as state_penalty_scale=, with state_penalty=, in either form",
}
# The public values MFGProblem.__init__ derives from its parameters, on any path, each with the inputs it derives from
_DERIVED_ADVICE: dict[str, str] = {
    "dt": "It is T / Nt: give T= and Nt= (Conditions(T=) and Nt= in the model/domain/conditions form)",
    "tSpace": "It is the time grid of T and Nt: give T= and Nt= (Conditions(T=) and Nt= in the model/domain/conditions "
    "form)",
    "m_initial": "It is the initial density on the grid: give it as the components' m_initial, or as "
    "Conditions(m_initial=)",
    "initial_mass": "It is the initial density's mass on the geometry's measure: give the density as the components' "
    "m_initial, or as Conditions(m_initial=)",
    "initial_mass_measure": "It names the geometry's measure the initial density's mass is taken on: give the geometry "
    "as geometry= or domain=",
    "u_terminal": "It is the terminal condition on the grid: give it as the components' u_terminal, or as "
    "Conditions(u_terminal=)",
    "dimension": "It is the geometry's: give the geometry as geometry= or domain=",
    "spatial_shape": "It is the geometry's: give the geometry as geometry= or domain=",
    "num_spatial_points": "It is the geometry's: give the geometry as geometry= or domain=",
    "mesh_data": "It is the geometry's: give the geometry as geometry= or domain=",
    "collocation_points": "It is the geometry's: give the geometry as geometry= or domain=",
    "graph_data": "It is the geometry's: give the geometry as geometry= or domain=",
    "geometry_projector": "It is built from hjb_geometry= and fp_geometry=: give them in the components= form",
    "is_custom": "It says whether components= was given: give components=, or model=, domain= and conditions=",
    "solver_compatible": "It is read from the geometry and the components: give them to the constructor",
    "solver_recommendations": "It is read from the geometry and the components: give them to the constructor",
}
# The private names MFGProblem.__init__ and the methods it calls assign, each with the input that gives it. The caches
# `bound_attribute` writes, `_<name>_binding`, are not among them: the library writes them after construction.
_PRIVATE_ADVICE: dict[str, str] = {
    "_v1_inputs": "It is what the model/domain/conditions form was given beside its three: give those to the constructor",
    "_v1_model": "Give the model as model=",
    "_v1_conditions": "Give the conditions as conditions=",
    "_volatility": _PARAMETER_ADVICE["volatility"],
    "_volatility_kind": _PARAMETER_ADVICE["volatility_kind"],
    "_given_diffusion": "It says whether diffusion= was given: give diffusion= or volatility=",
    "_declared_coupling_cost": "Give the coupling cost as Model(coupling_cost=)",
    "_coupling_energy": "Give the coupling cost as Model(coupling_cost=)",
    "_declared_terminal_coupling": "Give the terminal coupling as Model(terminal_coupling=)",
    "_terminal_energy": "Give the terminal coupling as Model(terminal_coupling=)",
    "_hamiltonian": "It is derived from the Hamiltonian or Lagrangian the problem was given, with its soft wall or its "
    "network: give those to the constructor",
    "_lagrangian": "It is derived from the Hamiltonian or Lagrangian the problem was given, with its soft wall or its "
    "network: give those to the constructor",
    _BOUNDARY_CONDITIONS_AS_BUILT: "It is the components' boundary_conditions as built: give them to the constructor",
}
_NEW_NAME_ADVICE = (
    "Set it before super().__init__(), or keep it in the components' parameters: MFGComponents(parameters=) in the "
    "components= form"
)
# The read-only properties among the accessors, each with what it derives from
_READ_ONLY_ADVICE: dict[str, str] = {
    "Nt_points": "It is read-only, derived from Nt: give Nt=",
    "is_cartesian": "It is read-only, derived from the geometry: give the geometry as geometry= or domain=",
    "is_implicit": "It is read-only, derived from the geometry: give the geometry as geometry= or domain=",
}


def _assigned_by_its_constructor(cls: type) -> dict[str, tuple[str, str]]:
    """Each name a constructor of ``cls``'s MRO writes through `MFGProblem._hold`, with the class whose constructor it
    is and its advice: the tables `_assigned_by_the_constructor` on each class, merged along the MRO."""
    table: dict[str, tuple[str, str]] = {}
    for base in reversed(cls.__mro__):
        for name, advice in vars(base).get("_assigned_by_the_constructor", {}).items():
            table[name] = (base.__name__, advice)
    return table


def _assignment_refused(problem: MFGProblem, name: str) -> str | None:
    """Why ``problem.<name> = ...`` is refused at its own line, or None where it is not.

    - A name of the constructor tables (`_assigned_by_its_constructor`) is written only by its constructor, through
      `MFGProblem._hold`: an assignment of one is refused at any time, a dataclass field's and a ``__setstate__``'s
      with advice of their own.
    - Any other name, private names and ``__dict__`` included, is assigned before the build marks the problem
      (`hold_what_it_holds`), and refused after, with the advice for what the class defines it as, or for a name
      nothing defines. Where the class defines it as a data descriptor, a property with a setter among them, the
      descriptor runs, and each assignment it makes is judged here in turn.
    A write that does not pass ``__setattr__`` is not judged: ``object.__setattr__`` and the instance's ``__dict__``.
    An array or a record the problem holds is read-only, and ``__setstate__`` on a marked problem is refused.
    """
    holder = type(problem).__name__
    owner, advice = _assigned_by_its_constructor(type(problem)).get(name, (None, None))
    if owner is not None:
        if dataclasses.is_dataclass(type(problem)) and name in {
            f.name for f in dataclasses.fields(cast("Any", type(problem)))
        }:
            advice = (
                f"It is a field of the dataclass {holder}: rename the field, and pass the value to super().__init__()"
            )
        elif sys._getframe(2).f_code.co_name == "__setstate__":
            advice = "Restore the state with super().__setstate__(state), which restores it without assignment"
        return (
            f"{holder}.{name} assigned: {owner}.__init__ writes it, and only there, since the problem is built from it "
            f"there. {advice} (#3018)."
        )
    if not writes_refused(problem):
        return None
    static = inspect.getattr_static(type(problem), name, _ABSENT)
    if name in ("__dict__", "__class__"):
        advice = "Build a new problem from the inputs you want"
    elif callable(getattr(type(static), "__set__", None)) and not (
        isinstance(static, property) and static.fset is None
    ):
        return None
    elif name in INPUTS:
        advice = ADVICE_BY_NAME.get(name, INPUT_ADVICE[INPUTS[name]])
    elif name in RETIRED_NAMES:
        advice = INPUT_ADVICE[RETIRED_NAMES[name]]
    elif name in _READ_ONLY_ADVICE:
        advice = _READ_ONLY_ADVICE[name]
    elif static is not _ABSENT:
        advice = "Define it on a subclass"
    else:
        advice = _NEW_NAME_ADVICE
    return (
        f"{holder}.{name} assigned after MFGProblem.__init__ returned: a name is assigned on a problem only before "
        f"MFGProblem.__init__ returns. {advice[0].upper() + advice[1:]} (#3018, #3092)."
    )


#: Within this relative tolerance of the largest magnitude, an energy's weights and nodes, and a binding's nodes, count
#: as this problem's. A grid's weights built from its spacing differ from ``spatial_measure().weights`` by rounding
#: alone; distinct grids differ by their spacing or their nodes.
SAME_MEASURE_RTOL = 1e-12


def _apart(given: Any, own: Any) -> str | None:
    """How ``given`` differs from ``own`` beyond ``SAME_MEASURE_RTOL`` of own's largest magnitude, or None."""
    given, own = np.asarray(given, dtype=float), np.asarray(own, dtype=float)
    if given.shape != own.shape:
        return f"{np.shape(given)[0]} against {np.shape(own)[0]}"
    scale = float(np.max(np.abs(own))) if own.size else 0.0
    gap = float(np.max(np.abs(given - own))) if own.size else 0.0
    if gap <= SAME_MEASURE_RTOL * scale:
        return None
    return f"max |difference| {gap:.4e}, beyond {SAME_MEASURE_RTOL:g} of the largest, {scale:.4e}"


def _raise_or_warn(result: ValidationResult) -> None:
    """Act on what a check of the problem found: an error is raised, and without one each warning is given."""
    import warnings

    from mfgarchon.utils.validation import ValidationError
    from mfgarchon.utils.validation.functions import LIBRARY

    if not result.is_valid:
        raise ValidationError(result)
    for issue in result.warnings:
        said = [issue.message, issue.suggestion] if issue.suggestion else [issue.message]
        text = " ".join(f"{part.rstrip('.')}." for part in said)
        # At the caller's line, whichever of the constructor, solve(Nt=) and with_model() builds the problem.
        warnings.warn(text, UserWarning, skip_file_prefixes=(LIBRARY,))


def _as_pairs(bounds: Any) -> Any:
    """``bounds`` as the problem holds them: a tuple of ``(min, max)`` pairs where the caller or a geometry gave a list,
    so that they compare equal to a tuple; ``None`` and an array as given."""
    return tuple(bounds) if isinstance(bounds, list) else bounds


class MFGProblem(_RefusesWritesOnceBuilt, HamiltonianMixin, ConditionsMixin):
    """
    A mean-field game on a domain: the Hamiltonian, the volatility and the initial and terminal conditions, on a
    geometry and a time grid.

    It is built in one of two forms: ``MFGProblem(model=, domain=, conditions=, Nt=)``, or
    ``MFGProblem(geometry=, components=, ...)`` with an ``MFGComponents``. ``solve`` solves it.

    Sign conventions
    ----------------
    Every scalar field that enters the HJB equation is a cost: a positive value raises the value function ``u`` and
    repels agents. Written with all of them on the right-hand side,

        -u_t + rho u + H_control(Du) - (sigma^2/2) Lap u = V + f(m) + S

    with ``rho`` the ``Model``'s ``discount_rate``, 0 unless it has one.

    - ``SeparableHamiltonian(potential=V, coupling=f)``: ``V`` and ``f`` live inside ``H``, which carries them as
      ``H = H_control - V - f``. An attractive well at ``x_c`` is a bowl, ``V = +0.5 * C * (x - x_c)**2``.
    - ``MFGProblem(source_term_hjb=S)``: ``S`` stays on the right-hand side, because it may depend on ``u``, and the
      residual subtracts it.

    So one effect, through either channel, takes an input of the same sign.
    """

    # The names MFGProblem.__init__ writes, and only there, through `_hold`, each with its advice. A subclass whose
    # constructor writes names of its own declares them here too; the tables are merged along the MRO.
    _assigned_by_the_constructor: ClassVar[dict[str, str]] = {**_PARAMETER_ADVICE, **_DERIVED_ADVICE, **_PRIVATE_ADVICE}

    def __setattr__(self, name: str, value: Any) -> None:
        """Assign ``name``, refused at this line where `_assignment_refused` refuses it."""
        refused = _assignment_refused(self, name)
        if refused is not None:
            raise NotImplementedError(refused)
        object.__setattr__(self, name, value)

    def _hold(self, name: str, value: Any) -> None:
        """Write ``name``, a name of a constructor table, as its constructor does: the one writer of a table name, a
        deliberate write that ``__setattr__`` does not judge. The constructors call it, and the functions that
        MFGProblem.__init__ calls. A class that defines the name as a data descriptor, a property among them, is refused:
        its getter would stand in for what was written. Refused once the build has marked the problem."""
        if writes_refused(self):
            raise NotImplementedError(
                f"{type(self).__name__}.{name} written after MFGProblem.__init__ returned: the build has marked the "
                "problem, and a constructor writes its names before then. Write it before super().__init__() (#3092)."
            )
        if callable(getattr(type(inspect.getattr_static(type(self), name, None)), "__set__", None)):
            raise NotImplementedError(
                f"{type(self).__name__} defines {name} as a property or another data descriptor, and the problem's "
                f"constructor writes {name}, since it builds the problem from it. Remove it from the class, and pass the "
                "value to the constructor (#3018)."
            )
        object.__setattr__(self, name, value)

    # Never None once __init__ has returned
    geometry: GeometryProtocol
    hjb_geometry: GeometryProtocol | None
    fp_geometry: GeometryProtocol | None
    # What the constructor writes through `_hold`, which a type checker does not read as an assignment
    T: float
    Nt: int
    dt: float
    tSpace: NDArray
    components: MFGComponents
    source_term_hjb: Callable[..., Any]
    source_term_fp: Callable[..., Any]
    nonlocal_operator: Any
    state_penalty: Callable[..., Any]
    state_penalty_scale: float
    spatial_bounds: tuple[tuple[float, float], ...]
    dimension: int
    spatial_shape: tuple[int, ...]
    num_spatial_points: Any
    collocation_points: Any
    mesh_data: Any
    graph_data: Any
    geometry_projector: GeometryProjector
    m_initial: NDArray
    initial_mass: float
    initial_mass_measure: str
    is_custom: bool
    solver_compatible: list[str]
    solver_recommendations: dict[str, str]
    _v1_inputs: dict[str, Any]
    _v1_model: Model
    _v1_conditions: Conditions
    _volatility: float | NDArray | Callable[..., Any]
    _volatility_kind: str
    _given_diffusion: bool
    _coupling_energy: EnergyFunctional
    _terminal_energy: EnergyFunctional
    _declared_coupling_cost: CouplingCost
    _declared_terminal_coupling: CouplingCost
    _hamiltonian: Any
    _lagrangian: Any

    def __init__(
        self,
        # === The model/domain/conditions form ===
        model: Any | None = None,  # Model instance (game rules)
        domain: GeometryProtocol | None = None,  # Spatial geometry
        conditions: Any | None = None,  # Conditions instance (time + IC/TC)
        constraints: list | None = None,  # Refused when given: no solve reads it
        # === The components= form ===
        # A grid the constructor builds
        spatial_bounds: list[tuple[float, float]] | None = None,
        spatial_discretization: list[int] | None = None,
        # A geometry
        geometry: GeometryProtocol | None = None,
        # The same geometry, once for each solver
        hjb_geometry: GeometryProtocol | None = None,
        fp_geometry: GeometryProtocol | None = None,
        # Time domain
        T: float | None = None,
        Nt: int | None = None,
        time_domain: tuple[float, int] | None = None,  # Alternative to T/Nt
        # volatility= is Sigma, diffusion= is A = 1/2 Sigma Sigma^T
        diffusion: float | NDArray[np.floating] | Callable | None = None,  # PDE diffusion A
        volatility: float | NDArray[np.floating] | Callable | None = None,  # SDE volatility Sigma
        volatility_kind: str | None = None,  # "field" | "tensor"; required for an array
        drift: float | NDArray[np.floating] | Callable | None = None,  # Refused when given
        # The rest
        components: MFGComponents | None = None,
        suppress_warnings: bool = False,
        *,
        source_term_hjb: Callable | None = None,
        source_term_fp: Callable | None = None,
        nonlocal_operator: Any | None = None,
        state_penalty: Callable | None = None,
        state_penalty_scale: float = 1.0,
    ) -> None:
        """
        Two forms, which do not mix:

        - ``MFGProblem(model=, domain=, conditions=, Nt=)``: a ``Model`` (the Hamiltonian, the volatility), a geometry
          and a ``Conditions`` (T, the initial and terminal conditions). All three are required, and Nt.
        - ``MFGProblem(components=, ...)``: an ``MFGComponents`` (the Hamiltonian or a Lagrangian, the initial and
          terminal conditions), with ``geometry=`` or ``spatial_bounds=``, the volatility and the time domain as
          arguments. The components are required.

        Either form takes source_term_hjb, source_term_fp, nonlocal_operator, state_penalty and state_penalty_scale.

        Args:
            model: A ``Model``
            domain: The geometry
            conditions: A ``Conditions``
            spatial_bounds: One (min, max) pair per dimension of a grid the constructor builds.
                Example: [(0, 1), (0, 1)]
            spatial_discretization: Interval count per dimension of that grid (Nx); it has Nx + 1 points per axis.
                Default 51 per dimension. Example: [50, 50] for a 51×51 grid
            geometry: The geometry, a grid, a mesh, an implicit domain or a network. With neither it nor
                spatial_bounds, the domain is [0, 1] with 51 intervals, with a warning
            hjb_geometry, fp_geometry: In place of geometry=, and only as the same object for both. Two geometries
                raise NotImplementedError, even two built alike: no solver reads the second one, or resamples between
                the two. To resample between two grids, use ``GeometryProjector``
            T, Nt, time_domain: The horizon and the number of time steps, an integer of at least 1, or both as the
                tuple (T, Nt). In the components= form the defaults are 1.0 and 51
            volatility: The SDE volatility Sigma in dX = alpha dt + Sigma dW, in the Ito sense. Held as supplied on
                ``problem.volatility``; the PDE diffusion A = 1/2 Sigma Sigma^T is derived from it on
                ``problem.diffusion``.
                - None (and no diffusion=): deterministic, Sigma = 0. Not with model=, where the `Model` holds the
                  volatility and its default
                - float: constant isotropic sigma
                - ndarray: needs ``volatility_kind`` -- there is no default
                - Callable: state-dependent Sigma(t, x, m)
                Mutually exclusive with diffusion=
            volatility_kind: How an array volatility (or an array diffusion=) is read:
                ``"field"`` -- isotropic per-point sigma, shape ``spatial_shape``, or ``(Nt + 1, *spatial_shape)``
                with one row per time level;
                ``"tensor"`` -- trailing ``(d, k)`` axes are the noise matrix, constant ``(d, k)`` or
                ``(*spatial_shape, d, k)``. Required for an array, refused for a scalar. A ``(d, d)`` tensor and a d x
                d field have the same shape, which is why the library does not guess
            diffusion: The PDE diffusion A (D = sigma^2/2 in the scalar case). Converted to the volatility it implies
                -- sqrt(2D), or for a tensor the symmetric square root of 2A -- so ``problem.volatility`` is always
                Sigma. Same types as volatility=, with the same ``volatility_kind`` rule for an array. Mutually
                exclusive with volatility=
            constraints: Refused when given: no solve reads it
            drift: Refused when given: no solver reads a problem-level drift. The refusal names the routes that take
                one
            components: An ``MFGComponents``
            suppress_warnings: Skip the computational-feasibility check, which runs only when the library builds the
                grid itself, from spatial_bounds= or the default domain. True is refused on a geometry or a network,
                where nothing reads it
            source_term_hjb, source_term_fp: Source terms ``S(t, x, v, m)`` on the right-hand sides of the HJB and FP
                equations. A positive source_term_hjb is a cost: it raises u, and repels
            nonlocal_operator: An integro-differential term J[v]: a matrix or a LinearOperator, which ``@`` applies to u
                as the HJB solver is handed it, one entry per point; on a grid these are its nodes, in C order
            state_penalty, state_penalty_scale: A soft wall ``state_penalty(x)``, a cost, positive where the region is
                expensive, and the factor that multiplies it. It is composed into H's potential when the problem is
                built

        Examples:
            # The model/domain/conditions form
            H = SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0), coupling=lambda m: m)
            grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[51], boundary_conditions=no_flux_bc(dimension=1))
            problem = MFGProblem(
                model=Model(hamiltonian=H, volatility=0.3),
                domain=grid,
                conditions=Conditions(m_initial=lambda x: 1.0 + 0 * x[0], u_terminal=lambda x: x[0] ** 2, T=1.0),
                Nt=50,
            )

            # The components= form
            components = MFGComponents(
                hamiltonian=H, m_initial=lambda x: 1.0 + 0 * x[0], u_terminal=lambda x: x[0] ** 2
            )
            problem = MFGProblem(geometry=grid, components=components, volatility=0.3, T=1.0, Nt=50)
            problem = MFGProblem(spatial_bounds=[(0, 1)], spatial_discretization=[50], components=components, Nt=50)

            # A volatility that depends on the state, and one with a value per point
            problem = MFGProblem(geometry=grid, components=components, volatility=lambda t, x, m: 0.1 * (1 + m))
            sigma = np.where(np.linspace(0, 1, 51) < 0.5, 0.1, 0.5)
            problem = MFGProblem(geometry=grid, components=components, volatility=sigma, volatility_kind="field")
        """
        import warnings

        # === The model/domain/conditions form ===
        from mfgarchon.core.model import Conditions as _Conditions
        from mfgarchon.core.model import Model as _Model

        _new_api = model is not None or domain is not None or conditions is not None
        if _new_api:
            # Validate all three are provided
            if model is None or domain is None or conditions is None:
                _missing = [
                    n for n, v in [("model", model), ("domain", domain), ("conditions", conditions)] if v is None
                ]
                raise ValueError(
                    f"MFGProblem(model=, domain=, conditions=) requires all three. Missing: {', '.join(_missing)}"
                )
            if not isinstance(model, _Model):
                raise TypeError(f"model must be a Model instance, got {type(model).__name__}")
            if not isinstance(conditions, _Conditions):
                raise TypeError(f"conditions must be a Conditions instance, got {type(conditions).__name__}")

            # Nt is allowed beside the three: ``solve(Nt=)`` can override it
            _legacy_params = {
                n: v
                for n, v in [
                    ("geometry", geometry),
                    ("spatial_bounds", spatial_bounds),
                    ("spatial_discretization", spatial_discretization),
                    ("diffusion", diffusion),
                    ("volatility", volatility),
                    ("volatility_kind", volatility_kind),
                    ("T", T),
                    ("time_domain", time_domain),
                    ("components", components),
                ]
                if v is not None
            }
            if _legacy_params:
                raise ValueError(
                    f"Cannot mix the model/domain/conditions form with legacy parameters. "
                    f"Got legacy parameters: {', '.join(_legacy_params.keys())}"
                )

            # Every input this form was given beside model, domain, conditions and Nt, as given: the one record the
            # rebuilds read (`_rebuilt`), so solve(Nt=) and with_* do not drop what the constructor accepted.
            self._hold(
                "_v1_inputs",
                {
                    "source_term_hjb": source_term_hjb,
                    "source_term_fp": source_term_fp,
                    "nonlocal_operator": nonlocal_operator,
                    "state_penalty": state_penalty,
                    "state_penalty_scale": state_penalty_scale,
                },
            )

            # From here on the two forms are one
            geometry = domain
            volatility = model.volatility
            volatility_kind = model.volatility_kind
            T = conditions.T
            if Nt is None:
                raise ValueError(
                    "Nt (time discretization) is required. "
                    "Pass Nt= to MFGProblem() or use problem.solve(Nt=...).\n"
                    "  MFGProblem(model=..., domain=..., conditions=..., Nt=50)"
                )
            # A Model given a Lagrangian is not assembled in this form (#2429). The components= form derives a
            # Hamiltonian from one.
            if model.lagrangian is not None:
                raise NotImplementedError(
                    "Automatic Legendre transform from Lagrangian to Hamiltonian is not yet implemented in the "
                    "model/domain/conditions form (#2429): give Model(hamiltonian=...), or give a SeparableLagrangian "
                    "to MFGComponents(lagrangian=...), which derives H from it."
                )
            # Built here, so they are the problem's own. The one deriver marks them as built from a Model, whose
            # coupling costs and volatility they hold no field for
            components = MFGComponents(
                hamiltonian=model.hamiltonian,
                u_terminal=conditions.u_terminal,
                m_initial=conditions.m_initial,
            )
            # For solve() and the with_* methods
            self._hold("_v1_model", model)
            self._hold("_v1_conditions", conditions)
        else:
            self._hold("_v1_model", None)
            self._hold("_v1_conditions", None)
            self._hold("_v1_inputs", {})
            if isinstance(components, _ComponentsBuiltFromAModel):
                raise ValueError(
                    "MFGProblem(components=...) was given the components a model/domain/conditions problem's construction "
                    "built from its Model and Conditions (#3028). They hold no field for that Model's coupling_cost, "
                    "terminal_coupling, volatility, volatility_kind or discount_rate, and a problem built from them reads none of these "
                    "from them. Build it from the inputs that problem was given: MFGProblem(model=..., domain=..., "
                    "conditions=...) with its Model, domain and Conditions."
                )
            # The problem's own copy: the constructor writes into it and never into the caller's object
            components = own_copy_for_a_problem(components)

        if time_domain is not None:
            if T is not None or Nt is not None:
                raise ValueError("Specify EITHER (T, Nt) OR time_domain, not both")
            T, Nt = time_domain

        # --- volatility= / diffusion=: mutually exclusive ---
        if diffusion is not None and volatility is not None:
            raise ValueError("Specify at most one of: diffusion=, volatility=. Got both.")
        # Which of the two the problem was given, so advice names the one it can take
        self._hold("_given_diffusion", diffusion is not None)
        # An array-like volatility becomes a float array, and a 0-d one a float, before any check reads
        # it: a list would otherwise skip the array validation, and a 0-d array the sign check. A
        # diffusion= array-like needs no such step -- volatility_from_diffusion converts it below.
        if volatility is not None and not callable(volatility):
            volatility = np.asarray(volatility, dtype=float) if np.ndim(volatility) > 0 else float(volatility)
        supplied = volatility if volatility is not None else diffusion
        if volatility_kind is not None:
            if volatility_kind not in ("field", "tensor"):
                raise ValueError(f"volatility_kind must be 'field' or 'tensor', got {volatility_kind!r}.")
            if supplied is None or (not callable(supplied) and np.ndim(supplied) == 0):
                raise ValueError(
                    "volatility_kind says how an ARRAY (or a callable's array output) is read; it was "
                    f"given with {'no' if supplied is None else 'a scalar'} volatility/diffusion, where "
                    "it would be read by nothing."
                )
        if supplied is not None and not callable(supplied) and volatility_kind is None:
            if np.ndim(supplied) > 0:
                raise ValueError(
                    f"An array {'volatility' if volatility is not None else 'diffusion'} of shape "
                    f"{np.shape(supplied)} needs volatility_kind='field' (isotropic per-point) or 'tensor' "
                    "(trailing (d, k) noise matrix). A (d, d) tensor and a d x d spatial field have the "
                    "same shape, and the library does not guess (#2375 ruling 6)."
                )

        # After this block `vola_value` is the SDE volatility Sigma, as supplied or as implied by D.
        if volatility is not None:
            # A scalar 0 is deterministic, and accepted; a negative one is refused. The sign of an array or of a
            # callable's values is not checked.
            if isinstance(volatility, float) and volatility < 0:
                raise ValueError(
                    f"volatility (the SDE volatility) must be >= 0, got {volatility}. "
                    "Use volatility=0 for deterministic dynamics."
                )
            vola_value = volatility
        elif diffusion is not None:
            # D -> Sigma by the one reverse converter, which refuses a negative D
            from mfgarchon.utils.numerical.volatility import volatility_from_diffusion

            if callable(diffusion):
                _D_callable = bind_user_callable(diffusion, VOLATILITY_SLOTS, role="diffusion")

                def vola_value(t, x, m, *, _D=_D_callable, _kind=volatility_kind):
                    D = _D(t=t, x=x, m=m)
                    kind = _callable_output_kind(D, _kind, self.dimension, _evaluation_shape(x, m))
                    return volatility_from_diffusion(D, kind=kind)
            else:
                vola_value = volatility_from_diffusion(diffusion, kind=volatility_kind)
        else:
            # No physical parameter specified -- deterministic (Sigma = 0)
            vola_value = 0.0

        if T is not None and T <= 0:
            raise ValueError(f"T (time horizon) must be > 0, got {T}.")

        # Set defaults for T, Nt if not provided
        if T is None:
            T = 1.0
        Nt = 51 if Nt is None else checked_time_steps(Nt, type(self).__name__)

        # Held as supplied, a scalar, an array or a callable, and never collapsed to a representative scalar. A consumer
        # that can only use a scalar asks `scalar_volatility(problem.volatility, consumer=...)`, which refuses anything
        # else.
        #
        # The SDE is in the Ito sense. For a drift derived in the Stratonovich sense with a sigma that depends on x,
        # pass alpha_Ito = alpha_Strat + (1/2) sigma * d_x sigma: the library adds no correction.
        self._hold("_volatility", vola_value)
        if callable(vola_value):  # bound at acceptance, by the one writer of the caches
            bound_attribute(self, "_volatility", VOLATILITY_SLOTS, role="volatility")
        self._hold("_volatility_kind", volatility_kind)

        # The terms beyond the classical system:
        #   HJB: -du/dt + rho u + H(t, x, Du, m) - (sigma^2/2) Lap u = S_hjb(t, x, v, m)
        #   FP:   dm/dt - (sigma^2/2) Lap m + div(m alpha*) = S_fp(t, x, v, m)
        # A source is handed one level of the density, not the (Nt+1, Nx) trajectory: the HJB's the level its step reads
        # (`compose_hjb_source`), the FP's the level at its t (`compose_fp_source`). A positive source_term_hjb is a
        # cost, the sign of `potential` and `coupling`: for a repulsive coupling F[m] write source_term_hjb = +gamma *
        # dF/dm.
        self._hold("source_term_hjb", source_term_hjb)
        self._hold("source_term_fp", source_term_fp)
        # Bound at acceptance, so a signature that cannot be matched is refused here
        for name in ("source_term_hjb", "source_term_fp"):
            if getattr(self, name) is not None:
                bound_attribute(self, name, SOURCE_TERM_SLOTS, role=name)
        self._hold("nonlocal_operator", nonlocal_operator)
        # A soft wall: `state_penalty(x)` is a cost, positive where the region is expensive. It depends on neither alpha
        # nor u, so it is a potential and is composed into H's potential V below, `state_penalty_scale` times.
        self._hold("state_penalty", state_penalty)
        self._hold("state_penalty_scale", float(state_penalty_scale))

        # None unless a mode below sets it
        self._hold("geometry", None)
        self._hold("hjb_geometry", None)
        self._hold("fp_geometry", None)
        self._hold("spatial_shape", None)
        self._hold("geometry_projector", None)  # set below where hjb_geometry= and fp_geometry= are given
        self._hold("solver_compatible", {})
        self._hold("solver_recommendations", {})

        if hjb_geometry is not None and fp_geometry is not None:
            # One geometry for each solver
            if geometry is not None:
                raise ValueError(
                    "Specify EITHER 'geometry' (unified) OR ('hjb_geometry', 'fp_geometry') (dual), not both"
                )
            # Two different geometries are refused: every solver reads `self.geometry`, which holds the HJB one, and
            # nothing resamples between the two, so the FP equation would be solved on the HJB grid with no error.
            # `GeometryProjector` itself works and can be used directly.
            if not _same_geometry(hjb_geometry, fp_geometry):
                raise NotImplementedError(
                    "MFGProblem(hjb_geometry=..., fp_geometry=...) requires the SAME geometry "
                    "object for both (Issue #1765). Two geometries are accepted and a "
                    "GeometryProjector is built, but no solver reads it -- the FP solve would run "
                    "on the HJB grid and return a result that looks like what you asked for.\n"
                    "  - Same discretisation for both? Pass `geometry=` once, or bind one object "
                    "to both names.\n"
                    "  - Genuinely want two resolutions? Drive it yourself:\n"
                    "      from mfgarchon.operators import GeometryProjector\n"
                    "      projector = GeometryProjector(hjb_geometry=a, fp_geometry=b)\n"
                    "      m_on_fp = projector.project_hjb_to_fp(m_on_hjb)\n"
                    "This compares identity, not equality: three attempts at deciding whether two "
                    "separately-built geometries describe the same discretisation each shipped a "
                    "wrong answer, and over-refusing is recoverable in one edit where a silent "
                    "wrong answer is not."
                )

            # One object for both is the same as geometry=, and is let through
            final_hjb_geometry = hjb_geometry
            final_fp_geometry = fp_geometry
            from mfgarchon.operators import GeometryProjector

            self._hold(
                "geometry_projector",
                GeometryProjector(hjb_geometry=hjb_geometry, fp_geometry=fp_geometry, projection_method="auto"),
            )
        elif hjb_geometry is not None or fp_geometry is not None:
            raise ValueError("If using dual geometries, both 'hjb_geometry' AND 'fp_geometry' must be specified")
        elif geometry is not None:
            final_hjb_geometry = geometry
            final_fp_geometry = geometry
        else:
            # Neither: the mode detection decides
            final_hjb_geometry = None
            final_fp_geometry = None

        geometry_for_detection = final_hjb_geometry if final_hjb_geometry is not None else geometry
        mode = self._detect_init_mode(spatial_bounds=spatial_bounds, geometry=geometry_for_detection)
        self._refuse_unread_inputs(
            mode,
            constraints=constraints,
            drift=drift,
            suppress_warnings=suppress_warnings,
            spatial_discretization=spatial_discretization,
        )

        if mode == "nd_grid":
            # A grid from spatial_bounds=
            self._init_grid(
                spatial_bounds,
                spatial_discretization,
                T,
                Nt,
                suppress_warnings,
                components.boundary_conditions if components is not None else None,
            )

        elif mode == "geometry":
            # A geometry
            self._init_geometry(
                final_hjb_geometry,
                T,
                Nt,
            )
            # Both names hold it
            if self.geometry_projector is not None:
                self._hold("hjb_geometry", final_hjb_geometry)
                self._hold("fp_geometry", final_fp_geometry)

        elif mode == "default":
            # The default: [0, 1] with 51 intervals, 52 points
            warnings.warn(
                "No spatial domain specified. Using default 1D domain: [0, 1] with 51 intervals.",
                UserWarning,
                stacklevel=2,
            )
            self._init_grid(
                [(0.0, 1.0)],
                [51],
                T,
                Nt,
                suppress_warnings,
                components.boundary_conditions if components is not None else None,
            )

        else:
            raise ValueError(f"Unknown initialization mode: {mode}")

        # Both names hold self.geometry where geometry= was given
        if self.hjb_geometry is None:
            self._hold("hjb_geometry", getattr(self, "geometry", None))
            self._hold("fp_geometry", getattr(self, "geometry", None))

        # The problem's own copy, made above in the components= form, and built by the model/domain/conditions form
        self._hold("components", components)
        self._hold("is_custom", components is not None)
        if self.is_custom and self.components is not None:
            self._refuse_retired_parameter_keys(self.components.parameters)

        self.u_terminal: NDArray  # Terminal condition u(T, x)
        self.m_initial: NDArray  # Initial density m(0, x)

        # Every piece of state the construction derives from its inputs, by the one deriver an unpickled or copied
        # problem calls too, before anything reads it. A components BC on a network, which no network solver reads, is
        # refused by its owner below rather than dropped.
        unwalled = self._derive_what_the_routes_read()
        if self.is_network:
            self.get_boundary_conditions()

        self._initialize_functions()

        # The composed H is what the solvers read, so it is checked against the H before the wall
        self._refuse_a_hamiltonian_whose_reads_disagree(unwalled)

        # Off a grid the HJB solver binds F and G as declared. Held before the bindings, since the one binding check
        # reads them.
        self._hold("_declared_coupling_cost", None if self._v1_model is None else self._v1_model.coupling_cost)
        self._hold("_declared_terminal_coupling", None if self._v1_model is None else self._v1_model.terminal_coupling)
        # The coupling cost F and the terminal coupling G, each bound once to this problem's nodes and measure
        self._hold("_coupling_energy", self._bind_cost("coupling_cost"))
        self._hold("_terminal_energy", self._bind_cost("terminal_coupling"))
        # An energy handed in as a source, as create_lions_source returns it, is compared with this problem's measure as
        # a binding is, once the problem holds its geometry
        for name in ("source_term_hjb", "source_term_fp"):
            energy = energy_a_source_reads(getattr(self, name))
            if energy is not None:
                self._refuse_an_energy_not_on_this_measure(
                    energy,
                    f"MFGProblem({name}=create_lions_source(energy))",
                    "the energy",
                    "build the energy on this problem's grid, or give its specification as Model(coupling_cost=...)",
                )

        # The owner's reads that need F and G bound: the costs, and what takes v, at the terminal value the first
        # iteration hands.
        if self.geometry is not None:
            from mfgarchon.geometry.grids.tensor_grid import repeated_nodes
            from mfgarchon.utils.validation.functions import (
                _refuse_a_non_finite_source,
                _refuse_two_values_at_a_repeated_node,
            )

            _refuse_a_non_finite_source(self, after_binding=True)
            nodes = repeated_nodes(self.geometry)
            if nodes is not None:  # Arrays alone: no function of x, t, m, p or v is called
                held = {"u_terminal": self.get_u_terminal(), "m_initial": self.get_m_initial()}
                _refuse_two_values_at_a_repeated_node(
                    nodes, held | {"volatility": self.volatility}, self.volatility_kind, self.T
                )

        if self.is_custom:
            self._validate_hamiltonian_components()

        self._detect_solver_compatibility()

        # `_inputs_some_route_refuses` compares the components' boundary conditions with these
        self._hold(_BOUNDARY_CONDITIONS_AS_BUILT, self._components_boundary_conditions())
        # What the routes read is what the build made: every object the problem holds is held, and marked
        hold_what_it_holds(self)

    def _init_grid(
        self,
        spatial_bounds: list[tuple[float, float]],
        spatial_discretization: list[int] | None,
        T: float,
        Nt: int,
        suppress_warnings: bool,
        boundary_conditions: BoundaryConditions | None = None,
    ) -> None:
        """
        Build a ``TensorProductGrid`` and hold its attributes: the ``spatial_bounds=`` and the default-domain paths.

        The grid carries the components' boundary conditions when they are given, and the problem's BC owner reads
        them there; otherwise no-flux.

        Args:
            spatial_bounds: One (min, max) pair per dimension.
            spatial_discretization: Interval count per dimension (Nx); the grid has Nx + 1 points per axis. None is 51
                intervals per dimension.
            T: Terminal time.
            Nt: Number of time intervals.
            suppress_warnings: Skip the computational-feasibility check.
            boundary_conditions: The components' boundary conditions, or None.
        """
        if not spatial_bounds:
            raise ValueError("spatial_bounds must be a non-empty list of (min, max) tuples")

        dimension = len(spatial_bounds)

        if spatial_discretization is None:
            spatial_discretization = [51] * dimension
        elif len(spatial_discretization) != dimension:
            raise ValueError(
                f"spatial_discretization must have {dimension} elements (one per dimension), "
                f"got {len(spatial_discretization)}"
            )

        from mfgarchon.geometry import TensorProductGrid
        from mfgarchon.geometry.boundary import no_flux_bc

        Nx_points = [n + 1 for n in spatial_discretization]
        geometry = TensorProductGrid(
            bounds=spatial_bounds,
            Nx_points=Nx_points,
            boundary_conditions=boundary_conditions
            if boundary_conditions is not None
            else no_flux_bc(dimension=dimension),
        )

        self._hold("geometry", geometry)

        self._hold("dimension", geometry.dimension)

        self._hold("spatial_bounds", _as_pairs(spatial_bounds))

        # The geometry owns the grid shape
        self._hold("spatial_shape", tuple(geometry.get_grid_shape()))

        self._hold("T", T)
        self._hold("Nt", Nt)
        self._hold("dt", T / Nt)
        self._hold("tSpace", np.linspace(0, T, Nt + 1, endpoint=True))

        if not suppress_warnings:
            self._check_computational_feasibility()

    def _check_computational_feasibility(self) -> None:
        """Warn where the dimension is above 4, or the space-time grid has more than 10 million points."""
        import warnings

        MAX_PRACTICAL_DIMENSION = 4
        MAX_TOTAL_GRID_POINTS = 10_000_000  # 10 million

        total_spatial_points = int(np.prod(self.spatial_shape))
        total_points = total_spatial_points * (self.Nt + 1)
        memory_mb = total_points * 8 / (1024**2)  # float64

        if self.dimension > MAX_PRACTICAL_DIMENSION:
            warnings.warn(
                f"\n{'=' * 80}\n"
                f"HIGH DIMENSION WARNING\n"
                f"{'=' * 80}\n"
                f"Problem dimension: {self.dimension}D\n"
                f"Practical limit for grid-based FDM: {MAX_PRACTICAL_DIMENSION}D\n"
                f"\n"
                f"Grid-based methods scale as O(N^d), becoming impractical for high dimensions.\n"
                f"Your problem will require:\n"
                f"  - Spatial points: {total_spatial_points:,}\n"
                f"  - Total points (space × time): {total_points:,}\n"
                f"  - Estimated memory: {memory_mb:,.1f} MB per array\n"
                f"\n"
                f"RECOMMENDATION:\n"
                f"For dimension > {MAX_PRACTICAL_DIMENSION}, consider alternative methods:\n"
                f"  - Particle-based collocation methods (algorithms/particle_collocation)\n"
                f"  - Network MFG formulations (for very high dimensions)\n"
                f"  - Dimension reduction techniques\n"
                f"\n"
                f"To suppress this warning: MFGProblem(..., suppress_warnings=True)\n"
                f"{'=' * 80}",
                UserWarning,
                stacklevel=3,
            )
        elif total_points > MAX_TOTAL_GRID_POINTS:
            warnings.warn(
                f"\n{'=' * 80}\n"
                f"MEMORY WARNING\n"
                f"{'=' * 80}\n"
                f"Problem requires {total_points:,} grid points ({memory_mb:,.1f} MB per array).\n"
                f"This may cause memory issues on typical machines.\n"
                f"\n"
                f"Consider:\n"
                f"  - Reducing spatial discretization\n"
                f"  - Reducing time steps\n"
                f"  - Using sparse storage methods\n"
                f"\n"
                f"To suppress this warning: MFGProblem(..., suppress_warnings=True)\n"
                f"{'=' * 80}",
                UserWarning,
                stacklevel=3,
            )

    def _refuse_unread_inputs(
        self,
        mode: str,
        *,
        constraints: list | None,
        drift: Any,
        suppress_warnings: bool,
        spatial_discretization: list[int] | None,
    ) -> None:
        """Refuse an input no solve on this construction would read, by name. An input read on one route and dropped
        on another is refused on the route that drops it."""
        from mfgarchon.core.model import UNREAD_DRIFT

        if drift is not None:
            raise ValueError(f"MFGProblem(drift=...) is refused. {UNREAD_DRIFT}")
        if constraints is not None:
            raise ValueError("MFGProblem(constraints=...) is refused: no solve reads it (#2678).")
        if self.state_penalty is None and self.state_penalty_scale != 1.0:
            raise ValueError(
                "MFGProblem(state_penalty_scale=...) is refused with no state_penalty=: it multiplies that penalty, and "
                "nothing else reads it (#2678)."
            )
        if suppress_warnings and mode == "geometry":
            raise ValueError(
                f"MFGProblem(suppress_warnings=True) is refused on a {mode} (#2678). It skips the "
                "computational-feasibility check, which runs only when the library builds the grid itself, from "
                "spatial_bounds= or the default domain, so nothing reads it here."
            )
        if spatial_discretization is not None and mode != "nd_grid":
            raise ValueError(
                f"MFGProblem(spatial_discretization=...) is refused on {_MODE_NAMES[mode]} (#2678): it sets the points of "
                "a grid built from spatial_bounds=, so nothing reads it here."
            )

    def _detect_init_mode(
        self,
        spatial_bounds: list[tuple[float, float]] | None,
        geometry: GeometryProtocol | None,
    ) -> str:
        """
        Which of the three constructions the arguments ask for: "nd_grid" (spatial_bounds=), "geometry" or, with
        neither, "default". Both at once raise ValueError.
        """
        mode_indicators = {
            "nd_grid": spatial_bounds is not None,
            "geometry": geometry is not None,
        }

        num_modes = sum(mode_indicators.values())

        if num_modes == 0:
            return "default"
        elif num_modes > 1:
            specified = [k for k, v in mode_indicators.items() if v]
            raise ValueError(
                f"Ambiguous initialization: Multiple modes specified: {specified}\n"
                f"Provide ONLY ONE of:\n"
                f"  - spatial_bounds (for n-D grid mode)\n"
                f"  - geometry (for complex geometry mode, a network geometry among them)"
            )
        else:
            for mode, is_set in mode_indicators.items():
                if is_set:
                    return mode

        return "default"

    def _init_geometry(
        self,
        geometry: GeometryProtocol,
        T: float,
        Nt: int,
    ) -> None:
        """
        Hold the geometry and what is read off it: a grid, a mesh, an implicit domain, a network, or any other object
        implementing GeometryProtocol.

        Args:
            geometry: An object implementing GeometryProtocol
            T, Nt: The time domain
        """
        from mfgarchon.geometry import GeometryProtocol, validate_geometry

        if not isinstance(geometry, GeometryProtocol):
            raise TypeError(
                f"geometry must implement GeometryProtocol, got {type(geometry)}. "
                "Use a TensorProductGrid, a mesh, an implicit domain or a network."
            )

        validate_geometry(geometry)

        self._hold("geometry", geometry)
        self._hold("dimension", geometry.dimension)

        self._hold("T", T)
        self._hold("Nt", Nt)
        self._hold("dt", T / Nt)
        self._hold("tSpace", np.linspace(0, T, Nt + 1, endpoint=True))

        from mfgarchon.geometry import GeometryType

        if geometry.geometry_type == GeometryType.CARTESIAN_GRID:
            # A TensorProductGrid, or another grid the protocol admits: its own configuration
            config = geometry.get_problem_config()

            self._hold("num_spatial_points", config["num_spatial_points"])
            self._hold("spatial_shape", config["spatial_shape"])
            self._hold("spatial_bounds", _as_pairs(config["spatial_bounds"]))

        elif geometry.geometry_type == GeometryType.UNSTRUCTURED_MESH:
            # An unstructured mesh. One another problem holds is read, not generated again, so it is not written; its
            # parameters cannot change, so its mesh data is theirs. Any other mesh's `generate_mesh()` runs now, and
            # gives the mesh of its parameters as last assigned. Its element volumes are filled here, where `MeshData`'s
            # table has a formula, so no read after the build writes them
            mesh = cast("UnstructuredMesh", geometry)
            mesh_data = mesh.mesh_data if writes_refused(mesh) and mesh.mesh_data is not None else mesh.generate_mesh()
            if mesh_data.element_volumes is None and mesh_data.has_a_volume_formula():
                mesh_data.compute_element_volumes()
            self._hold("mesh_data", mesh_data)
            self._hold("collocation_points", self.mesh_data.vertices)
            self._hold("num_spatial_points", len(self.collocation_points))

            self._hold("spatial_shape", (self.num_spatial_points,))
            self._hold("spatial_bounds", None)

        elif geometry.geometry_type == GeometryType.IMPLICIT:
            # A point cloud from a signed distance function
            self._hold("num_spatial_points", geometry.num_spatial_points)
            self._hold("collocation_points", geometry.get_spatial_grid())
            self._hold("spatial_shape", (self.num_spatial_points,))
            self._hold("spatial_bounds", geometry.get_bounding_box())

        elif geometry.geometry_type in (GeometryType.MAZE, GeometryType.NETWORK):
            # A graph
            config = geometry.get_problem_config()
            self._hold("num_spatial_points", config["num_spatial_points"])
            self._hold("collocation_points", geometry.get_spatial_grid())
            self._hold("spatial_shape", config["spatial_shape"])
            self._hold("spatial_bounds", _as_pairs(config.get("spatial_bounds")))

            if "graph_data" in config:
                self._hold("graph_data", config["graph_data"])

        else:
            # Any other GeometryProtocol object: its bounds, where its configuration gives them
            config = geometry.get_problem_config()
            self._hold("num_spatial_points", config["num_spatial_points"])
            self._hold("collocation_points", geometry.get_spatial_grid())
            self._hold("spatial_shape", config["spatial_shape"])
            self._hold("spatial_bounds", _as_pairs(config.get("spatial_bounds")))

    # === The geometry's type ===

    @property
    def domain_type(self) -> str:
        """Domain type derived from geometry.

        Returns a string classification of the domain:
        - ``"grid"`` for Cartesian tensor-product grids
        - ``"mesh"`` for unstructured 2D/3D meshes
        - ``"implicit"`` for implicit/SDF-based domains
        - ``"network"``, ``"maze"``, ``"custom"`` for other geometry types
        """
        from mfgarchon.geometry import GeometryType

        gt = self.geometry.geometry_type
        if gt == GeometryType.CARTESIAN_GRID:
            return "grid"
        elif gt == GeometryType.UNSTRUCTURED_MESH:
            return "mesh"
        elif gt == GeometryType.IMPLICIT:
            return "implicit"
        else:
            return str(gt.value)

    @property
    def is_network(self) -> bool:
        """
        Whether the geometry is a network.

        Example:
            >>> from mfgarchon import Conditions, MFGProblem, Model
            >>> from mfgarchon.extensions.topology import NetworkHamiltonian
            >>> from mfgarchon.geometry.graph.network_geometry import GridNetwork
            >>> problem = MFGProblem(
            ...     model=Model(hamiltonian=NetworkHamiltonian()),
            ...     domain=GridNetwork(width=5, height=5),
            ...     conditions=Conditions(m_initial=lambda x: 1 / 25, u_terminal=lambda x: 0.0, T=1.0),
            ...     Nt=10,
            ... )
            >>> problem.is_network
            True
        """
        return self.domain_type == "network"

    @property
    def is_cartesian(self) -> bool:
        """
        Whether the geometry is a Cartesian grid.
        """
        return self.domain_type == "grid"

    @property
    def is_implicit(self) -> bool:
        """
        Whether the geometry is an implicit domain.
        """
        return self.domain_type == "implicit"

    # === The volatility and the diffusion ===

    @property
    def volatility(self) -> float | np.ndarray | Callable:
        """The SDE volatility Sigma, as supplied: a float, an array, or a callable Sigma(t, x, m).

        Never collapsed to a scalar. A consumer that can only use a scalar calls
        ``scalar_volatility(problem.volatility, consumer=...)``, which refuses an array or a callable.
        """
        return self._volatility

    @property
    def volatility_kind(self) -> str | None:
        """How an array volatility is read: ``"field"``, ``"tensor"``, or ``None`` for a scalar."""
        return self._volatility_kind

    @property
    def discount_rate(self) -> float | Callable | None:
        """``Model.discount_rate``, a number or a function of t and x. None for a problem with no
        discount, which a rate of 0 is, and for one not built from a ``Model``. `discount_rate_at` evaluates it."""
        model = self.__dict__.get("_v1_model")
        return None if model is None else read_discount_rate(model.discount_rate)

    @property
    def diffusion(self) -> float | np.ndarray | Callable:
        """The PDE diffusion A = 1/2 Sigma Sigma^T, derived by the one converter.

        Same form as ``volatility``: a float (D = sigma^2/2), an array read under
        ``volatility_kind``, or a callable A(t, x, m). For one scalar D, a consumer calls
        ``diffusion_from_volatility(scalar_volatility(problem.volatility, consumer=...))``.
        """
        from mfgarchon.utils.numerical.volatility import diffusion_from_volatility

        volatility, kind = self._volatility, self._volatility_kind
        if callable(volatility):
            bound = bound_attribute(self, "_volatility", VOLATILITY_SLOTS, role="volatility")

            def diffusion(t, x, m):
                value = bound(t=t, x=x, m=m)
                output_kind = _callable_output_kind(value, kind, self.dimension, _evaluation_shape(x, m))
                return diffusion_from_volatility(value, kind=output_kind)

            return diffusion
        return diffusion_from_volatility(volatility, kind=kind)

    # === The Hamiltonian ===

    @property
    def hamiltonian_class(self) -> Any | None:
        """
        The Hamiltonian the solvers read, a ``HamiltonianBase``: the one the problem was given, or derived from its
        Lagrangian, with the soft wall composed into its potential.

        It is called as ``H(t, x, p, m)``, and so are its derivatives ``dp`` and ``dm`` and its ``optimal_control``.
        """
        return self._hamiltonian

    @property
    def lagrangian_class(self) -> Any | None:
        """The Lagrangian a route may price beside the problem's Hamiltonian, as the one derivation decides it
        (`derive_the_hamiltonian_and_lagrangian`): for a separable game as the library ships it, the
        ``SeparableLagrangian`` built on the Hamiltonian's control cost, potential and coupling; the
        ``LagrangianBase`` the problem was given, where its Hamiltonian is the owner's step over its own ``__call__``
        and box; otherwise ``None``. It is not, in general, the object the problem was given."""
        return self._lagrangian

    # === The time grid ===

    @property
    def Nt_points(self) -> int:
        """
        Number of time grid points, Nt + 1: Nt counts the intervals.
        """
        return self.Nt + 1

    # === For internal use: external code reads the geometry ===

    def _get_domain_length(self) -> float | None:
        """Length of a 1-D problem's domain."""
        if self.geometry is not None and self.dimension == 1:
            bounds = self.geometry.get_bounds()
            if bounds is not None:
                return float(bounds[1][0] - bounds[0][0])
        return None

    def _get_num_intervals(self) -> int | None:
        """Number of intervals of a 1-D problem's grid."""
        if self.geometry is not None and self.dimension == 1:
            return self.geometry.num_spatial_points - 1
        return None

    def _get_spatial_grid_internal(self) -> np.ndarray | None:
        """The geometry's spatial grid."""
        if self.geometry is not None:
            return self.geometry.get_spatial_grid()
        return None

    # === PDE coefficients ===

    def get_diffusion_coefficient_field(
        self,
        override: float | np.ndarray | Callable | None = None,
        *,
        field_name: str = "diffusion",
        dimension: int | None = None,
    ) -> Any:
        """
        Get a CoefficientField that evaluates the volatility, scalar, array or callable.

        What it wraps is the volatility Sigma, not the diffusion, whatever this method's name says: the evaluated
        value goes through ``diffusion_from_volatility``.

        A per-solve ``override`` (the volatility a solver receives) wins; otherwise ``self.volatility``, as supplied.

        Args:
            override: Per-solve volatility override (a solver's ``volatility`` argument, already resolved to a scalar
                or a ``field`` kind). ``None`` uses ``self.volatility``.
            field_name: Name used in CoefficientField diagnostics (default ``"diffusion"``; solvers pass
                ``"volatility"``).
            dimension: Spatial dimension for array/spatiotemporal extraction; defaults to ``self.dimension``.

        Returns:
            CoefficientField wrapping the resolved volatility

        Example:
            >>> volatility = problem.get_diffusion_coefficient_field()
            >>> sigma_at_t = volatility.evaluate_at(
            ...     timestep_idx=5,
            ...     grid=x_coords,
            ...     density=m,
            ...     dt=problem.dt
            ... )
        """
        from mfgarchon.utils.pde_coefficients import CoefficientField

        return CoefficientField(
            field=override if override is not None else self._volatility,
            default_value=0.0,  # read only when `field` is None, which it never is here
            field_name=field_name,
            dimension=self.dimension if dimension is None else dimension,
            n_time_levels=self.Nt + 1,
        )

    def has_state_dependent_coefficients(self) -> bool:
        """
        Whether the volatility is a callable, which a solver evaluates again at each time step.
        """
        return callable(self._volatility)

    def __repr__(self) -> str:
        """
        The geometry, the time grid and the volatility, in one line.
        """
        geom_type = type(self.geometry).__name__ if self.geometry else "None"
        dim = self.dimension

        vol = self._volatility
        if callable(vol):
            vol_repr = "<callable>"
        elif np.ndim(vol) != 0:
            vol_repr = f"<array {np.shape(vol)}, {self._volatility_kind}>"
        else:
            vol_repr = repr(vol)
        return f"MFGProblem(geometry={geom_type}, dim={dim}, T={self.T}, Nt={self.Nt}, volatility={vol_repr})"

    def __getstate__(self) -> dict[str, Any]:
        """The state without the Hamiltonian and the Lagrangian, which ``__setstate__`` derives again: one composed with a
        soft wall holds a function that pickle cannot name."""
        state = super().__getstate__()
        state.pop("_hamiltonian", None)
        state.pop("_lagrangian", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """
        Restore a pickled or copied problem.

        A pickle of an earlier layout is migrated: one with no geometry and the 1-D attributes xmin, xmax and Nx gets
        the grid they describe, with no-flux boundary conditions.

        Refused on a problem the build has marked. The state ``__getstate__`` returns (`_RefusesWritesOnceBuilt`'s)
        carries no mark, and a restored problem holds what it holds, and is marked, by the build's walk.
        """
        if writes_refused(self):
            raise NotImplementedError(
                f"{type(self).__name__}.__setstate__ called on a built problem: what its routes read is what its build "
                "made. Build a new problem, or load the state into a new one (#3092)."
            )
        # An earlier layout: the volatility on `volatility_field`, beside a collapsed scalar `sigma` that is not carried
        # over.
        if "_volatility" not in state and "volatility_field" in state:
            volatility = state.pop("volatility_field")
            state["_volatility"] = volatility
            # Every array that layout admitted was a field on the grid
            state["_volatility_kind"] = "field" if isinstance(volatility, np.ndarray) and volatility.ndim > 0 else None
            state.pop("sigma", None)

        # An earlier layout: no geometry, and the 1-D attributes
        if state.get("geometry") is None and state.get("xmin") is not None:
            from mfgarchon.geometry import TensorProductGrid
            from mfgarchon.geometry.boundary import no_flux_bc

            try:
                xmin = state.get("xmin")
                xmax = state.get("xmax")
                Nx = state.get("Nx")

                if xmin is None or xmax is None or Nx is None:
                    raise KeyError("Missing required legacy fields (xmin, xmax, Nx)")

                # One axis, or a list of them
                if isinstance(xmin, (int, float)):
                    bounds = [(float(xmin), float(xmax))]
                    Nx_points = [int(Nx) + 1]
                else:
                    bounds = list(zip(xmin, xmax, strict=True))
                    Nx_points = [n + 1 for n in Nx]

                dimension = len(bounds)
                state["geometry"] = TensorProductGrid(
                    bounds=bounds,
                    Nx_points=Nx_points,
                    boundary_conditions=no_flux_bc(dimension=dimension),
                )
            except KeyError as e:
                import warnings

                warnings.warn(
                    f"Unable to migrate legacy pickle format: {e}. "
                    "This pickle file may be from an incompatible version. "
                    "Consider recreating the MFGProblem.",
                    UserWarning,
                    stacklevel=2,
                )

        # The derived Hamiltonian and Lagrangian are derived again below, from the inputs the pickle holds, by the
        # construction's own steps. Earlier layouts held them on the problem or in the components' private slots, which
        # are dropped.
        state.pop("_hamiltonian", None)
        state.pop("_lagrangian", None)
        for slot in ("_hamiltonian_class", "_lagrangian_class"):
            getattr(state.get("components"), "__dict__", {}).pop(slot, None)

        # What an earlier layout holds and nothing reads
        state.pop("_init_returned", None)
        state.pop("_graph_generation", None)
        state.pop("_components_inputs", None)
        self.__dict__.update(state)
        self._derive_what_the_routes_read()
        # An earlier layout does not hold them: its boundary conditions are the ones it was built with
        self.__dict__.setdefault(_BOUNDARY_CONDITIONS_AS_BUILT, self._components_boundary_conditions())
        hold_what_it_holds(self)

    def _detect_solver_compatibility(self) -> None:
        """
        Set ``solver_compatible``, the names `validate_solver_type` admits, and ``solver_recommendations``, from a
        table by domain type and dimension. On a grid and on a mesh its ``"default"`` is the scheme that `solve` takes by
        itself.

        The table reads neither the Hamiltonian nor the volatility, so a name in it does not say that the solver can
        solve this problem.
        """
        compatible = []
        recommendations = {}

        is_grid = self.domain_type == "grid"
        is_implicit = self.domain_type == "implicit"
        is_network = self.domain_type == "network"
        dim = self.dimension if isinstance(self.dimension, int) else None

        if is_grid:
            compatible.append("fdm")
            if dim and dim <= 2:
                recommendations["fast"] = "fdm"
                recommendations["accurate"] = "fdm"

        if is_grid:
            compatible.append("semi_lagrangian")
            if dim and dim >= 3:
                recommendations["fast"] = "semi_lagrangian"

        if is_grid or is_implicit:
            compatible.append("gfdm")
            if is_implicit:
                recommendations["obstacles"] = "gfdm"
                recommendations["complex_geometry"] = "gfdm"

        if not is_network:
            compatible.append("particle")
            if dim and dim >= 4:
                recommendations["high_dimensional"] = "particle"
                recommendations["fast"] = "particle"

        if is_network:
            compatible.append("network_solver")
            recommendations["default"] = "network_solver"

        self._hold("solver_compatible", compatible)
        self._hold("solver_recommendations", recommendations)

        if "default" not in recommendations:
            if is_grid:
                recommendations["default"] = str(GRID_DEFAULT)
            elif self.domain_type == "mesh":
                recommendations["default"] = str(MESH_DEFAULT)
            elif is_implicit:
                recommendations["default"] = "gfdm"
            elif compatible:
                recommendations["default"] = compatible[0]

    def validate_solver_type(self, solver_type: str) -> None:
        """
        Refuse a solver type that `solver_compatible` does not list for this problem, with ValueError.

        Args:
            solver_type: Solver type identifier (e.g., "fdm", "gfdm", "particle")
        """
        # Empty only where __init__ did not complete
        if not self.solver_compatible:
            raise RuntimeError("Solver compatibility not detected. This indicates __init__ didn't complete properly.")

        if solver_type not in self.solver_compatible:
            reason = self._get_incompatibility_reason(solver_type)
            suggestion = self._get_solver_suggestion()

            raise ValueError(
                f"Solver type '{solver_type}' is incompatible with this problem.\n\n"
                f"Problem Configuration:\n"
                f"  Domain type: {self.domain_type}\n"
                f"  Dimension: {self.dimension}\n\n"
                f"Reason: {reason}\n\n"
                f"Compatible solvers: {self.solver_compatible}\n\n"
                f"Suggestion: {suggestion}"
            )

    def _get_incompatibility_reason(self, solver_type: str) -> str:
        """Why the domain type rules this solver type out."""
        reasons = {
            "fdm": {
                "implicit": "FDM requires regular grid, not implicit geometry",
                "network": "FDM requires spatial grid, not network structure",
                "obstacles": "FDM doesn't support obstacles (use GFDM instead)",
            },
            "semi_lagrangian": {
                "implicit": "Semi-Lagrangian requires regular grid",
                "network": "Semi-Lagrangian requires spatial grid",
            },
            "gfdm": {
                "network": "GFDM requires spatial coordinates, not network structure",
            },
            "particle": {
                "network": "Particle methods require spatial domain",
            },
            "network_solver": {
                "grid": "Network solver requires network structure, not spatial grid",
                "implicit": "Network solver requires network structure",
            },
        }

        domain_reasons = reasons.get(solver_type, {})
        return domain_reasons.get(self.domain_type, "Solver not compatible with problem configuration")

    def _get_solver_suggestion(self) -> str:
        """A solver type to use instead."""
        if not self.solver_recommendations:
            if self.solver_compatible:
                return f"Try using: {self.solver_compatible[0]}"
            return "No compatible solvers found for this configuration"

        default_solver = self.solver_recommendations.get(
            "default", self.solver_compatible[0] if self.solver_compatible else None
        )

        if not default_solver:
            return "No solver recommendations available"

        suggestion = f"Use solver '{default_solver}' (recommended for this problem)"

        # The other entries name solver families, and "fdm" is the one of the grid's default
        family = "fdm" if default_solver == str(GRID_DEFAULT) else default_solver
        additional_recs = []
        if "obstacles" in self.solver_recommendations:
            additional_recs.append(f"obstacles: {self.solver_recommendations['obstacles']}")
        if "fast" in self.solver_recommendations and self.solver_recommendations["fast"] != family:
            additional_recs.append(f"fastest: {self.solver_recommendations['fast']}")
        if "accurate" in self.solver_recommendations and self.solver_recommendations["accurate"] != family:
            additional_recs.append(f"most accurate: {self.solver_recommendations['accurate']}")

        if additional_recs:
            suggestion += f"\n  Alternative recommendations: {', '.join(additional_recs)}"

        return suggestion

    def get_solver_info(self) -> dict[str, Any]:
        """
        The solver names listed for this problem's domain type and dimension (`_detect_solver_compatibility`, which
        says what the list does not read).

        Returns:
            ``compatible``, ``recommendations``, ``dimension``, ``domain_type``, ``complexity`` (the unknown count, as
            text) and ``default_solver``: on a grid and on a mesh, the `NumericalScheme` value of what `solve` takes by
            itself
        """
        # Empty only where __init__ did not complete
        if not self.solver_compatible:
            raise RuntimeError("Solver compatibility not detected. This indicates __init__ didn't complete properly.")

        return {  # copies: what the problem holds refuses an in-place change
            "compatible": list(self.solver_compatible),
            "recommendations": dict(self.solver_recommendations),
            "dimension": self.dimension,
            "domain_type": self.domain_type,
            "complexity": self._estimate_complexity(),
            "default_solver": self.solver_recommendations.get("default", None),
        }

    def _estimate_complexity(self) -> str:
        """The unknown count of one space-time field, as text."""
        if self.domain_type == "network":
            return "O(N_nodes × N_time)"

        if isinstance(self.dimension, int):
            if self.dimension == 1:
                return "O(Nx × Nt)"
            elif self.dimension == 2:
                return "O(Nx × Ny × Nt)"
            elif self.dimension == 3:
                return "O(Nx × Ny × Nz × Nt)"
            else:
                return f"O(N^{self.dimension} × Nt) - curse of dimensionality"

        return "Problem-dependent"

    def get_computational_cost_estimate(self) -> dict:
        """
        The size of one space-time field and an estimate of the memory a solve takes.

        Returns:
            - total_spatial_points: Number of spatial points
            - total_points: Number of space-time points
            - memory_per_array_mb: Memory of one float64 space-time array (MB)
            - estimated_memory_mb: Ten such arrays
            - is_feasible: False where the dimension is above 4 or total_points above 10 million
            - warnings: Why it is not, and a memory estimate above 1000 MB
        """
        total_spatial_points = int(np.prod(self.spatial_shape))
        total_points = total_spatial_points * (self.Nt + 1)
        memory_per_array_mb = total_points * 8 / (1024**2)
        estimated_total_mb = memory_per_array_mb * 10  # ~10 arrays

        warnings_list = []
        is_feasible = True

        if self.dimension > 4:
            warnings_list.append(f"Dimension {self.dimension}D exceeds practical limit (4D)")
            is_feasible = False

        if total_points > 10_000_000:
            warnings_list.append(f"Total points ({total_points:,}) exceeds recommended limit (10M)")
            is_feasible = False

        if estimated_total_mb > 1000:
            warnings_list.append(f"Estimated memory ({estimated_total_mb:.1f} MB) may be excessive")

        return {
            "dimension": self.dimension,
            "spatial_shape": self.spatial_shape,
            "total_spatial_points": total_spatial_points,
            "total_points": total_points,
            "memory_per_array_mb": memory_per_array_mb,
            "estimated_memory_mb": estimated_total_mb,
            "is_feasible": is_feasible,
            "warnings": warnings_list,
        }

    def _refuse_a_hamiltonian_whose_reads_disagree(self, unwalled: Any = None) -> None:
        """Check the Hamiltonian the solvers read, after the soft wall is composed, where it first meets this problem's
        points, at 0, T/2 and T: its doors against its methods (`refuse_a_hamiltonian_whose_reads_disagree`), and,
        given ``unwalled``, the H before the wall, the wall read back through its ``__call__``
        (`validate_composed_wall`). On a network geometry neither is read: no grid probe applies there
        (`_has_a_grid_probe`). And its congestion factor at the initial density (`refuse_a_negative_congestion_factor`)."""
        from mfgarchon.core.hamiltonian import (
            HamiltonianBase,
            refuse_a_hamiltonian_whose_reads_disagree,
            refuse_a_negative_congestion_factor,
        )
        from mfgarchon.utils.validation.functions import _has_a_grid_probe, validate_composed_wall

        hamiltonian = self._hamiltonian
        if not isinstance(hamiltonian, HamiltonianBase) or self.geometry is None:
            return
        grid = self.geometry.get_spatial_grid()
        if not (isinstance(grid, np.ndarray) and grid.ndim == 2):
            return
        T = float(self.tSpace[-1])
        times = (0.0, 0.5 * T, T)
        # The doors first: their batch reads are the solvers' own, so a potential or a state_penalty that misreads a
        # batch is refused there, by its own door's comparison, before the wall check would read it on a batch.
        if _has_a_grid_probe(self.geometry):
            refuse_a_hamiltonian_whose_reads_disagree(hamiltonian, grid, times, unwalled)
        if unwalled is not None:
            _raise_or_warn(validate_composed_wall(hamiltonian, unwalled, self.geometry, times))
        refuse_a_negative_congestion_factor(hamiltonian, self.m_initial)

    def _initialize_functions(self) -> None:
        """Build the initial density and the terminal value on the grid, and check what they and the solvers read."""
        self._hold("u_terminal", np.zeros(self.spatial_shape))
        self._hold("m_initial", np.zeros(self.spatial_shape))

        has_components = self.components is not None
        has_u_terminal = has_components and self.components.u_terminal is not None
        has_m_initial = has_components and self.components.m_initial is not None

        if has_components and self.geometry is not None:
            from mfgarchon.utils.validation import validate_components

            _raise_or_warn(
                validate_components(
                    self.components,
                    self.geometry,
                    require_m_initial=True,
                    require_u_terminal=True,
                    terminal_time=float(self.tSpace[-1]),
                )
            )

        if self.geometry is not None and self.spatial_shape is not None:
            from mfgarchon.utils.validation import (
                ValidationResult,
                validate_array_dtype,
                validate_field_shape,
            )

            # An array volatility is checked against the shape its kind promises
            vol = self._volatility
            if isinstance(vol, np.ndarray) and vol.ndim > 0:
                if self._volatility_kind == "tensor":
                    # Sigma is (d, k), constant or per grid point: grid axes lead, matrix axes trail.
                    d, grid = self.dimension, tuple(self.spatial_shape)
                    if d == 1:
                        raise ValueError(
                            "volatility_kind='tensor' on a 1-D problem: no 1-D solver reads a tensor "
                            "volatility, and a (1, k) noise matrix is the scalar sqrt(sum_k Sigma_1k^2) -- "
                            "pass that as volatility=."
                        )
                    if vol.ndim < 2 or vol.shape[-2] != d or vol.shape[:-2] not in ((), grid):
                        raise ValueError(
                            f"volatility_kind='tensor' needs shape (d, k) or (*spatial_shape, d, k) with "
                            f"d = {d} and spatial_shape = {grid}; got {vol.shape}."
                        )
                    if vol.shape[-1] != d:
                        raise ValueError(
                            f"volatility_kind='tensor' with {vol.shape[-1]} noise sources on a {d}-D problem: "
                            "no solver reads a non-square noise matrix yet. The symmetric (d, d) square root "
                            "of Sigma Sigma^T has the same diffusion A = 1/2 Sigma Sigma^T -- pass that "
                            "(volatility_from_diffusion(A, kind='tensor') builds it)."
                        )
                    shape_check = []
                else:
                    shape_check = [
                        validate_field_shape(vol, self.spatial_shape, "volatility", n_time_levels=self.Nt + 1)
                    ]
                arr_result = ValidationResult()
                for check in [
                    validate_array_dtype(vol, "volatility"),
                    *shape_check,
                ]:
                    arr_result.issues.extend(check.issues)
                    if not check.is_valid:
                        arr_result.is_valid = False
                _raise_or_warn(arr_result)

        if has_u_terminal:
            self._setup_custom_final_value()
        else:
            raise ValueError(
                "u_terminal (terminal condition) must be provided in MFGComponents. "
                "Example: MFGComponents(u_terminal=lambda x: ..., m_initial=lambda x: ...). "
                "See examples/tutorials/01_hello_mfg.ipynb for the classic LQ-MFG setup."
            )

        if has_m_initial:
            self._setup_custom_initial_density()
        else:
            raise ValueError(
                "m_initial (initial density) must be provided in MFGComponents. "
                "Example: MFGComponents(u_terminal=lambda x: ..., m_initial=lambda x: ...). "
                "See examples/tutorials/01_hello_mfg.ipynb for the classic LQ-MFG setup."
            )

        # A caller-supplied value or callable that is non-finite where the solvers read it is refused here, where it
        # enters, by name: the arrays just built, the volatility, every source the Hamiltonian holds, the source terms
        # that do not take v, the soft wall and the boundary values. One owner, before the checks below read any of
        # them. The coupling costs and what takes v are read once the costs are bound, below `_initialize_functions`.
        if self.geometry is not None:
            from mfgarchon.utils.validation.functions import _refuse_a_non_finite_source

            _refuse_a_non_finite_source(self)

        # The derivatives are compared with H, and the optimal control with -dH/dp, since the HJB solvers read H and dp
        # and the FP solvers read the control, at 0, T/2 and T: a wrong one is refused here instead of steering every
        # sweep. It refuses only on an exhibited witness, on a return the owner of its shape refuses, or where H, dp or
        # the control can be evaluated at no probe.
        if has_components and self.geometry is not None:
            from mfgarchon.utils.validation import validate_custom_functions

            h_class = self._hamiltonian
            if h_class is not None:
                T = float(self.tSpace[-1])
                _raise_or_warn(
                    validate_custom_functions(
                        hamiltonian=h_class,
                        dH_dm=h_class.dm,
                        dH_dp=h_class.dp,
                        geometry=self.geometry,
                        optimal_control=h_class.optimal_control,
                        times=(0.0, 0.5 * T, T),
                        m_initial=self.m_initial,
                    )
                )

        # A density is non-negative
        if np.any(self.m_initial < 0):
            min_val = np.min(self.m_initial)
            raise ValueError(
                f"m_initial contains negative values (min={min_val:.6e}). "
                "Initial density must be non-negative. "
                f"Check {self._initial_density_source()}."
            )

        # The initial density is measured and reported, and not rescaled: normalizing is the caller's. The measure is
        # the geometry's own, the one the FP-FDM solver conserves: on an endpoint-inclusive grid, whose wall nodes own
        # half a cell each, the trapezoid and not `sum(m) * dx`.
        #
        # A mass that is not positive is refused, any other is logged, and one that is not 1 warns: 1 is not a law of
        # the FP equation, which conserves what it starts with, and each of several populations carries its share.
        mass, spatial_measure = self._measure_initial_density()
        measure = spatial_measure.name

        # A negative density is refused above, and a non-finite one by `_refuse_a_non_finite_source`. `isfinite` reads
        # the mass, since finite entries near 1e308 sum to an infinite one.
        if not np.isfinite(mass) or mass <= 0.0:
            from mfgarchon.utils.validation.functions import _draws_its_nodes

            if mass == 0.0 and callable(self.components.m_initial) and _draws_its_nodes(self.geometry):
                raise ValueError(
                    f"m_initial is 0 at all {self.num_spatial_points} points that were drawn at random in this "
                    f"{type(self.geometry).__name__}. If it lies on a small part of the domain, draw more: assign "
                    f"domain.num_spatial_points before the problem is built. Otherwise check {self._initial_density_source()}."
                )
            raise ValueError(
                f"m_initial has total mass {mass!r} on the {measure} measure. Initial density must "
                f"integrate to a positive value. Check {self._initial_density_source()}."
            )

        self._hold("initial_mass", float(mass))
        self._hold("initial_mass_measure", measure)

        # Reported with the measure's name, without which the number does not say what it is
        import warnings

        from mfgarchon.utils.mfg_logging import get_logger

        if spatial_measure.is_an_average:
            # No measure, so no mass to report or to compare with 1. The user must still see it.
            mesh = getattr(self, "mesh_data", None)
            outside = mesh.points_in_no_cell() if mesh is not None else 0
            why = (
                f"{outside} of this {type(self.geometry).__name__}'s {self.num_spatial_points} points are in no cell"
                if outside
                else f"this {type(self.geometry).__name__} has no measure"
            )
            warnings.warn(
                f"initial density mass is not known: {why}. The density's average over the points is {mass:.6g}, which "
                "is not its integral (#3065). Check that the density integrates to the mass you intend, then silence "
                "this warning.",
                UserWarning,
                stacklevel=3,
            )
            return

        get_logger(__name__).info(
            "initial density mass %.6g (%s measure); the library does not rescale it", mass, measure
        )

        # `warnings.filterwarnings("ignore", message="initial density mass")` silences this for a sub-probability
        # density or a population's share.
        if abs(mass - 1.0) > self._INITIAL_MASS_TOLERANCE:
            warnings.warn(
                f"initial density mass {mass:.6g} on the {measure} measure, not 1. The library no "
                f"longer rescales it (#1887), so the solve runs with this mass and f(m) is "
                f"evaluated at these values. Intended for a sub-probability density or one "
                f"population's share? Silence this warning. Otherwise normalise before handing it "
                f"over: m_initial = raw / <integral of raw>.",
                UserWarning,
                stacklevel=3,
            )

    _INITIAL_MASS_TOLERANCE: ClassVar[float] = 1e-8

    @property
    def coupling_energy(self) -> EnergyFunctional | None:
        """``Model.coupling_cost`` bound to this problem's grid nodes and measure, or None.

        The HJB carries its flat derivative ``delta F / delta m`` at each time slice of m as a cost-signed source
        (`source_composition`), summed with the Hamiltonian's own coupling ``f``. Read-only: the binding is the
        problem's, and a different F is a different ``Model`` (``with_model``). None off a grid even when the model
        declares a cost (`declared_coupling_cost`): there it is bound by the HJB solver that evaluates it, on its own
        points and weights.
        """
        return self._coupling_energy

    @property
    def declared_coupling_cost(self) -> Any:
        """``Model.coupling_cost`` as this problem was built with it, bound or not: the specification, not its binding.
        Not None wherever ``coupling_energy`` is not None. None for a problem not built from a ``Model``, or with no
        cost."""
        return self._declared_coupling_cost

    @property
    def terminal_energy(self) -> EnergyFunctional | None:
        """``Model.terminal_coupling`` bound to this problem's nodes and measure, or None.

        The terminal condition carries its flat derivative ``delta G / delta m`` at the density m(T) the HJB solve
        uses (`terminal_value`). Read-only, as ``coupling_energy`` is. None off a grid even when the model declares a
        terminal coupling (`declared_terminal_coupling`): there it is bound by the HJB solver, beside F and on the
        same points and weights.
        """
        return self._terminal_energy

    @property
    def declared_terminal_coupling(self) -> Any:
        """``Model.terminal_coupling`` as this problem was built with it, bound or not: the specification, not its
        binding. Not None wherever ``terminal_energy`` is not None. None for a problem not built from a ``Model``, or
        with no G."""
        return self._declared_terminal_coupling

    def _refuse_a_binding_not_this_problems(self, field: str, binding: CouplingBinding, who: str) -> None:
        """Refuse ``binding`` of ``Model.<field>`` where it is not this problem's: the one decision of whether a binding
        is this problem's. `_bind_cost` asks it of the energy a cost's ``bind`` returns, `terminal_value` and
        `coupling_binding_for` of a binding a solver hands in.

        Compared, each named in the refusal, which names ``who`` and the field:

        - the binding's cost, as an object, with the cost this problem declares for ``field``;
        - its nodes with the rows of ``geometry.get_spatial_grid()`` in their order, within ``SAME_MEASURE_RTOL``;
        - its energy, and each part of a sum, by `_refuse_an_energy_not_on_this_measure`: the grid nodes a library cost
          built it on, and on a ``TensorProductGrid`` its weights.

        **What it cannot see** (#3035). An energy that carries no nodes, such as one a user's cost builds, whose
        weights equal this problem's within the tolerance, is accepted on a grid with other nodes. Another problem's
        energy, on an identical grid with another V, is accepted. Off a grid the weights are not compared, though on
        a mesh an HJB-FEM P1 binding's are this problem's own, so a binding from a mesh with the same vertices and
        the other diagonals is accepted.
        """

        declared = self._declared_coupling_cost if field == "coupling_cost" else self._declared_terminal_coupling
        noun = "coupling cost" if field == "coupling_cost" else "terminal coupling"
        if binding.cost is not declared:
            raise NotImplementedError(
                f"{who} was handed a binding of another problem's {noun}: the HJB solver was built from a problem whose "
                f"Model({field}=...), a {type(binding.cost).__name__}, is not the same object as the "
                f"{type(declared).__name__} the problem solved declares (#1642). The costs are compared as objects, so "
                f"an equal cost built again, or a copy, is another. A solver binds the {noun} of the problem it was "
                "built from, so build the HJB solver from the problem it solves."
            )
        points = np.asarray(self.geometry.get_spatial_grid(), dtype=float)
        nodes = np.asarray(binding.nodes, dtype=float)
        apart = _apart(nodes, points)
        if apart is not None:
            raise ValueError(
                f"{who} was handed a binding of Model({field}=...) on {np.shape(nodes)[0]} points that are not this "
                f"problem's {points.shape[0]}, in their order, compared within a relative tolerance of "
                f"{SAME_MEASURE_RTOL:g} of the largest coordinate: {apart} (#1642, #3028). The {noun} is read at this "
                "problem's points, so its binding is on those points."
            )
        self._refuse_an_energy_not_on_this_measure(
            binding.energy,
            who,
            f"a binding of Model({field}=...)'s energy",
            "bind the cost to this problem",
        )

    def _refuse_an_energy_not_on_this_measure(self, energy: Any, who: str, what: str, advice: str) -> None:
        """Refuse ``energy`` where it, or a part of it, is not on this problem's nodes and measure: the one comparison,
        read by `_refuse_a_binding_not_this_problems` and by the construction for an energy handed in as a source
        (`energy_a_source_reads`). For the energy and, transitively, each energy a `CombinedEnergy` sums
        (`every_energy_summed_in`), each within ``SAME_MEASURE_RTOL`` of the largest magnitude:

        - the grid nodes a library cost built it on, where it carries them (`nodes_an_energy_was_bound_on`), with this
          problem's points in their order, on any geometry;
        - on a ``TensorProductGrid``, its weights with ``spatial_measure().weights`` in C order.

        **What it cannot see** (#3035): an energy that carries no nodes, such as one a user builds, whose weights equal
        this problem's within the tolerance, on a grid with other nodes, a shifted one among them; and off a grid, its
        weights."""
        from mfgarchon.geometry import TensorProductGrid

        points = np.asarray(self.geometry.get_spatial_grid(), dtype=float) if self.geometry is not None else None
        on_a_grid = isinstance(self.geometry, TensorProductGrid)
        weights = np.asarray(self.spatial_measure().weights, dtype=float).ravel(order="C") if on_a_grid else None
        for index, part in enumerate(every_energy_summed_in(energy)):
            named = (
                what
                if index == 0
                else f"{what}'s summed {type(part).__name__} (number {index} of the energies it sums, nested sums included)"
            )
            stamped = nodes_an_energy_was_bound_on(part)
            if stamped is not None and points is not None:
                apart = _apart(stamped, points)
                if apart is not None:
                    raise ValueError(
                        f"{who}: {named} was built on grid nodes that are not this problem's points, in their order, "
                        f"compared within a relative tolerance of {SAME_MEASURE_RTOL:g} of the largest coordinate: "
                        f"{apart} (#3028). An energy is this problem's when it was bound on this problem's grid and "
                        f"measure: {advice}."
                    )
            if weights is None:
                continue
            apart = _apart(np.asarray(part.weights, dtype=float).ravel(), weights)
            if apart is not None:
                raise ValueError(
                    f"{who}: {named}'s weights are not this problem's measure, spatial_measure().weights in C order, "
                    f"compared within a relative tolerance of {SAME_MEASURE_RTOL:g} of the largest weight: {apart} "
                    f"(#3028). An energy is this problem's when it was bound on this problem's grid and measure: "
                    f"{advice}."
                )

    def terminal_value(
        self, m_terminal: NDArray | None, binding: CouplingBinding | None = None, reader: str | None = None
    ) -> NDArray:
        """u(T, .) on this problem's points: the terminal cost g, plus ``delta G / delta m`` at ``m_terminal`` when
        ``Model.terminal_coupling`` is declared.

        The one owner of an ``MFGProblem``'s terminal datum. Every coupler, the Newton residual and
        ``BaseHJBSolver.solve`` read it, with the density at t = T of the solve it is the terminal of: an iteration's
        HJB solve, its re-imposition and its restore after a diverged step all take the m that HJB solve used.
        Without a terminal coupling ``m_terminal`` is not read, and None is accepted. With one it is required, in the
        points' shape or flattened in their C order.

        On a grid G is the problem's own binding (``terminal_energy``). Off a grid the problem binds none, and G is
        read through ``binding``, the HJB solver's (``BaseHJBSolver.terminal_binding``), bound from this problem's G
        on its own points. A binding handed in is judged by the one check, `_refuse_a_binding_not_this_problems`, on
        a grid as off it, and on a grid the problem's own is read after it. Refused by name, naming ``reader``: a
        binding that is not this problem's, and no binding for a G declared off a grid. Where the problem declares no
        G, u(T) is g and a binding is not read, as a coupling cost's binding is not read where the problem declares
        none.
        """
        g = self.get_u_terminal()
        who = reader or "MFGProblem.terminal_value"
        if self._declared_terminal_coupling is None:
            return g
        if binding is not None:
            self._refuse_a_binding_not_this_problems("terminal_coupling", binding, who)
        energy = self._terminal_energy
        if energy is None:
            if binding is None:
                raise NotImplementedError(
                    f"{who} has no binding of Model(terminal_coupling=...) on this {type(self.geometry).__name__}: off "
                    "a grid the problem binds none, since a terminal coupling is bound where it is put to use, by the "
                    "HJB solver that evaluates it, on its own points and weights, and a solver binds the G of the "
                    "problem it was built from (#1642). HJB-FEM P1 on a mesh binds it, built from this problem, "
                    "through a coupler that passes its binding: problem.solve() or FixedPointIterator."
                )
            energy = binding.energy
        if m_terminal is None:
            raise ValueError(
                f"{who}: this problem declares Model(terminal_coupling=...), so u(T) depends on m(T), and no m(T) was "
                "given (#1642). Pass the density at t = T of the solve this terminal belongs to."
            )
        flat = np.asarray(m_terminal, dtype=float).ravel()
        if flat.size != g.size:
            raise ValueError(
                f"{who}: m(T) has {flat.size} values and this problem has {g.size} points (#1642). Pass one time slice "
                "of m, the one at t = T, on the points the terminal coupling was bound on."
            )
        return g + np.asarray(energy.flat_derivative(as_handed(flat), t=self.T), dtype=float).reshape(g.shape)

    def _refuse_a_networks_hamiltonian(self, hamiltonian: Any) -> None:
        """Refuse a `NetworkHamiltonian` on a domain that is no network: its ``x`` is a node, and its ``p`` the values at
        every node."""
        from mfgarchon.extensions.topology import NetworkHamiltonian

        if isinstance(hamiltonian, NetworkHamiltonian):
            raise TypeError(
                f"A {type(hamiltonian).__name__} reads the nodes and edges of a network, and the domain of this problem is a "
                f"{type(self.geometry).__name__}. Give a network as the domain, such as GridNetwork, or a Hamiltonian that "
                "reads points, such as SeparableHamiltonian."
            )

    def _derive_what_the_routes_read(self) -> Any:
        """Every piece of state the construction derives from its inputs, in one place: the model form's components
        marked as built from its Model, and the Hamiltonian and Lagrangian every route reads, from the fields the
        problem's own components hold, its network and its soft wall, as the one derivation returns them
        (`derive_the_hamiltonian_and_lagrangian`), held once. The construction calls it once, and so does a problem
        unpickled or copied, from the inputs it holds (`__setstate__`). A soft wall is a potential, so it is composed
        into H rather than handed to a solver as a source. Returns the Hamiltonian before the wall, which the
        construction checks the composed one against, or None with no wall."""
        if self._v1_model is not None:
            mark_as_built_from_a_model(self.components)
        components = self.components
        if components is not None and not self.is_network:
            self._refuse_a_networks_hamiltonian(components.hamiltonian)
        derived = (
            Derived(None, None, None)
            if components is None
            else derive_the_hamiltonian_and_lagrangian(
                components.hamiltonian,
                components.lagrangian,
                network=cast("NetworkGeometry", self.geometry) if self.is_network else None,
                state_penalty=self.state_penalty,
                state_penalty_scale=self.state_penalty_scale,
            )
        )
        self._hold("_hamiltonian", derived.hamiltonian)
        self._hold("_lagrangian", derived.lagrangian)
        return derived.unwalled

    def _bind_cost(self, field: str) -> EnergyFunctional | None:
        """``model.<field>.bind(self)`` for ``coupling_cost`` and ``terminal_coupling``, on a ``TensorProductGrid``, or
        None. On any other geometry but a network both are left unbound: each is bound where it is put to use, by the
        HJB solver that evaluates it on its own points and weights, and a reader that cannot bind it refuses it by
        name at solve time. Both fields are refused here on a network."""
        if self._v1_model is None:
            return None
        cost = getattr(self._v1_model, field)
        if cost is None:
            return None
        if self.is_network:
            route = (
                "give the potential through the Model's NetworkHamiltonian(node_potential_func=...)"
                if field == "coupling_cost"
                else "give the terminal values through Conditions(u_terminal=...), read at each node"
            )
            raise NotImplementedError(
                f"Model({field}=...) on a network: no network solver binds it; they read the problem's "
                f"NetworkHamiltonian and its conditions (#1472). On a network, {route}. F and G on a network are a "
                "later stage of #1642."
            )
        from mfgarchon.geometry import TensorProductGrid

        if not isinstance(self.geometry, TensorProductGrid):
            return None
        from mfgarchon.core.coupling_costs import bound_energy_functional
        from mfgarchon.geometry.grids.tensor_grid import repeated_nodes
        from mfgarchon.types.repeated_nodes import comparing_the_ends

        with comparing_the_ends(repeated_nodes(self.geometry), self.T):
            energy = bound_energy_functional(cost, self)
        # The one check decides by the cost, the grid nodes a library cost built the energy and each part of a sum on,
        # and their weights
        nodes = np.asarray(self.geometry.get_spatial_grid(), dtype=float)
        self._refuse_a_binding_not_this_problems(
            field, CouplingBinding(energy, nodes, cost), f"{type(cost).__name__}.bind(problem)"
        )
        return energy

    def spatial_measure(self) -> SpatialMeasure:
        """The measure this problem integrates over space with, and its name: the one owner.

        ``initial_mass`` reads it, and so does the coupling iterators' convergence norm (``sweep_change``), so the
        mass a problem reports and the change its outer tolerance bounds are measured alike. ``integrate`` reduces
        the trailing spatial axes.

        The name says which of these the measure is:

        - ``grid``: the geometry's ``measure_weights()``, or, for a grid without one, each node's part of the
          domain by the rule `TensorProductGrid` reads (`quadrature_weights_1d`).
        - ``node-sum``: a network, which has no cell volume: weight 1 at each node, the functional the network FP
          solver conserves.
        - ``mesh``: a mesh's own measure at its vertices, `MeshData.nodal_measure`.
        - ``point-average``: a mesh with vertices in no cell, such as an order-2 one that lists its edge midpoints,
          a point cloud and an implicit domain in more than one dimension: a field's average, which is not its
          integral.
        - ``uniform-cell``: another 1-D geometry, whose nodes are scattered points that own no cell: the average
          over the points times the length of the bounds, which on a domain with a hole counts the hole.

        A geometry with an ``integrate`` and no ``measure_weights`` is refused: its weights cannot be recovered
        from ``integrate`` without integrating one indicator field per node.
        """
        grid_weights = self._grid_measure_weights()
        if grid_weights is not None:
            return SpatialMeasure(np.asarray(grid_weights(), dtype=float), "grid")
        if not self.is_network and callable(getattr(self.geometry, "integrate", None)):
            raise TypeError(
                f"{type(self.geometry).__name__} has integrate() but no measure_weights(). The problem's measure is "
                "its per-node weights, which every consumer reads, and they cannot be recovered from integrate() "
                "without integrating one indicator field per node. Give the geometry a measure_weights() that "
                "returns the weights its integrate() uses (#1642)."
            )
        n = self.num_spatial_points
        if self.is_network:
            return SpatialMeasure(np.ones(n), "node-sum")
        from mfgarchon.geometry import GeometryType
        from mfgarchon.geometry.grids.tensor_grid import geometry_grid_axes
        from mfgarchon.geometry.protocols.topology import periodic_axes
        from mfgarchon.utils.numerical.quadrature import quadrature_weights_nd

        if self.geometry.geometry_type == GeometryType.UNSTRUCTURED_MESH:
            weights = self.mesh_data.nodal_measure()  # first, so a mesh with a bad cell is refused either way
            if self.mesh_data.points_in_no_cell():
                return SpatialMeasure.point_average(n)
            return SpatialMeasure(weights, "mesh")

        # A declared grid without `measure_weights`, 1-D or n-D (`geometry_type`, not `CartesianGrid` inheritance,
        # which the protocol does not ask for).
        axes = geometry_grid_axes(self.geometry)
        if axes is None and self.geometry.geometry_type == GeometryType.CARTESIAN_GRID:
            raise ValueError(
                f"{type(self.geometry).__name__} declares a CARTESIAN_GRID, and its get_spatial_grid() is not the product "
                "of ascending axes in C order, get_grid_shape() long, so no node's part of the domain can be read off it "
                "(#2769). Give the nodes in that order, or the geometry a measure_weights()."
            )
        if axes is None and self.dimension != 1:
            return SpatialMeasure.point_average(n)
        bounds = self.geometry.get_bounds()
        if bounds is None:
            raise ValueError(
                f"{type(self.geometry).__name__}.get_bounds() is None, so the part of the domain its end nodes own is not "
                "known (#2769). Give the geometry its bounds, or a measure_weights()."
            )
        if axes is not None:
            weights = quadrature_weights_nd(axes, list(zip(*bounds, strict=True)), tuple(periodic_axes(self.geometry)))
            return SpatialMeasure(weights, "grid")
        low, high = (float(bound[0]) for bound in bounds)
        return SpatialMeasure(np.full(n, (high - low) / n), "uniform-cell")

    def _grid_measure_weights(self) -> Callable[[], NDArray] | None:
        """The geometry's own ``measure_weights``, else None."""
        weights = getattr(self.geometry, "measure_weights", None)
        return weights if not self.is_network and callable(weights) else None

    def _initial_density_source(self) -> str:
        """The input the problem's initial density came from, as a message names it."""
        return "Conditions(m_initial=...)" if self._v1_model is not None else "MFGComponents(m_initial=...)"

    def _inputs_some_route_refuses(self) -> dict[str, Refused]:
        """The inputs this problem holds that some route refuses, each with the routes that do and the advice a refusal
        gives, from the problem's state now. `refuse_what_this_route_does_not_read` reads it at every route's entry.

        An `MFGProblem` declares:

        - its own of each name `route_inputs.INPUTS` lists, a subclass's or an instance's (`_holds_its_own`), with
          the input that gives it as advice, and its own of each name `route_inputs.RETIRED_NAMES` lists that is
          not None. Every route refuses these;
        - its components' ``boundary_conditions``, set after construction, which the routes
          `route_inputs.NOT_READING_A_LATE_BOUNDARY_CONDITION` names refuse and the others read (#2684). Any other
          assignment of an input, or of a public name after construction, is refused at its own line
          (`_assignment_refused`).
        """
        declared: dict[str, Refused] = {}
        for name, kind in INPUTS.items():
            if self._holds_its_own(name):
                advice = ADVICE_BY_NAME.get(name, INPUT_ADVICE[kind])
                declared[f"its own {name}"] = Refused(advice[0].upper() + advice[1:])
        for name, kind in RETIRED_NAMES.items():
            if getattr(self, name, None) is not None:
                advice = INPUT_ADVICE[kind]
                declared[f"its own {name}"] = Refused(advice[0].upper() + advice[1:])
        built = self.__dict__.get(_BOUNDARY_CONDITIONS_AS_BUILT, _ABSENT)
        if built is not _ABSENT and self._components_boundary_conditions() is not built:
            # Admitted, and refused by the routes that do not read it
            declared["components.boundary_conditions set after construction"] = Refused(
                LATE_BOUNDARY_CONDITION_ADVICE, NOT_READING_A_LATE_BOUNDARY_CONDITION
            )
        return declared

    def _components_boundary_conditions(self) -> Any:
        """The field ``boundary_conditions`` of this problem's own components, or None where it holds none: what
        `_inputs_some_route_refuses` compares, by identity, with the field as built. It resolves no boundary
        condition; `get_boundary_conditions` does."""
        components = self.__dict__.get("components")
        return components.boundary_conditions if components is not None else None

    def _holds_its_own(self, name: str) -> bool:
        """Whether this problem holds its own ``name``, a subclass's or an instance's: where `MFGProblem` defines it,
        whether it resolves on this problem, through its instance or its class, to something else; where it does not,
        whether the problem has it at all, a ``__getattr__`` among the ways, as a route that reads it by getattr finds
        it."""
        base = inspect.getattr_static(MFGProblem, name, _ABSENT)
        if base is _ABSENT:
            return getattr(self, name, _ABSENT) is not _ABSENT
        return inspect.getattr_static(self, name, _ABSENT) is not base

    def _how_to_set_the_diffusion(self, diffusion: str) -> str:
        """Advice that sets the problem's diffusion to ``diffusion``, through the input its volatility came from: the
        Model's volatility, or the ``diffusion=`` or ``volatility=`` of the problem's own class, whose default is
        that class's."""
        if self._v1_model is not None:
            return f"set the Model's volatility, which defaults to 0.1, to sqrt(2 * {diffusion})"
        if self._given_diffusion:
            return f"set {type(self).__name__}(diffusion=...) to {diffusion}"
        return f"set {type(self).__name__}(volatility=...) to sqrt(2 * {diffusion})"

    def _measure_initial_density(self) -> tuple[float, SpatialMeasure]:
        """The initial density's total mass, and the measure that produced it."""
        try:
            measure = self.spatial_measure()
            return float(measure.integrate(np.asarray(self.m_initial))), measure
        except ValueError as exc:
            # The measure refuses a one-node axis and a node outside the bounds without naming the geometry or m_initial.
            raise ValueError(
                f"cannot measure m_initial on this geometry: {exc} ({type(self.geometry).__name__})"
            ) from exc

    def get_u_terminal(self) -> np.ndarray:
        """A copy of the terminal value u(T, x) on the grid."""
        return self.u_terminal.copy()

    def get_m_initial(self) -> np.ndarray:
        """A copy of the initial density m(0, x) on the grid."""
        return self.m_initial.copy()

    def get_problem_info(self) -> dict[str, Any]:
        """The components' description and parameters, the domain, the time grid and the volatility, as a dict."""
        bounds = self.geometry.get_bounds() if self.geometry is not None else None
        domain_info = {
            "dimension": self.dimension,
            "num_spatial_points": self.geometry.num_spatial_points if self.geometry is not None else None,
        }
        if bounds is not None and self.dimension == 1:
            domain_info["xmin"] = float(bounds[0][0])
            domain_info["xmax"] = float(bounds[1][0])
            domain_info["Nx"] = self._get_num_intervals()

        if self.is_custom and self.components is not None:
            return {
                "description": self.components.description,
                "problem_type": self.components.problem_type,
                "is_custom": True,
                "has_custom_hamiltonian": True,
                "has_custom_initial": self.components.m_initial is not None,
                "has_custom_final": self.components.u_terminal is not None,
                # Every HamiltonianBase has jacobian_fd()
                "has_jacobian": self._hamiltonian is not None,
                "parameters": self.components.parameters,
                "domain": domain_info,
                "time": {"T": self.T, "Nt": self.Nt},
                "coefficients": {"volatility": self._volatility},
            }
        else:
            return {
                "description": "Default MFG Problem",
                "problem_type": "example",
                "is_custom": False,
                "has_custom_hamiltonian": False,
                "has_custom_initial": False,
                "has_custom_final": False,
                "has_jacobian": False,
                "has_coupling": False,
                "parameters": {},
                "domain": domain_info,
                "time": {"T": self.T, "Nt": self.Nt},
                "coefficients": {"volatility": self._volatility},
            }

    # === components.parameters: the names it no longer carries ===

    #: Names that ``MFGComponents.parameters`` once carried into this constructor and no longer does, each with what
    #: replaces it. The dict is free-form, and only ``get_problem_info`` reads it, so it would accept these in
    #: silence; they are refused by name instead.
    _RETIRED_PARAMETER_KEYS: ClassVar[dict[str, str]] = {
        "hamiltonian": "Model(hamiltonian=...), or MFGComponents(hamiltonian=...) in the components= form, a Hamiltonian "
        "object such as SeparableHamiltonian(...). Beside components=, put the one you mean there: that is the one read "
        "(#2563)",
        "obstacles": "FPParticleSolver(implicit_domain=DifferenceDomain(...)), which holds the density out of the region; "
        "it does not cover the value function. No solver reads this keyword (#2678)",
        "dH_dm": "the Hamiltonian's coupling_dm=, which takes f'(m); H carries -f, so dH/dm = -f'(m), e.g. "
        "SeparableHamiltonian(coupling=..., coupling_dm=...)",
        "dH_dp": "the Hamiltonian's control_cost=, whose dp() is dH/dp, e.g. QuadraticControlCost(...)",
        "potential": "SeparableHamiltonian(potential=...)",
        "running_cost": "the Hamiltonian's potential= (a cost of x) or coupling= (a cost of m)",
        "terminal_cost": "MFGComponents.u_terminal",
        "m_initial": "MFGComponents.m_initial",
        "u_final": "MFGComponents.u_terminal",
        "initial_density": "MFGComponents.m_initial",
        "xmin": "geometry=TensorProductGrid(bounds=[(xmin, xmax)], Nx_points=[Nx + 1])",
        "xmax": "geometry=TensorProductGrid(bounds=[(xmin, xmax)], Nx_points=[Nx + 1])",
        "Nx": "geometry=TensorProductGrid(bounds=[(xmin, xmax)], Nx_points=[Nx + 1])",
        "Lx": "geometry=TensorProductGrid(bounds=[(0.0, Lx)], Nx_points=[Nx + 1])",
    }

    def _refuse_retired_parameter_keys(self, parameters: dict[str, Any]) -> None:
        """Refuse a key of ``components.parameters`` that ``_RETIRED_PARAMETER_KEYS`` names, saying what replaces it."""
        retired = [name for name in parameters if name in self._RETIRED_PARAMETER_KEYS]
        if retired:
            lines = "\n".join(f"  - '{name}' -> {self._RETIRED_PARAMETER_KEYS[name]}" for name in retired)
            raise ValueError(f"MFGComponents.parameters holds names that no longer configure MFGProblem:\n{lines}")

    # === Solve ===

    def solve(
        self,
        Nt: int | None = None,
        *,
        max_iterations: int | None = None,
        tolerance: float | None = None,
        absolute_tolerance: float | None = None,
        stop: Callable[[Any], bool] | None = None,
        verbose: bool | None = None,
        config: Any | None = None,
        scheme: Any | None = None,
        hjb_solver: Any | None = None,
        fp_solver: Any | None = None,
    ) -> Any:
        """
        Solve this MFG problem by a fixed-point iteration between its HJB and FP equations.

        The pair of solvers is chosen in one of three ways, which do not mix:

        - ``solve()``: Auto Mode, FEM_P1 on an unstructured mesh and FDM_UPWIND on a grid. Any other geometry is
          refused.
        - ``solve(scheme=)``: Safe Mode, the pair of that scheme.
        - ``solve(hjb_solver=, fp_solver=)``: Expert Mode, your own pair, both required. A pair from two scheme
          families is used, with a warning. ``FPParticleSolver`` and a solver of your own that declares no family go
          with any other, without one.

        Args:
            Nt: Number of time steps, an integer of at least 1, in place of the one given at construction. Another Nt
                builds the problem again, which only the model/domain/conditions form admits; the components= form
                refuses it. ``hjb_solver`` and ``fp_solver`` given beside it are built for a problem with this Nt
            max_iterations: Maximum fixed-point iterations (unstated: 100)
            tolerance: Bound on the relative L2 change of one fixed-point sweep (unstated: 1e-6;
                docs/user/CONVENTIONS.md § 9)
            absolute_tolerance: If given, the absolute L2 change must also fall below it (unstated: None, no absolute
                criterion)
            stop: A function that says at each sweep whether to stop, in place of the tolerances
                (`mfgarchon.alg.numerical.coupling.CoupledSweep`)
            verbose: Show solver progress (unstated: True)
            config: Optional MFGSolverConfig. ``config.picard.damping`` is how the fixed-point iterate is damped
                (unstated: Aitken relaxation, which has no convergence proof for a nonlinear map;
                ``mfgarchon.config.damping``). Each of the four settings above, and ``damping``, comes from its one
                statement: the argument, or the field the caller set in ``config.picard``; one given both ways is
                refused by name, equal or not, and the config is not written into. A config states no solver's
                settings: build the pair with ``create_paired_solvers(problem, scheme, hjb_config={...})`` and pass it
                as ``hjb_solver`` and ``fp_solver``.
            scheme: A NumericalScheme, or its value as a string
            hjb_solver: An HJB solver built for this problem, or with Nt=, for this problem with that Nt
            fp_solver: An FP solver built for the same

        Returns:
            SolverResult with U (value function), M (density), convergence info

        Examples:
            >>> from mfgarchon.types import NumericalScheme
            >>> result = problem.solve()
            >>> result = problem.solve(scheme=NumericalScheme.FDM_UPWIND)

            >>> hjb = HJBFDMSolver(problem)
            >>> fp = FPFDMSolver(problem)
            >>> result = problem.solve(hjb_solver=hjb, fp_solver=fp)
        """
        refuse_what_this_route_does_not_read(self, "problem.solve()")
        from mfgarchon.alg.numerical.coupling import FixedPointIterator
        from mfgarchon.config import MFGSolverConfig
        from mfgarchon.config.core import setting_given_once
        from mfgarchon.factory import create_paired_solvers, get_recommended_scheme
        from mfgarchon.utils.adjoint_validation import check_solver_duality

        if Nt is not None and checked_time_steps(Nt, "problem.solve()") != self.Nt:
            # The arrays the problem holds are on its time grid, so another Nt builds it again
            if self._v1_model is not None:
                # The rebuild carries only what the constructor was given
                self._refuse_a_rebuild_that_drops("solve(Nt=)")
                new_problem = self._rebuilt(Nt=Nt)
                return new_problem.solve(
                    max_iterations=max_iterations,
                    tolerance=tolerance,
                    absolute_tolerance=absolute_tolerance,
                    stop=stop,
                    verbose=verbose,
                    config=config,
                    scheme=scheme,
                    hjb_solver=hjb_solver,
                    fp_solver=fp_solver,
                )
            else:
                raise ValueError(
                    f"solve(Nt={Nt}) differs from construction Nt={self.Nt}. "
                    "Nt override at solve time is only supported for problems created with "
                    "model/domain/conditions. For legacy problems, "
                    "reconstruct with the desired Nt."
                )

        # Each setting from its one statement, an explicit argument or a field set in the caller's config, which is not
        # written into. Unstated, the budget, the tolerances and the damping reach the iterator as None and take its
        # defaults; `verbose` takes this route's, True.
        picard = None if config is None else config.picard

        def setting(name: str, given: Any, default: Any) -> Any:
            return setting_given_once(
                "problem.solve()",
                name,
                default,
                given=given,
                given_as=f"problem.solve({name}=)",
                sections=(("config.picard", picard),),
            )

        max_iterations = setting("max_iterations", max_iterations, None)
        tolerance = setting("tolerance", tolerance, None)
        absolute_tolerance = setting("absolute_tolerance", absolute_tolerance, None)
        verbose = setting("verbose", verbose, True)
        damping = setting("damping", None, None)
        # The sections this route reads itself: backend and logging
        if config is None:
            config = MFGSolverConfig()

        safe_mode = scheme is not None
        expert_mode = hjb_solver is not None or fp_solver is not None

        if safe_mode and expert_mode:
            raise ValueError(
                "Cannot mix Safe Mode (scheme parameter) with Expert Mode "
                "(hjb_solver/fp_solver parameters). Use one mode at a time:\n"
                "  • Safe Mode: problem.solve(scheme=NumericalScheme.FDM_UPWIND)\n"
                "  • Expert Mode: problem.solve(hjb_solver=hjb, fp_solver=fp)\n"
                "  • Auto Mode: problem.solve() [no scheme/solver params]"
            )

        # Safe Mode: the pair of a named scheme
        if safe_mode:
            from mfgarchon.types import NumericalScheme

            if isinstance(scheme, str):
                try:
                    scheme = NumericalScheme(scheme)
                except ValueError:
                    raise ValueError(
                        f"Unknown scheme string: {scheme!r}. Valid schemes: {[s.value for s in NumericalScheme]}"
                    ) from None

            hjb_solver, fp_solver = create_paired_solvers(
                problem=self,
                scheme=scheme,
                validate_duality=True,
            )

            if verbose:
                from mfgarchon.utils.mfg_logging import get_logger

                logger = get_logger(__name__)
                logger.info(f"Safe Mode: Created dual solver pair for {scheme.value}")

        # Expert Mode: the caller's own pair
        elif expert_mode:
            if hjb_solver is None or fp_solver is None:
                raise ValueError(
                    "Expert Mode requires BOTH hjb_solver and fp_solver. "
                    "You provided only one. Either:\n"
                    "  • Provide both: problem.solve(hjb_solver=hjb, fp_solver=fp)\n"
                    "  • Use Safe Mode: problem.solve(scheme=NumericalScheme.FDM_UPWIND)\n"
                    "  • Use Auto Mode: problem.solve() [omit both]"
                )

            # It warns where the two are of different scheme families, neither of them GENERIC
            result = check_solver_duality(hjb_solver, fp_solver, warn_on_mismatch=True)

            if verbose and not result.is_valid_pairing():
                from mfgarchon.utils.mfg_logging import get_logger

                logger = get_logger(__name__)
                logger.warning(
                    f"Expert Mode: Non-dual solver pair detected!\n"
                    f"  HJB: {type(hjb_solver).__name__} ({result.hjb_family})\n"
                    f"  FP: {type(fp_solver).__name__} ({result.fp_family})\n"
                    f"  Status: {result.status.value}\n"
                    f"  Why: {result.message}\n"
                    f"This may lead to poor convergence or Nash gap issues.\n"
                    f"Consider using Safe Mode for guaranteed duality."
                )

        else:
            # Auto Mode: the scheme recommended for the geometry
            recommended_scheme = get_recommended_scheme(self)

            hjb_solver, fp_solver = create_paired_solvers(
                problem=self,
                scheme=recommended_scheme,
                validate_duality=True,
            )

            if verbose:
                from mfgarchon.utils.mfg_logging import get_logger

                logger = get_logger(__name__)
                logger.info(f"Auto Mode: Selected {recommended_scheme.value} (geometry-based recommendation)")

        # The backend comes from the config; the damping is the one read above
        from mfgarchon.config.translator import (
            backend_config_to_kwargs,
            check_logging_config,
        )

        _backend_kw = backend_config_to_kwargs(config.backend)
        check_logging_config(config.logging)

        solver = FixedPointIterator(
            problem=self,
            hjb_solver=hjb_solver,
            fp_solver=fp_solver,
            # The iterator reads only `picard` from a config, which this route has read: it holds none, and meets one
            # statement of each setting
            damping=damping,
            # No volatility= override: each solver reads this problem's own volatility, with its declared kind. A pair
            # built from another problem's volatility is refused by the iterator's pairing guard.
            **_backend_kw,
        )

        return solver.solve(
            max_iterations=max_iterations,
            tolerance=tolerance,
            absolute_tolerance=absolute_tolerance,
            stop=stop,
            verbose=verbose,
        )

    # === The model/domain/conditions form with one part changed ===

    def with_model(self, model: Any) -> MFGProblem:
        """A new problem with another Model. Only the model/domain/conditions form has it."""
        if self._v1_model is None:
            raise ValueError("with_model() requires a problem created with model/domain/conditions")
        self._refuse_a_rebuild_that_drops("with_model()")
        return self._rebuilt(model=model)

    def with_domain(self, domain: Any) -> MFGProblem:
        """A new problem on another domain. Only the model/domain/conditions form has it.

        A problem that holds values at its domain's points refuses a domain with other points, since the values are not
        moved to them: a volatility with one value or one tensor per point, ``nonlocal_operator``, and a source that
        ``create_lions_source`` or ``create_nonlocal_source`` returned. Values that a function or an object of the
        caller's keeps to itself are not seen. A domain with the same points, such as one with other boundary conditions,
        is taken."""
        if self._v1_model is None:
            raise ValueError("with_domain() requires a problem created with model/domain/conditions")
        self._refuse_a_rebuild_that_drops("with_domain()")
        rebuilt = self._rebuilt(domain=domain)
        held = self._held_at_its_points()
        how = how_points_differ(rebuilt.geometry, self.geometry) if held else None
        if how is not None:
            from mfgarchon.utils.validation import ValidationError

            raise ValidationError.from_message(
                f"with_domain(): the new domain has other points than this problem's ({how}), and what this problem holds "
                f"at its points is not moved to them: {', '.join(held)}. Build a new MFGProblem on the new domain, with "
                "each given for its points; a volatility given as a callable of x holds on any domain.",
                location=held[0],
            )
        return rebuilt

    def _held_at_its_points(self) -> list[str]:
        """The names of the inputs this problem holds as arrays over its domain's points."""
        constant_ndim = 2 if self._volatility_kind == "tensor" else 0
        at_points = {
            "volatility": isinstance(self._volatility, np.ndarray) and self._volatility.ndim > constant_ndim,
            "nonlocal_operator": self.nonlocal_operator is not None,
            "source_term_hjb": is_built_at_points(self.source_term_hjb),
            "source_term_fp": is_built_at_points(self.source_term_fp),
        }
        return [name for name, held in at_points.items() if held]

    def with_conditions(self, conditions: Any) -> MFGProblem:
        """A new problem with other Conditions. Only the model/domain/conditions form has it.

        A problem that holds a volatility field with a time axis refuses another ``T``: the rows record no times, so
        they would be read as a field of ``t`` stretched to the new horizon."""
        if self._v1_model is None:
            raise ValueError("with_conditions() requires a problem created with model/domain/conditions")
        self._refuse_a_rebuild_that_drops("with_conditions()")
        rebuilt = self._rebuilt(conditions=conditions)
        if rebuilt.T != self.T and self._holds_a_volatility_field_in_time():
            from mfgarchon.utils.validation import ValidationError

            raise ValidationError.from_message(
                f"with_conditions(): this problem's volatility is a field with one row per time level of T = "
                f"{float(self.T)!r}, and the new conditions have T = {float(rebuilt.T)!r}. The rows record no times and are "
                "never resampled. Build a new MFGProblem on the new conditions, from a Model whose volatility is sampled "
                "over that horizon, or give the volatility as a callable of t.",
                location="volatility",
            )
        return rebuilt

    def _holds_a_volatility_field_in_time(self) -> bool:
        from mfgarchon.utils.validation import validate_field_shape

        volatility = self._volatility
        if self._volatility_kind != "field" or not isinstance(volatility, np.ndarray):
            return False
        return validate_field_shape(volatility, self.spatial_shape, "volatility").context["is_temporal"] is True

    def _refuse_a_rebuild_that_drops(self, method: str) -> None:
        """Refuse by name what this problem's declaration lists: ``method``, the call as a message names it, builds an
        `MFGProblem`, which holds none of it, so each would be dropped from the problem it returns. The advice is
        each input's own, as a route's refusal gives it."""
        declared = self._inputs_some_route_refuses()
        if declared:
            raise NotImplementedError(
                f"{method} builds an MFGProblem, which does not hold {', '.join(declared)}, held by this "
                f"{type(self).__name__}: each would be dropped. {advice_for(declared)} (#3018)."
            )

    def _rebuilt(self, **changes: Any) -> MFGProblem:
        """This problem, of the model/domain/conditions form, built again from the inputs it was built from, with
        ``changes`` in their place.

        The one owner of what a rebuild carries: ``solve(Nt=)``, ``with_model``, ``with_domain`` and
        ``with_conditions`` all read it, so an input the constructor accepted is not dropped by one of them. The
        constructor's own validation runs again on the result. It builds ``MFGProblem``, not ``type(self)``.
        """
        inputs = {"model": self._v1_model, "domain": self.geometry, "conditions": self._v1_conditions, "Nt": self.Nt}
        return MFGProblem(**{**inputs, **self._v1_inputs, **changes})

    # There is no with_volatility() or with_T(): the volatility is the Model's, and T the Conditions'
