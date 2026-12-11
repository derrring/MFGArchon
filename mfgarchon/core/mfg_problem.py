from __future__ import annotations

import dataclasses
import inspect
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, cast

import numpy as np

# Import MFGComponents and mixins from the dedicated module
from mfgarchon.core.mfg_components import (
    ConditionsMixin,
    HamiltonianMixin,
    MFGComponents,
    _ComponentsBuiltFromAModel,
    hold_for_a_problem,
    mark_as_built_from_a_model,
    own_copy_for_a_problem,
)
from mfgarchon.core.model import derive_the_hamiltonian_and_lagrangian, mark_as_composed_by_a_problem
from mfgarchon.core.route_inputs import (
    ADVICE_BY_NAME,
    INPUT_ADVICE,
    INPUTS,
    LATE_BOUNDARY_CONDITION_ADVICE,
    NOT_READING_A_LATE_BOUNDARY_CONDITION,
    RETIRED_NAMES,
    ReadBy,
    advice_for,
    refuse_what_this_route_does_not_read,
)

# Issue #543: Runtime import for isinstance() checks
from mfgarchon.geometry.grids.tensor_grid import points_are_grid_nodes
from mfgarchon.geometry.protocol import GeometryProtocol  # noqa: TC001
from mfgarchon.operators.interaction.energy_functionals import (
    energy_a_source_reads,
    every_energy_summed_in,
    nodes_an_energy_was_bound_on,
)

# Deprecation utilities (Issue #616, #666)
from mfgarchon.types.callable_protocols import (
    POTENTIAL_SLOTS,
    REGION_SLOTS,
    SOURCE_TERM_SLOTS,
    VOLATILITY_SLOTS,
    Slots,
    _remembered,
    bind_user_callable,
    bound_attribute,
    coordinate_tuple,
    refuse_methods_out_of_order,
)
from mfgarchon.utils.numerical.quadrature import integrate_on_weights, trailing_axes

# Use unified nD-capable BoundaryConditions from conditions.py

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mfgarchon.core.model import Conditions, CouplingCost, Model
    from mfgarchon.geometry.boundary import BoundaryConditions
    from mfgarchon.geometry.graph.network_geometry import NetworkGeometry
    from mfgarchon.operators.interaction.energy_functionals import EnergyFunctional
    from mfgarchon.operators.interpolation.projection import GeometryProjector


@dataclass(frozen=True)
class CouplingBinding:
    """A coupling cost bound for one HJB evaluation: its energy, the points it was bound on, in the order of the
    density the energy reads, and the cost it was bound from, the problem's ``declared_coupling_cost`` (#1642 stage
    1b-2). The model's type, which `MFGProblem.terminal_value` reads, so it lives with the problem (#2938, stage 2c).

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
    """``problem.<name>`` at one time slice, through its binding (#2375 ruling 8).

    The one place a problem's ``source_term_hjb`` or ``source_term_fp`` is invoked.
    """
    coordinates = coordinate_tuple(x, problem.dimension)
    if np.ndim(m) > 1 and np.size(coordinates[0]) == np.size(m):  # one entry per coordinate, of the density's shape
        coordinates = coordinate_tuple(coordinates, problem.dimension, shape=np.shape(m))
    return bound_attribute(problem, name, SOURCE_TERM_SLOTS, role=name)(x=coordinates, m=m, v=v, t=t)


def problem_coupling_binding(problem: MFGProblem) -> CouplingBinding | None:
    """The problem's own binding of ``Model.coupling_cost``: ``problem.coupling_energy`` on the grid's nodes, the rows
    of ``geometry.get_spatial_grid()``; None where the problem binds none, on a geometry that is not a grid, or with no
    cost (#1642)."""
    energy = problem.coupling_energy
    if energy is None:
        return None
    return CouplingBinding(
        energy, np.asarray(problem.geometry.get_spatial_grid(), dtype=float), problem.declared_coupling_cost
    )


def wall_values(penalty: Any, x: Any) -> NDArray:
    """The soft wall's values at ``x``, as the Hamiltonian's composed potential reads them: the bound ``state_penalty``'s
    return as floats, so a return that holds no number is NaN there. The one read of the wall, which the composition
    and `_refuse_a_non_finite_source` both make (#2974)."""
    return np.asarray(penalty(x=x), dtype=float)


def _coupling_part(energy: EnergyFunctional, nodes: NDArray, m_t: NDArray, x: NDArray, t: float) -> NDArray:
    """The coupling cost's part of the HJB source: ``delta F / delta m`` at the density slice ``m_t``, evaluated at
    ``x`` (#1642).

    ``nodes`` are the points F was bound on (`CouplingBinding`): on a grid, the rows of ``geometry.get_spatial_grid()``
    in the grid's C order; for HJB-FEM, its dofs. ``m_t`` is flattened in that order. At those points, in that order,
    the part is ``flat_derivative``. At other points -- a solver's own, such as HJB-GFDM's collocation points, or the
    nodes in another order -- it is ``flat_derivative_at``, which the bound energy has when it is a
    `PointwiseFlatDerivative` and is refused by name when it is not (stage 1b-1).
    """
    from mfgarchon.operators.interaction.energy_functionals import PointwiseFlatDerivative

    flat = np.asarray(m_t, dtype=float).ravel()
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
            "solve with a solver that evaluates at the grid's nodes -- HJB-FDM, HJB-SL, or HJB-WENO in 1-D (#1642)."
        )
    values = np.asarray(energy.flat_derivative_at(flat, points, t=t), dtype=float)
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
    """How a problem integrates a field over space: its per-node weights, and the name of the measure (#2555).

    ``weights`` is shaped like the spatial field. :meth:`integrate` is ``sum(f * weights)`` over the TRAILING axes,
    so a ``(time, *spatial)`` history integrates to one value per time row. It is the measure's only expression,
    and a consumer that needs the weights themselves reads ``weights`` rather than rebuilding them (#1642).
    Returned by :meth:`MFGProblem.spatial_measure`.

    The norms of a field under this measure have one owner, these methods (#2566): :meth:`l1`, :meth:`l2` and
    :meth:`linf`. Each reduces the trailing axes as :meth:`integrate` does. Code below ``core`` cannot import the
    measure, so it takes the norm as a capability from its caller, as `sweep_change` takes ``l2``. :meth:`mean` and
    :meth:`osc` take ``rows``, a boolean mask of the weights' shape, and are then the measure restricted to those
    rows (#1885).
    """

    weights: NDArray
    name: str

    def integrate(self, field: NDArray) -> Any:
        return integrate_on_weights(field, self.weights, f"the {self.name} measure's weights")

    def l1(self, field: NDArray) -> Any:
        """The L1 norm under this measure: ``integrate(|f|)``."""
        return self.integrate(np.abs(np.asarray(field, dtype=float)))

    def l2(self, field: NDArray) -> Any:
        """The L2 norm under this measure: ``sqrt(integrate(f**2))``."""
        return np.sqrt(self.integrate(np.square(np.asarray(field, dtype=float))))

    def linf(self, field: NDArray) -> Any:
        """The L-infinity norm on this measure's nodes: ``max |f|`` over the trailing axes."""
        arr = np.asarray(field, dtype=float)
        return np.max(np.abs(arr), axis=trailing_axes(arr, self.weights, f"the {self.name} measure's weights"))

    def mean(self, field: NDArray, rows: NDArray | None = None) -> Any:
        """The mean under this measure, ``integrate(f) / integrate(1)``; with ``rows``, over those rows in the
        measure restricted to them (#1885). An empty ``rows`` has no mean and is refused."""
        weights = self._restricted_weights(rows)
        if not np.any(weights):
            raise ValueError(f"the {self.name} measure restricted to rows {rows!r} has no mass, so no mean (#1885)")
        what = f"the {self.name} measure's weights"
        return integrate_on_weights(field, weights, what) / float(np.sum(weights))

    def osc(self, field: NDArray, rows: NDArray | None = None) -> Any:
        """The oscillation under this measure, ``l2(f - mean(f))``, which no constant changes; with ``rows``, in the
        measure restricted to them (#1885). Over an empty ``rows`` it is 0, the norm in the zero measure."""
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
    """Whether the two geometry arguments are the same geometry (Issue #1765).

    Identity, not equality. Three attempts at proving two separately-constructed geometries
    describe the same discretisation each shipped a defect that a review had to find:

    - comparing a fixed list of attribute names accepted a pair as soon as ANY ONE matched, so
      two ``Mesh2D`` differing tenfold in ``mesh_size`` compared equal;
    - comparing ``get_collocation_points()`` assumed a uniform accessor, but that method is a
      deterministic accessor on grids, raises on an ungenerated ``Mesh2D``, is a *sampler* with a
      required argument on ``Hyperrectangle``, and a fresh random draw on ``ImplicitDomain``;
    - comparing instance state via ``vars()`` conflated the discretisation with the object's
      lifecycle, so a grid that had merely been USED (a populated ``_flattened_cache``) stopped
      equalling an identical fresh one, and two identically-built ``Mesh1D`` were refused because
      ``MeshData.__eq__`` returns an array.

    Each attempt was a cleverer structural comparison and each had a case it did not anticipate.
    Identity has none: it cannot be fooled, it costs nothing, and its only failure direction is
    refusing something that would have been fine -- which is loud, and which the error message
    tells the caller how to resolve in one edit. A silent wrong answer is the thing being
    prevented; over-refusing is not that.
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

    Per point is how every solver that evaluates a callable volatility reads its array output. The
    exception is an output whose trailing axes are (d, d) and which is not simply one value per
    evaluation point: a constant (d, d) tensor, a per-point tensor, or -- on a d x d grid, where the
    two readings coincide -- either. There the library does not guess (#2375 ruling 6). A 3-D grid
    shaped (Nx, 3, 3) returns one value per point with trailing (3, 3) axes, and is read per point.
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


_BUILT = "_init_returned"
_BOUNDARY_CONDITIONS_AS_BUILT = "_boundary_conditions_as_built"
_ABSENT = object()

# Where each parameter of MFGProblem.__init__ is given, in each form, as the refusal of an assignment of it advises (#3018
# stage 2, lines 66 and 68)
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
# (#3018 stage 2, lines 66 and 68)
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
# The private names MFGProblem.__init__ and the methods it calls assign, each with the input that gives it (#3018 stage 2,
# lines 66 and 68). The caches `bound_attribute` writes, `_<name>_binding`, are not among them: the library writes them
# after construction (#3018, 7281022398, part 2).
_PRIVATE_ADVICE: dict[str, str] = {
    "_components_inputs": "It is what the components= form was given: give those inputs to the constructor",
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
    "_graph_generation": "It is the network's graph generation the problem was built on: give the geometry as geometry= "
    "or domain=",
    "_hamiltonian": "It is derived from the Hamiltonian or Lagrangian the problem was given, with its soft wall or its "
    "network: give those to the constructor",
    "_lagrangian": "It is derived from the Hamiltonian or Lagrangian the problem was given, with its soft wall or its "
    "network: give those to the constructor",
    _BOUNDARY_CONDITIONS_AS_BUILT: "It is the components' boundary_conditions as built: give them to the constructor",
    _BUILT: "MFGProblem.__init__ sets it as it returns",
}
_NEW_NAME_ADVICE = (
    "Set it before super().__init__(), or keep it in the components' parameters: MFGComponents(parameters=) in the "
    "components= form, or problem.components.parameters[...] = in either form"
)
# The read-only properties among the accessors, each with what it derives from (#3018 stage 2, line 68)
_READ_ONLY_ADVICE: dict[str, str] = {
    "Nt_points": "It is read-only, derived from Nt: give Nt=",
    "is_cartesian": "It is read-only, derived from the geometry: give the geometry as geometry= or domain=",
    "is_implicit": "It is read-only, derived from the geometry: give the geometry as geometry= or domain=",
}


def _assigned_by_its_constructor(cls: type) -> dict[str, tuple[str, str]]:
    """Each name a constructor of ``cls``'s MRO writes through `MFGProblem._hold`, with the class whose constructor it is
    and its advice: the tables `_assigned_by_the_constructor` on each class, merged along the MRO (#3018 stage 2, line
    66)."""
    table: dict[str, tuple[str, str]] = {}
    for base in reversed(cls.__mro__):
        for name, advice in vars(base).get("_assigned_by_the_constructor", {}).items():
            table[name] = (base.__name__, advice)
    return table


def _assignment_refused(problem: MFGProblem, name: str) -> str | None:
    """Why ``problem.<name> = ...`` is refused at its own line, or None where it is not (#3018 stage 2, line 66).

    - A name of the constructor tables (`_assigned_by_its_constructor`) is written only by its constructor, through
      `MFGProblem._hold`: an assignment of one is refused at any time, a dataclass field's and a ``__setstate__``'s
      with advice of their own (rulings 4 and 6 of 7282101610).
    - Any other private name is not judged.
    - Any other public name is assigned before MFGProblem.__init__ has returned on the instance (`_BUILT`), and refused
      after, with the advice for what the class defines it as, or for a name nothing defines. Where the class defines it
      as a data descriptor, a property with a setter among them, the descriptor runs, and each assignment it makes is
      judged here in turn.
    A write that does not pass ``__setattr__`` is not judged: ``object.__setattr__``, the instance's ``__dict__``, an
    object changed in place, state ``MFGProblem.__setstate__`` restores, or a private method called on a built problem.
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
    if name.startswith("_") or not problem.__dict__.get(_BUILT):
        return None
    static = inspect.getattr_static(type(problem), name, _ABSENT)
    if callable(getattr(type(static), "__set__", None)) and not (isinstance(static, property) and static.fset is None):
        return None
    if name in INPUTS:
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
        f"{holder}.{name} assigned after MFGProblem.__init__ returned: a public name is assigned on a problem only before "
        f"MFGProblem.__init__ returns. {advice[0].upper() + advice[1:]} (#3018)."
    )


#: Within this relative tolerance of the largest magnitude, an energy's weights and nodes, and a binding's nodes, count as
#: this problem's (#3028 plan v4). A grid's weights built from its spacing differ from ``spatial_measure().weights`` by
#: rounding alone; distinct grids differ by their spacing or their nodes.
SAME_MEASURE_RTOL = 1e-12


def _apart(given: Any, own: Any) -> str | None:
    """How ``given`` differs from ``own`` beyond ``SAME_MEASURE_RTOL`` of own's largest magnitude, or None (#3028)."""
    given, own = np.asarray(given, dtype=float), np.asarray(own, dtype=float)
    if given.shape != own.shape:
        return f"{np.shape(given)[0]} against {np.shape(own)[0]}"
    scale = float(np.max(np.abs(own))) if own.size else 0.0
    gap = float(np.max(np.abs(given - own))) if own.size else 0.0
    if gap <= SAME_MEASURE_RTOL * scale:
        return None
    return f"max |difference| {gap:.4e}, beyond {SAME_MEASURE_RTOL:g} of the largest, {scale:.4e}"


def _set_leaves(section: Any, where: str) -> list[tuple[str, Any, str]]:
    """Each field the caller set in a config section and in the sub-models it holds, as (where, the model holding it, its
    name): the statements a hand-built solver's side meets (#2922). A sub-model the caller set is itself a statement, and
    it is read whether or not it was set, since a field assigned on it is set there (`model_fields_set`)."""
    from mfgarchon.config.core import BaseConfig

    leaves: list[tuple[str, Any, str]] = []
    for name in type(section).model_fields:
        value = getattr(section, name)
        if name in section.model_fields_set:
            leaves.append((where, section, name))
        if isinstance(value, BaseConfig):
            leaves.extend(_set_leaves(value, f"{where}.{name}"))
    return leaves


class MFGProblem(HamiltonianMixin, ConditionsMixin):
    """
    Unified MFG problem class that can handle both predefined and custom formulations.

    This class serves as the single constructor for all MFG problems:
    - Default usage: Uses built-in Hamiltonian (standard MFG formulation)
    - Custom usage: Accepts MFGComponents for full mathematical control

    Inherits from two mixins:

    HamiltonianMixin (mathematical Hamiltonian):
    - H(): Hamiltonian function
    - dH_dm(): Hamiltonian derivative w.r.t. density
    - get_hjb_hamiltonian_jacobian_contrib(): Jacobian for Newton methods
    - get_hjb_residual_m_coupling_term(): Coupling terms

    ConditionsMixin (problem setup):
    - get_boundary_conditions(): Boundary condition accessor
    - _setup_custom_initial_density(): Initial density setup
    - _setup_custom_final_value(): Final value setup

    Sign conventions (#2375 ruling 3)
    ---------------------------------
    Every scalar field that enters the HJB equation is **cost-signed**: a positive value raises
    the value function ``u`` and repels agents. Written with all of them on the right-hand side,

        -u_t + H_control(Du) - (sigma^2/2) Lap u = V + f(m) + S

    - ``SeparableHamiltonian(potential=V, coupling=f)``: ``V`` and ``f`` live inside ``H``, which
      carries them as ``H = H_control - V - f``. An attractive well at ``x_c`` is a bowl,
      ``V = +0.5 * C * (x - x_c)**2``.
    - ``MFGProblem(source_term_hjb=S)``: ``S`` stays on the right-hand side, because it may depend
      on ``u``. The residual subtracts it (``Phi_U -= source_term`` in base_hjb.py).

    So the same effect through either channel takes an input of the SAME sign.
    """

    # Methods a subclass may define that take #2375 ruling 8's order, checked at class creation. A subclass that adds
    # such methods declares them here too; the tables are merged along the MRO. An MFGProblem declares none: a
    # subclass's `hamiltonian` and `running_cost` are retired inputs, refused at every route (#3018 stage 2).
    _ruling8_methods: ClassVar[dict[str, Slots | None]] = {}
    # The names MFGProblem.__init__ writes, and only there, through `_hold`, each with its advice (#3018 stage 2, line 66).
    # A subclass whose constructor writes names of its own declares them here too; the tables are merged along the MRO.
    _assigned_by_the_constructor: ClassVar[dict[str, str]] = {**_PARAMETER_ADVICE, **_DERIVED_ADVICE, **_PRIVATE_ADVICE}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        table: dict[str, Slots | None] = {}
        for base in reversed(cls.__mro__):
            table.update(vars(base).get("_ruling8_methods", {}))
        refuse_methods_out_of_order(cls, table)

    def __setattr__(self, name: str, value: Any) -> None:
        """Assign ``name``, refused at this line where `_assignment_refused` refuses it (#3018 stage 2, line 66)."""
        refused = _assignment_refused(self, name)
        if refused is not None:
            raise NotImplementedError(refused)
        object.__setattr__(self, name, value)

    def _hold(self, name: str, value: Any) -> None:
        """Write ``name``, a name of a constructor table, as its constructor does: the one writer of a table name, a
        deliberate write that ``__setattr__`` does not judge (#3018 stage 2, line 66). A structural test confines its
        calls to the constructors and the functions MFGProblem.__init__ calls. A class that defines the name as a data
        descriptor, a property among them, is refused: its getter would stand in for what was written (ruling 5 of
        7282101610)."""
        if callable(getattr(type(inspect.getattr_static(type(self), name, None)), "__set__", None)):
            raise NotImplementedError(
                f"{type(self).__name__} defines {name} as a property or another data descriptor, and the problem's "
                f"constructor writes {name}, since it builds the problem from it. Remove it from the class, and pass the "
                "value to the constructor (#3018)."
            )
        object.__setattr__(self, name, value)

    # Type annotations for geometry attributes (Phase 6 of Issue #435)
    # These are always non-None after __init__ completes
    geometry: GeometryProtocol
    hjb_geometry: GeometryProtocol | None
    fp_geometry: GeometryProtocol | None
    # What the constructor writes through `_hold`, which a type checker does not read as an assignment (#3018 stage 2,
    # line 66): each declared with the type it was inferred to have from its assignment at 6d7ac116, but
    # `solver_compatible`, declared there as a dict and written as the list `_detect_solver_compatibility` builds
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
    spatial_bounds: list[tuple[float, float]]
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
    _components_inputs: dict[str, Any]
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
    _graph_generation: int
    _hamiltonian: Any
    _lagrangian: Any

    # The volatility is the read-only property `volatility`, and the diffusion `A = 1/2 Sigma Sigma^T` is derived from
    # it (#2375 ruling 6).

    def __init__(
        self,
        # === The model/domain/conditions form (Issue #875) ===
        model: Any | None = None,  # Model instance (game rules)
        domain: GeometryProtocol | None = None,  # Spatial geometry
        conditions: Any | None = None,  # Conditions instance (time + IC/TC)
        constraints: list | None = None,  # Refused when given: no solve reads it (#2678)
        # === The components= form (planned to be replaced by model/domain/conditions; #2184) ===
        # N-D grid parameters
        spatial_bounds: list[tuple[float, float]] | None = None,
        spatial_discretization: list[int] | None = None,
        # Complex geometry parameters (NEW)
        geometry: GeometryProtocol | None = None,
        # Dual geometry parameters (Issue #257)
        hjb_geometry: GeometryProtocol | None = None,
        fp_geometry: GeometryProtocol | None = None,
        # Time domain parameters
        T: float | None = None,
        Nt: int | None = None,
        time_domain: tuple[float, int] | None = None,  # Alternative to T/Nt
        # Physical parameters (#2375 ruling 6): volatility= is Sigma, diffusion= is A = 1/2 Sigma Sigma^T
        diffusion: float | NDArray[np.floating] | Callable | None = None,  # PDE diffusion A
        volatility: float | NDArray[np.floating] | Callable | None = None,  # SDE volatility Sigma
        volatility_kind: str | None = None,  # "field" | "tensor"; required for an array
        drift: float | NDArray[np.floating] | Callable | None = None,  # Refused when given (#2678)
        # Advanced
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
        Initialize MFG problem with support for all spatial dimensions and domain types.

        Supports three initialization modes:
        1. N-D grid mode: Specify spatial_bounds, spatial_discretization
        2. Geometry mode: Specify geometry object, a network geometry among them
        3. Custom components: Full mathematical control via MFGComponents

        For a 1D grid, use the geometry-first API:
            geometry=TensorProductGrid(bounds=[(xmin, xmax)], Nx_points=[Nx + 1])

        Args:
            spatial_bounds: List of (min, max) tuples for each dimension
                           Example: [(0, 1), (0, 1)] for 2D unit square
            spatial_discretization: Interval count per dimension (Nx); the grid has Nx + 1
                                   points per axis. Example: [50, 50] for a 51×51 grid
            geometry: BaseGeometry object for complex domains (unified mode)
            hjb_geometry / fp_geometry: Must be specified together AND must be the SAME OBJECT.
                Two separately-constructed geometries raise NotImplementedError even when they are
                built identically (Issue #1765) -- the check is identity, not equality, because
                three attempts at deciding whether two objects describe the same discretisation
                each shipped a wrong answer. Nothing downstream resamples between two geometries,
                so bind one object to both names, or drive GeometryProjector yourself.
            hjb_geometry: Geometry for HJB solver (dual geometry mode, Issue #257)
            fp_geometry: Geometry for FP solver (dual geometry mode, Issue #257)
                        Note: Both hjb_geometry and fp_geometry must be specified together
            T, Nt, time_domain: Time domain parameters (T, Nt) or tuple (T, Nt)
            volatility: The SDE volatility Sigma in dX = alpha dt + Sigma dW (#2375 ruling 6).
                Held as supplied on ``problem.volatility``; the PDE diffusion
                A = 1/2 Sigma Sigma^T is derived from it on ``problem.diffusion``.
                - None (and no diffusion=): deterministic, Sigma = 0
                - float: constant isotropic sigma
                - ndarray: needs ``volatility_kind`` -- there is no default
                - Callable: state-dependent Sigma(t, x, m)
                Mutually exclusive with diffusion=. ``sigma=`` is retired and raises.
            volatility_kind: How an array volatility (or an array diffusion=) is read:
                ``"field"`` -- isotropic per-point sigma, shape ``spatial_shape``;
                ``"tensor"`` -- trailing ``(d, k)`` axes are the noise matrix, constant
                ``(d, k)`` or ``(*spatial_shape, d, k)``. Required for an array, refused for
                a scalar. A ``(d, d)`` tensor and a d x d field have the same shape, which is
                why the library does not guess.
            diffusion: The PDE diffusion A (D = sigma^2/2 in the scalar case). Converted to the
                volatility it implies -- sqrt(2D), or for a tensor the symmetric square root of
                2A -- so ``problem.volatility`` is always Sigma. Same types as volatility=, with
                the same ``volatility_kind`` rule for an array. Mutually exclusive with volatility=.
            constraints: Refused when given: no solve reads it (#2678).
            drift: Refused when given: no solver reads a problem-level drift (#2678). The refusal names the routes.
            components: Optional MFGComponents for custom problem definition
            suppress_warnings: Skip the computational-feasibility check, which runs only when the library builds the
                grid itself, from spatial_bounds= or the default domain. True is refused on a geometry or a network,
                where nothing reads it (#2678).
            source_term_hjb, source_term_fp: Source terms on the HJB and FP right-hand sides (sign convention below).
            nonlocal_operator: LinearOperator for integro-differential terms J[v].
            state_penalty, state_penalty_scale: A cost-signed soft wall and its amplitude, composed into H's potential.

        Examples:
            # Mode 1: 1D grid via geometry-first API
            geometry = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[101])
            problem = MFGProblem(geometry=geometry, T=1.0, Nt=100)

            # Mode 2: N-D grid
            problem = MFGProblem(
                spatial_bounds=[(0, 1), (0, 1)],
                spatial_discretization=[50, 50],
                Nt=50
            )

            # Mode 3: Custom components
            components = MFGComponents(hamiltonian=SeparableHamiltonian(...), m_initial=..., u_terminal=...)
            problem = MFGProblem(
                spatial_bounds=[(0, 1)],
                spatial_discretization=[100],
                Nt=50,
                components=components
            )

            # Mode 5: Dual geometry (Issue #257) - REFUSED when the two geometries differ.
            # Nothing downstream honours the difference: the FP geometry was accepted and then
            # discarded, so the FP equation silently solved on the HJB grid (Issue #1765).
            # Differing geometries now raise NotImplementedError. To resample between two
            # resolutions, drive GeometryProjector explicitly:
            from mfgarchon.geometry import GeometryProjector, TensorProductGrid
            from mfgarchon.geometry.boundary import no_flux_bc
            hjb_grid = TensorProductGrid(bounds=[(0, 1)], Nx_points=[41], boundary_conditions=no_flux_bc(1))
            fp_grid = TensorProductGrid(bounds=[(0, 1)], Nx_points=[11], boundary_conditions=no_flux_bc(1))
            projector = GeometryProjector(hjb_geometry=hjb_grid, fp_geometry=fp_grid)
            m_on_fp = projector.project_hjb_to_fp(np.zeros(41))

            # Advanced: State-dependent volatility (callable)
            def density_dependent_volatility(t, x, m):
                return 0.1 * (1 + m)  # More noise in dense regions
            problem = MFGProblem(
                geometry=domain,
                volatility=density_dependent_volatility,
                time_domain=(1.0, 50)
            )

            # Advanced: Spatially varying volatility (array, isotropic per point)
            sigma_array = np.ones((51, 51)) * 0.1
            sigma_array[20:30, 20:30] = 0.5  # More noise in the center region
            problem = MFGProblem(
                geometry=domain,
                volatility=sigma_array,
                volatility_kind="field",
                time_domain=(1.0, 50)
            )

        """
        import warnings

        # =====================================================================
        # The model/domain/conditions form (Issue #875): Model + Domain + Conditions
        # =====================================================================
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

            # Check for conflicting legacy parameters
            # Note: Nt is allowed in the model/domain/conditions form — sets construction default
            # (can be overridden at solve() time)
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
            # rebuilds read (`_rebuilt`), so solve(Nt=) and with_* do not drop what the constructor accepted (#2667).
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

            # Translate to legacy parameters
            geometry = domain
            volatility = model.volatility
            volatility_kind = model.volatility_kind
            T = conditions.T
            # Nt must be provided — fail fast (no silent defaults)
            if Nt is None:
                raise ValueError(
                    "Nt (time discretization) is required. "
                    "Pass Nt= to MFGProblem() or use problem.solve(Nt=...).\n"
                    "  MFGProblem(model=..., domain=..., conditions=..., Nt=50)"
                )
            # A Model given a Lagrangian is not assembled in this form (#2429). The components form derives a Hamiltonian
            # from a SeparableLagrangian through the one derivation every problem's construction calls (#3028, M7).
            if model.lagrangian is not None:
                raise NotImplementedError(
                    "Automatic Legendre transform from Lagrangian to Hamiltonian is not yet implemented in the "
                    "model/domain/conditions form (#2429): give Model(hamiltonian=...), or give a SeparableLagrangian "
                    "to MFGComponents(lagrangian=...), which derives H from it."
                )
            # Build MFGComponents from Model + Conditions: built here, so they are the problem's own. The one deriver marks
            # them as built from a Model, whose coupling costs and volatility they hold no field for (#3028 plan v3 § 4.7)
            components = MFGComponents(
                hamiltonian=model.hamiltonian,
                u_terminal=conditions.u_terminal,
                m_initial=conditions.m_initial,
            )
            # Store the model/domain/conditions objects for solve() and with_*() methods
            self._hold("_v1_model", model)
            self._hold("_v1_conditions", conditions)
        else:
            self._hold("_v1_model", None)
            self._hold("_v1_conditions", None)
            self._hold("_v1_inputs", {})
            # This form's twin of `_v1_inputs`: every input it was given, held by reference before the normalisation
            # below. `_rebuilt` reads it, so a rebuild of a components-form problem carries its source, nonlocal
            # operator, ... -- StochasticMFGProblem.create_conditional_problem built its conditional problem by hand
            # from five fields and dropped them all (#2666). By reference is "as given" for `components` too: the
            # constructor writes into its own copy of them, never the caller's object, so a replay of this record
            # composes a soft wall once (#2702). It holds the problem's own copy, so a later change to the caller's object
            # does not reach a rebuild (#3028, M4).
            if isinstance(components, _ComponentsBuiltFromAModel):
                raise ValueError(
                    "MFGProblem(components=...) was given the components a model/domain/conditions problem's construction "
                    "built from its Model and Conditions (#3028). They hold no field for that Model's coupling_cost, "
                    "terminal_coupling, volatility or volatility_kind, and a problem built from them reads none of these "
                    "from them. Build it from the inputs that problem was given: MFGProblem(model=..., domain=..., "
                    "conditions=...) with its Model, domain and Conditions."
                )
            components = own_copy_for_a_problem(components)
            self._hold(
                "_components_inputs",
                {
                    "spatial_bounds": spatial_bounds,
                    "spatial_discretization": spatial_discretization,
                    "geometry": geometry,
                    "hjb_geometry": hjb_geometry,
                    "fp_geometry": fp_geometry,
                    "T": T,
                    "Nt": Nt,
                    "time_domain": time_domain,
                    "diffusion": diffusion,
                    "volatility": volatility,
                    "volatility_kind": volatility_kind,
                    "components": components,
                    "suppress_warnings": suppress_warnings,
                    "source_term_hjb": source_term_hjb,
                    "source_term_fp": source_term_fp,
                    "nonlocal_operator": nonlocal_operator,
                    "state_penalty": state_penalty,
                    "state_penalty_scale": state_penalty_scale,
                },
            )

        # Normalize parameter aliases
        if time_domain is not None:
            if T is not None or Nt is not None:
                raise ValueError("Specify EITHER (T, Nt) OR time_domain, not both")
            T, Nt = time_domain

        # --- volatility= / diffusion=: mutually exclusive (#811, #2375 ruling 6) ---
        if diffusion is not None and volatility is not None:
            raise ValueError("Specify at most one of: diffusion=, volatility=. Got both.")
        # Which of the two the problem was given, so advice names the one it can take (#1472)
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
            # Issue #1077 (case 3): reject a NEGATIVE scalar volatility (fail-fast). A scalar 0 is
            # the legitimate deterministic value, identical to passing nothing, so
            # MFGProblem(volatility=other.volatility) from a deterministic `other` does not raise.
            # Callable / array volatility (Issue #1248) is validated where it is evaluated.
            if isinstance(volatility, float) and volatility < 0:
                raise ValueError(
                    f"volatility (the SDE volatility) must be >= 0, got {volatility}. "
                    "Use volatility=0 or leave it unset for deterministic dynamics."
                )
            vola_value = volatility
        elif diffusion is not None:
            # D -> Sigma by the one reverse converter (a negative D is refused there, #811).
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

        # Issue #1077: T <= 0 is a degenerate (zero/inverted) time horizon — dt = T/Nt = 0
        # silently produces all-zero integration. Fail fast, consistent with MFGGridConfig's
        # T-positive validation. (Nt=0 is intentionally graceful — see test_mfg_problem_zero_nt.)
        if T is not None and T <= 0:
            raise ValueError(f"T (time horizon) must be > 0, got {T}.")

        # Set defaults for T, Nt if not provided
        if T is None:
            T = 1.0
        if Nt is None:
            Nt = 51

        # The volatility is held as supplied -- scalar, array or callable -- and never collapsed to
        # a representative scalar (#2376). A consumer that can only use a scalar asks
        # `scalar_volatility(problem.volatility, consumer=...)`, which refuses anything else.
        # Note (Issue #1085): mfgarchon SDE convention is **Itô**, not Stratonovich.
        # For constant sigma, the two coincide. For callable sigma(t, x, m) with
        # spatial dependence, users with Stratonovich-derived drift must apply
        # the correction `alpha_Ito = alpha_Strat - (1/2) sigma * d_x sigma`
        # before passing the drift. mfgarchon does NOT add this correction.
        self._hold("_volatility", vola_value)
        if callable(vola_value):  # bound at acceptance, by the one writer of the caches (#2375 ruling 8; #3018 stage 2)
            bound_attribute(self, "_volatility", VOLATILITY_SLOTS, role="volatility")
        self._hold("_volatility_kind", volatility_kind)

        # Extended PDE form fields (Issue #921).
        # These enable generalized MFG equations beyond the classical form:
        #   HJB: -du/dt + H(x,m,Du) - S_hjb = 0
        #   FP:  dm/dt - (sigma^2/2)Dm - div(m*alpha*) - S_fp = 0
        # source_term_hjb/fp: Callable(t, x, v, m) -> array (problem-level signature, #2375 ruling 8)
        # nonlocal_operator: LinearOperator for integro-differential terms J[v]
        # state_penalty: Callable(x) -> array, a COST-signed level-set penalty (soft wall).
        #   Composed into the Hamiltonian's potential, NOT into source_term -- see below.
        #
        # Sign convention (#2375 ruling 3)
        # --------------------------------
        # source_term_hjb enters the canonical HJB on the RIGHT-hand side:
        #     -u_t + H(x, m, Du) - (sigma^2/2) Lap u = S_hjb
        # The residual assembly SUBTRACTS it from H -- `base_hjb.py`'s
        # `Phi_U -= source_term`, on both the batch and per-point paths:
        #     F(u) = (u - u_next)/dt - (sigma^2/2) Lap u + H - S_hjb = 0
        # Consequence for the sign a user must pass:
        #   - A POSITIVE source_term_hjb raises the value / cost-to-go u, so it
        #     acts as a COST: agents are repelled from regions of large S_hjb.
        #   - A NEGATIVE source_term_hjb acts as a reward (attractive).
        # This is the SAME sign as `potential` and `coupling` in SeparableHamiltonian, which H
        # carries as -V - f (#2375 ruling 3).
        # For a repulsive congestion coupling F[m] (penalize crowding), write
        #     source_term_hjb = +gamma * dF/dm   (positive where crowded).
        # The callback receives the density SLICE m(t, .) at time t (Issue
        # #1285; see coupling/source_composition.compose_hjb_source), not the full
        # (Nt+1, Nx) trajectory. See the MFGProblem class docstring
        # "Sign conventions" note for the unified picture.
        self._hold("source_term_hjb", source_term_hjb)
        self._hold("source_term_fp", source_term_fp)
        # Bound at acceptance, so a signature that cannot be matched is refused here (#2375 ruling 8)
        for name in ("source_term_hjb", "source_term_fp"):
            if getattr(self, name) is not None:
                bound_attribute(self, name, SOURCE_TERM_SLOTS, role=name)
        self._hold("nonlocal_operator", nonlocal_operator)
        # A soft wall: `state_penalty(x)` is a COST, positive where the region is expensive.
        # It is `alpha`-free and `u`-free, which is what makes it a potential rather than a
        # constraint, and it is composed into H's potential V below. `state_penalty_scale`
        # MULTIPLIES it, where the retired `_penalty_eps` divided: a penalty amplitude is not a
        # regularisation parameter and `eps -> 0` is not its limit.
        #
        # Both are read ONCE, at construction, by the composition below. Assigning either
        # afterwards does nothing -- the closure has already captured them.
        self._hold("state_penalty", state_penalty)
        self._hold("state_penalty_scale", float(state_penalty_scale))

        # Initialize geometry-related attributes explicitly (Issue #543 - fail-fast principle)
        # These may be set by init methods, but should have explicit defaults
        self._hold("geometry", None)
        self._hold("hjb_geometry", None)
        self._hold("fp_geometry", None)
        self._hold("spatial_shape", None)
        self._hold("geometry_projector", None)  # Will be set if dual geometries provided
        self._hold("solver_compatible", {})
        self._hold("solver_recommendations", {})

        if hjb_geometry is not None and fp_geometry is not None:
            # Dual geometry mode: separate geometries for HJB and FP
            if geometry is not None:
                raise ValueError(
                    "Specify EITHER 'geometry' (unified) OR ('hjb_geometry', 'fp_geometry') (dual), not both"
                )
            # Issue #1765: dual geometry is accepted here and then ignored. This branch builds
            # `self.geometry_projector`, but NOTHING on the solver side reads it --
            # `grep -rn "geometry_projector" mfgarchon/` returns hits only inside this file, and
            # nothing under `mfgarchon/alg/` mentions `hjb_geometry` or `fp_geometry`. Below,
            # `_init_geometry(final_hjb_geometry, ...)` sets `self.geometry`, which is the single
            # attribute every solver reads, so the FP solver silently runs on the HJB grid.
            #
            # Measured: a 41-point HJB grid with an 11-point FP grid returned a density whose SPATIAL
            # axis is 41 -- the HJB grid's -- and the FP CFL log reported the HJB grid's dx=0.025.
            # No error, no warning, and
            # every downstream number -- mass, convergence rate, timings -- computed on a grid the
            # caller did not choose.
            #
            # Refusing is the honest state until the projector is wired: had the parameter simply
            # not existed, this call would have raised `TypeError`. `GeometryProjector` itself
            # works and stays usable directly; it is the MFGProblem plumbing that is missing.
            if not _same_geometry(hjb_geometry, fp_geometry):
                raise NotImplementedError(
                    "MFGProblem(hjb_geometry=..., fp_geometry=...) requires the SAME geometry "
                    "object for both (Issue #1765). Two geometries are accepted and a "
                    "GeometryProjector is built, but no solver reads it -- the FP solve would run "
                    "on the HJB grid and return a result that looks like what you asked for.\n"
                    "  - Same discretisation for both? Pass `geometry=` once, or bind one object "
                    "to both names.\n"
                    "  - Genuinely want two resolutions? Drive it yourself:\n"
                    "      from mfgarchon.geometry import GeometryProjector\n"
                    "      projector = GeometryProjector(hjb_geometry=a, fp_geometry=b)\n"
                    "      m_on_fp = projector.project_hjb_to_fp(m_on_hjb)\n"
                    "This compares identity, not equality: three attempts at deciding whether two "
                    "separately-built geometries describe the same discretisation each shipped a "
                    "wrong answer, and over-refusing is recoverable in one edit where a silent "
                    "wrong answer is not."
                )

            # Identical geometries are equivalent to the unified path and are allowed through.
            final_hjb_geometry = hjb_geometry
            final_fp_geometry = fp_geometry
            from mfgarchon.geometry import GeometryProjector

            self._hold(
                "geometry_projector",
                GeometryProjector(hjb_geometry=hjb_geometry, fp_geometry=fp_geometry, projection_method="auto"),
            )
        elif hjb_geometry is not None or fp_geometry is not None:
            # Partial dual geometry specification
            raise ValueError("If using dual geometries, both 'hjb_geometry' AND 'fp_geometry' must be specified")
        elif geometry is not None:
            # Unified geometry mode (backward compatible)
            final_hjb_geometry = geometry
            final_fp_geometry = geometry
        else:
            # No explicit geometry provided - will be handled by mode detection
            final_hjb_geometry = None
            final_fp_geometry = None

        # Detect initialization mode
        # For dual geometry, pass the hjb_geometry to mode detection
        geometry_for_detection = final_hjb_geometry if final_hjb_geometry is not None else geometry
        mode = self._detect_init_mode(spatial_bounds=spatial_bounds, geometry=geometry_for_detection)
        self._refuse_unread_inputs(
            mode,
            constraints=constraints,
            drift=drift,
            suppress_warnings=suppress_warnings,
            spatial_discretization=spatial_discretization,
        )

        # Dispatch to appropriate initializer
        if mode == "nd_grid":
            # Mode 1: N-dimensional grid
            self._init_grid(
                spatial_bounds,
                spatial_discretization,
                T,
                Nt,
                suppress_warnings,
                components.boundary_conditions if components is not None else None,
            )

        elif mode == "geometry":
            # Mode 2: Complex geometry
            self._init_geometry(
                final_hjb_geometry,
                T,
                Nt,
            )
            # For dual geometry mode, store both geometries explicitly
            if self.geometry_projector is not None:
                self._hold("hjb_geometry", final_hjb_geometry)
                self._hold("fp_geometry", final_fp_geometry)

        elif mode == "default":
            # Default: 1D unit interval with 51 grid points
            warnings.warn(
                "No spatial domain specified. Using default 1D domain: [0, 1] with 51 points.",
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

        # Store dual geometries (Issue #257)
        # For unified mode, both point to self.geometry (set by init methods)
        # For dual mode, these were already set above (lines 406-407)
        # Issue #543: Explicit None check instead of hasattr
        if self.hjb_geometry is None:
            self._hold("hjb_geometry", getattr(self, "geometry", None))
            self._hold("fp_geometry", getattr(self, "geometry", None))

        # Store custom components if provided: the problem's own copy, made above in the components= form, and built by
        # the model/domain/conditions form (#2702, #3028)
        self._hold("components", components)
        self._hold("is_custom", components is not None)
        if self.is_custom and self.components is not None:
            self._refuse_retired_parameter_keys(self.components.parameters)

        # Initialize arrays (Issue #670: unified naming)
        self.u_terminal: NDArray  # Terminal condition u(T, x)
        self.m_initialial: NDArray  # Initial density m(0, x)

        # Every piece of state the construction derives from its inputs, by the one deriver an unpickled or copied problem
        # calls too (#3028 plan v4): the model form's components' mark, the Hamiltonian and Lagrangian, a network's
        # binding, before anything reads it, and the soft wall's composition. A components BC on a network, which no
        # network solver reads, is refused by its owner below rather than dropped (#1472).
        unwalled = self._derive_what_the_routes_read()
        if self.is_network:
            self.get_boundary_conditions()
            # The graph this problem's sizes and conditions were built on, which a network solver checks (#1472)
            self._hold("_graph_generation", cast("NetworkGeometry", self.geometry).graph_generation)

        # Initialize functions
        self._initialize_functions()

        # The composed H is what the solvers read, so it is checked against the H before the wall (#2901)
        self._refuse_a_hamiltonian_whose_reads_disagree(unwalled)

        # Off a grid the HJB solver binds F and G as declared (stage 1b-2, stage 1b's G line), read with the binding
        # (#2745); a Model is frozen (#3018 stage 2, line 67). Held first: the one binding check reads them (#3028).
        self._hold("_declared_coupling_cost", None if self._v1_model is None else self._v1_model.coupling_cost)
        self._hold("_declared_terminal_coupling", None if self._v1_model is None else self._v1_model.terminal_coupling)
        # The coupling cost F and the terminal coupling G, each bound once to this problem's nodes and measure (#1642
        # stages 1 and 2). A rebuild binds them again: `_rebuilt` rebuilds from the Model.
        self._hold("_coupling_energy", self._bind_cost("coupling_cost"))
        self._hold("_terminal_energy", self._bind_cost("terminal_coupling"))
        # An energy handed in as a source, as create_lions_source returns it, is compared with this problem's measure as
        # a binding is, once the problem holds its geometry (#3028 plan v3.1)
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
        # iteration hands (#2974).
        if self.geometry is not None:
            from mfgarchon.utils.validation.functions import _refuse_a_non_finite_source

            _refuse_a_non_finite_source(self, after_binding=True)

        # Validate custom components if provided
        if self.is_custom:
            self._validate_hamiltonian_components()

        # Detect solver compatibility
        self._detect_solver_compatibility()

        # Line 51's allowance compares a route's boundary conditions with these; the problem's own components are held
        # from now on, and the problem is built (#3018 stage 2, line 66)
        self._hold(_BOUNDARY_CONDITIONS_AS_BUILT, self._components_boundary_conditions())
        hold_for_a_problem(self.components)
        self._hold(_BUILT, True)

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
        Initialize problem on a tensor-product Cartesian grid.

        Builds a ``TensorProductGrid`` from ``spatial_bounds`` and the per-dimension
        interval counts in ``spatial_discretization`` and stores the derived grid
        attributes. Used by the ``spatial_bounds=`` (n-D grid) and no-argument
        (default 1D) paths. The grid carries the components BC when one is given --
        the problem's BC owner then reads it there, as the grid's stored BC (#2530,
        row B9) -- and no-flux otherwise.

        Args:
            spatial_bounds: List of (min, max) tuples, one per dimension.
            spatial_discretization: Interval count per dimension (Nx); the grid
                allocates Nx + 1 points per axis. Defaults to 51 intervals per
                dimension when None.
            T: Terminal time.
            Nt: Number of time intervals.
            suppress_warnings: Skip the computational-feasibility check.
            boundary_conditions: The components BC, or None.
        """
        # Validate inputs
        if not spatial_bounds:
            raise ValueError("spatial_bounds must be a non-empty list of (min, max) tuples")

        dimension = len(spatial_bounds)

        if spatial_discretization is None:
            # Default: 51 intervals per dimension
            spatial_discretization = [51] * dimension
        elif len(spatial_discretization) != dimension:
            raise ValueError(
                f"spatial_discretization must have {dimension} elements (one per dimension), "
                f"got {len(spatial_discretization)}"
            )

        # Create TensorProductGrid for all dimensions (unified approach)
        from mfgarchon.geometry import TensorProductGrid
        from mfgarchon.geometry.boundary import no_flux_bc

        # Convert discretization to Nx_points (add 1 for point count vs intervals)
        Nx_points = [n + 1 for n in spatial_discretization]
        geometry = TensorProductGrid(
            bounds=spatial_bounds,
            Nx_points=Nx_points,
            boundary_conditions=boundary_conditions
            if boundary_conditions is not None
            else no_flux_bc(dimension=dimension),
        )

        # Store geometry for unified interface
        self._hold("geometry", geometry)

        # Set dimension from geometry
        self._hold("dimension", geometry.dimension)

        # Store n-D parameters
        self._hold("spatial_bounds", spatial_bounds)

        # The geometry owns the grid shape, as this comment always said. The three branches that
        # stood here recomputed it: the first two from `spatial_discretization` (agreeing with the
        # geometry by arithmetic, and identical to each other), the third from
        # `num_spatial_points`, which is a COUNT and not a shape -- so at d >= 4 this constructor
        # produced (prod(Nx),) where the `geometry=` constructor produced (Nx, Nx, Nx, Nx). #1888's
        # fork, one dimension further out, and undetectable until a caller checked the shape.
        self._hold("spatial_shape", tuple(geometry.get_grid_shape()))

        # Time domain
        self._hold("T", T)
        self._hold("Nt", Nt)
        self._hold("dt", T / Nt if Nt > 0 else 0.0)
        self._hold("tSpace", np.linspace(0, T, Nt + 1, endpoint=True))

        # Check computational feasibility and warn if needed
        if not suppress_warnings:
            self._check_computational_feasibility()

    def _check_computational_feasibility(self) -> None:
        """Warn about computational limits for high-dimensional problems."""
        import warnings

        MAX_PRACTICAL_DIMENSION = 4
        MAX_TOTAL_GRID_POINTS = 10_000_000  # 10 million

        # Calculate total grid points
        total_spatial_points = int(np.prod(self.spatial_shape))
        total_points = total_spatial_points * (self.Nt + 1)
        memory_mb = total_points * 8 / (1024**2)  # Assuming float64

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
        """Refuse an input no solve on this construction would read, by name (#2678). Accepted, each changed U and M by
        0.0 on the default solve, with nothing said. An input read on one route and dropped on another is refused on the
        route that drops it."""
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
        Detect which initialization mode to use based on provided parameters.

        Args:
            spatial_bounds: Spatial bounds (or None)
            geometry: Geometry object (or None)

        Returns:
            mode: One of "nd_grid", "geometry", "default"

        Raises:
            ValueError: If parameters are ambiguous or conflicting
        """
        # Count how many modes are specified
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
            # Exactly one mode specified
            for mode, is_set in mode_indicators.items():
                if is_set:
                    return mode

        # Should never reach here
        return "default"

    def _init_geometry(
        self,
        geometry: GeometryProtocol,
        T: float,
        Nt: int,
    ) -> None:
        """
        Initialize problem with geometry object implementing GeometryProtocol.

        Accepts any geometry type: TensorProductGrid, BaseGeometry,
        ImplicitDomain, NetworkGeometry, etc.

        Args:
            geometry: Any object implementing GeometryProtocol
            T, Nt: Time domain parameters
        """
        from mfgarchon.geometry import GeometryProtocol, validate_geometry

        # Validate geometry object implements GeometryProtocol
        if not isinstance(geometry, GeometryProtocol):
            raise TypeError(
                f"geometry must implement GeometryProtocol, got {type(geometry)}. "
                f"Use TensorProductGrid, BaseGeometry, ImplicitDomain, or NetworkGeometry."
            )

        # Validate geometry is properly implemented
        validate_geometry(geometry)

        # Store geometry
        self._hold("geometry", geometry)
        self._hold("dimension", geometry.dimension)

        # Time domain
        self._hold("T", T)
        self._hold("Nt", Nt)
        self._hold("dt", T / Nt if Nt > 0 else 0.0)  # Lowercase (official naming convention)
        self._hold("tSpace", np.linspace(0, T, Nt + 1, endpoint=True))

        # Initialize spatial discretization based on geometry type
        from mfgarchon.geometry import GeometryType

        if geometry.geometry_type == GeometryType.CARTESIAN_GRID:
            # CARTESIAN_GRID: Can be TensorProductGrid or AMR mesh
            # Use polymorphic method to get configuration
            config = geometry.get_problem_config()

            # Apply configuration from geometry
            self._hold("num_spatial_points", config["num_spatial_points"])
            self._hold("spatial_shape", config["spatial_shape"])
            self._hold("spatial_bounds", config["spatial_bounds"])

        elif geometry.geometry_type == GeometryType.UNSTRUCTURED_MESH:
            # BaseGeometry - unstructured mesh via Gmsh
            self._hold("mesh_data", geometry.generate_mesh())
            self._hold("collocation_points", self.mesh_data.vertices)
            self._hold("num_spatial_points", len(self.collocation_points))

            # Set spatial shape and bounds
            self._hold("spatial_shape", (self.num_spatial_points,))  # Unstructured
            self._hold("spatial_bounds", None)  # Not a regular grid

        elif geometry.geometry_type == GeometryType.IMPLICIT:
            # ImplicitDomain - point cloud from SDF
            self._hold("num_spatial_points", geometry.num_spatial_points)
            self._hold("collocation_points", geometry.get_spatial_grid())
            self._hold("spatial_shape", (self.num_spatial_points,))
            self._hold("spatial_bounds", geometry.get_bounding_box())

        elif geometry.geometry_type in (GeometryType.MAZE, GeometryType.NETWORK):
            # Graph-based geometries (mazes, networks)
            config = geometry.get_problem_config()
            self._hold("num_spatial_points", config["num_spatial_points"])
            self._hold("collocation_points", geometry.get_spatial_grid())
            self._hold("spatial_shape", config["spatial_shape"])
            self._hold("spatial_bounds", config.get("spatial_bounds"))

            # Store graph-specific data if available
            if "graph_data" in config:
                self._hold("graph_data", config["graph_data"])

        else:
            # Generic GeometryProtocol object - extract config
            # Issue #557 fix: Extract spatial_bounds from get_problem_config()
            # to support geometries like PointCloudGeometry that provide bounds
            config = geometry.get_problem_config()
            self._hold("num_spatial_points", config["num_spatial_points"])
            self._hold("collocation_points", geometry.get_spatial_grid())
            self._hold("spatial_shape", config["spatial_shape"])
            self._hold("spatial_bounds", config.get("spatial_bounds"))

    # =========================================================================
    # Geometry Type Helper Properties (Phase 2 of Issue #435)
    # =========================================================================

    @property
    def domain_type(self) -> str:
        """Domain type derived from geometry (Issue #794).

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
            return str(gt.value)  # "network", "maze", "custom"

    @property
    def is_network(self) -> bool:
        """
        Check if this problem is defined on a network/graph domain.

        Returns:
            True if domain_type is "network", False otherwise.

        Example:
            >>> from mfgarchon import Conditions, MFGProblem, Model
            >>> from mfgarchon.extensions.topology import NetworkHamiltonian
            >>> from mfgarchon.geometry.graph.network_geometry import GridNetwork
            >>> problem = MFGProblem(model=Model(hamiltonian=NetworkHamiltonian()), domain=GridNetwork(width=5, height=5),
            ...                      conditions=Conditions(m_initial=lambda x: 1 / 25, u_terminal=lambda x: 0.0, T=1.0),
            ...                      Nt=10)
            >>> problem.is_network
            True
        """
        return self.domain_type == "network"

    @property
    def is_cartesian(self) -> bool:
        """
        Check if this problem is defined on a Cartesian grid domain.

        Returns:
            True if domain_type is "grid", False otherwise.

        Example:
            >>> grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[51])
            >>> problem = MFGProblem(geometry=grid, T=1.0, Nt=10)
            >>> problem.is_cartesian
            True
        """
        return self.domain_type == "grid"

    @property
    def is_implicit(self) -> bool:
        """
        Check if this problem uses an implicit/complex geometry.

        Returns:
            True if domain_type is "implicit", False otherwise.

        Example:
            >>> from mfgarchon.geometry import ImplicitDomain
            >>> domain = ImplicitDomain(...)  # Complex geometry
            >>> problem = MFGProblem(geometry=domain, T=1.0, Nt=10)
            >>> problem.is_implicit
            True
        """
        return self.domain_type == "implicit"

    # =========================================================================
    # Physical Parameter Properties (#811, #2375 ruling 6)
    # =========================================================================

    @property
    def volatility(self) -> float | np.ndarray | Callable:
        """The SDE volatility Sigma, as supplied: a float, an array, or a callable Sigma(t, x, m).

        Never collapsed to a scalar (#2376). A consumer that can only use a scalar calls
        ``scalar_volatility(problem.volatility, consumer=...)``, which refuses an array or a callable.
        """
        return self._volatility

    @property
    def volatility_kind(self) -> str | None:
        """How an array volatility is read: ``"field"``, ``"tensor"``, or ``None`` for a scalar."""
        return self._volatility_kind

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

    # =========================================================================
    # Hamiltonian Properties (Issue #673)
    # =========================================================================

    @property
    def hamiltonian_class(self) -> Any | None:
        """
        Get the class-based Hamiltonian object if available.

        Returns the HamiltonianBase instance for direct access to:
        - H(t, x, p, m): Hamiltonian value
        - dp(t, x, p, m): ∂H/∂p (optimal control)
        - dm(t, x, p, m): ∂H/∂m (density coupling)
        - optimal_control(t, x, p, m): α* = ±∂H/∂p

        Returns:
            HamiltonianBase instance, or None if using function-based API

        Example:
            >>> from mfgarchon.core.hamiltonian import SeparableHamiltonian
            >>> H = SeparableHamiltonian(...)
            >>> problem = MFGProblem(model=Model(hamiltonian=H), ...)
            >>> problem.hamiltonian_class.dp(t, x, p, m)  # Direct access
        """
        return self._hamiltonian

    @property
    def lagrangian_class(self) -> Any | None:
        """
        Get the class-based Lagrangian object if available.

        Returns the LagrangianBase instance for direct access to:
        - L(t, x, alpha, m): Running cost value
        - optimal_control(t, x, p, m): alpha* (same as HamiltonianBase)
        - evaluate_hamiltonian(t, x, p, m): H value on-the-fly
        - proximal(tau, z): For ADMM/variational solvers

        Issue #899: LagrangianBase as first-class specification.

        Returns:
            LagrangianBase instance, or None
        """
        return self._lagrangian

    # =========================================================================
    # Time Grid Properties
    # =========================================================================

    @property
    def Nt_points(self) -> int:
        """
        Number of time grid points (Nt + 1).

        Nt is the number of time intervals, while Nt_points is the number
        of time grid points including both endpoints.

        Returns:
            Nt + 1 (number of time points)

        Example:
            >>> problem = MFGProblem(geometry=domain, T=1.0, Nt=10)
            >>> problem.Nt         # 10 intervals
            10
            >>> problem.Nt_points  # 11 points
            11
        """
        return self.Nt + 1

    # =========================================================================
    # Internal Geometry Helpers (no deprecation warnings)
    # These are for internal use only - external code should use geometry directly
    # =========================================================================

    def _get_domain_length(self) -> float | None:
        """Get domain length for 1D problems (internal use, no warning)."""
        if self.geometry is not None and self.dimension == 1:
            bounds = self.geometry.get_bounds()
            if bounds is not None:
                return float(bounds[1][0] - bounds[0][0])
        return None

    def _get_spacing(self) -> float | None:
        """Get grid spacing for 1D problems (internal use, no warning)."""
        if self.geometry is not None and self.dimension == 1:
            from mfgarchon.geometry.base import CartesianGrid

            if isinstance(self.geometry, CartesianGrid):
                return float(self.geometry.get_grid_spacing()[0])
            else:
                bounds = self.geometry.get_bounds()
                if bounds is not None:
                    n_points = self.geometry.num_spatial_points
                    if n_points > 1:
                        return float((bounds[1][0] - bounds[0][0]) / (n_points - 1))
        return None

    def _get_num_intervals(self) -> int | None:
        """Get number of intervals for 1D problems (internal use, no warning)."""
        if self.geometry is not None and self.dimension == 1:
            return self.geometry.num_spatial_points - 1
        return None

    def _get_spatial_grid_internal(self) -> np.ndarray | None:
        """Get spatial grid array (internal use, no warning)."""
        if self.geometry is not None:
            return self.geometry.get_spatial_grid()
        return None

    # =========================================================================
    # PDE Coefficient Field Helpers
    # =========================================================================

    def get_diffusion_coefficient_field(
        self,
        override: float | np.ndarray | Callable | None = None,
        *,
        field_name: str = "diffusion",
        dimension: int | None = None,
    ) -> Any:
        """
        Get a CoefficientField wrapper for the diffusion coefficient.

        Returns a CoefficientField that handles scalar, array, and callable
        volatilities uniformly (Issue #1412). What it wraps is the VOLATILITY Sigma, not the
        diffusion; the evaluated value goes through ``diffusion_from_volatility``.

        Precedence -- the single source for the solver-side volatility lookup: a per-solve
        ``override`` (the volatility a solver receives) wins; otherwise ``self.volatility``, as
        supplied. There is no scalar fallback (#2376).

        Args:
            override: Per-solve volatility override (a solver's ``volatility`` argument, already
                resolved to a scalar or a ``field`` kind). ``None`` uses ``self.volatility``.
            field_name: Name used in CoefficientField diagnostics (default ``"diffusion"``;
                solvers pass ``"volatility"`` to preserve their error wording).
            dimension: Spatial dimension for array/spatiotemporal extraction; defaults to
                ``self.dimension``.

        Returns:
            CoefficientField wrapping the resolved volatility

        Example:
            >>> diffusion = problem.get_diffusion_coefficient_field()
            >>> sigma_at_t = diffusion.evaluate_at(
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
        )

    def has_state_dependent_coefficients(self) -> bool:
        """
        Check if problem has state-dependent (callable) PDE coefficients.

        Solvers may need to handle callable coefficients differently from
        constant/precomputed ones (e.g., re-evaluate at each timestep).

        Returns:
            True if the volatility is callable
        """
        return callable(self._volatility)

    def __repr__(self) -> str:
        """
        Return string representation using geometry-first API.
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
        """
        Get state for pickling.

        Returns the instance __dict__ for standard pickle behavior.
        """
        return self.__dict__.copy()

    def __setstate__(self, state: dict[str, Any]) -> None:
        """
        Restore state from pickle with legacy migration support.

        Handles legacy pickle files where geometry=None but legacy
        attributes (xmin, xmax, Nx) are present. Reconstructs geometry
        from these attributes for backward compatibility.
        """
        # Pickled before #2375 ruling 6: the volatility sat on `volatility_field`, beside a collapsed
        # scalar `sigma` that is not carried over (#2376).
        if "_volatility" not in state and "volatility_field" in state:
            volatility = state.pop("volatility_field")
            state["_volatility"] = volatility
            # The old constructor admitted only grid-shaped fields, so a legacy array is one.
            state["_volatility_kind"] = "field" if isinstance(volatility, np.ndarray) and volatility.ndim > 0 else None
            state.pop("sigma", None)

        # Detect legacy format: geometry=None but has legacy 1D attrs
        if state.get("geometry") is None and state.get("xmin") is not None:
            from mfgarchon.geometry import TensorProductGrid
            from mfgarchon.geometry.boundary import no_flux_bc

            try:
                # Reconstruct geometry from legacy attributes
                xmin = state.get("xmin")
                xmax = state.get("xmax")
                Nx = state.get("Nx")

                if xmin is None or xmax is None or Nx is None:
                    raise KeyError("Missing required legacy fields (xmin, xmax, Nx)")

                # Handle both scalar and list forms
                if isinstance(xmin, (int, float)):
                    bounds = [(float(xmin), float(xmax))]
                    Nx_points = [int(Nx) + 1]
                else:
                    bounds = list(zip(xmin, xmax, strict=True))
                    Nx_points = [n + 1 for n in Nx]

                # Use default no_flux_bc for legacy pickle migration (Issue #674)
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

        # The derived Hamiltonian and Lagrangian are not restored: they are derived again below, from the inputs the
        # pickle holds, by the construction's own steps (#3028). Pickled before #3028 they sat in the components' private
        # slots, and in those of the components-form record's components, which are dropped.
        state.pop("_hamiltonian", None)
        state.pop("_lagrangian", None)
        for held in (state.get("components"), (state.get("_components_inputs") or {}).get("components")):
            for slot in ("_hamiltonian_class", "_lagrangian_class"):
                getattr(held, "__dict__", {}).pop(slot, None)

        self.__dict__.update(state)
        self._derive_what_the_routes_read()
        # A problem pickled before #3018 stage 2 is built, and its boundary conditions are the ones it was built with;
        # its components are held again, since a copy of them is not (#3018 stage 2, line 66)
        self.__dict__.setdefault(_BUILT, True)
        self.__dict__.setdefault(_BOUNDARY_CONDITIONS_AS_BUILT, self._components_boundary_conditions())
        if self.__dict__[_BUILT]:
            hold_for_a_problem(self.__dict__.get("components"))

    def _detect_solver_compatibility(self) -> None:
        """
        Detect which solver types are compatible with this problem.

        Sets:
            self.solver_compatible: List of compatible solver type strings
            self.solver_recommendations: Dict mapping use cases to solvers

        Called automatically after initialization.
        """
        compatible = []
        recommendations = {}

        # Get problem characteristics
        is_grid = self.domain_type == "grid"
        is_implicit = self.domain_type == "implicit"
        is_network = self.domain_type == "network"
        dim = self.dimension if isinstance(self.dimension, int) else None

        # FDM: Requires regular grid, no complex geometry, works best for dim <= 3
        if is_grid:
            compatible.append("fdm")
            if dim and dim <= 2:
                recommendations["fast"] = "fdm"
                recommendations["accurate"] = "fdm"

        # Semi-Lagrangian: Works with grids, especially good for higher dimensions
        if is_grid:
            compatible.append("semi_lagrangian")
            if dim and dim >= 3:
                recommendations["fast"] = "semi_lagrangian"

        # GFDM: Works with grids and complex geometry (particle collocation)
        if is_grid or is_implicit:
            compatible.append("gfdm")
            if is_implicit:
                recommendations["obstacles"] = "gfdm"
                recommendations["complex_geometry"] = "gfdm"

        # Particle methods: Work with everything except pure networks
        if not is_network:
            compatible.append("particle")
            if dim and dim >= 4:
                recommendations["high_dimensional"] = "particle"
                recommendations["fast"] = "particle"

        # Network solver: Only for network problems
        if is_network:
            compatible.append("network_solver")
            recommendations["default"] = "network_solver"

        # DGM: Works with grids (experimental)
        if is_grid:
            compatible.append("dgm")

        # PINN: Works with everything (deep learning approach)
        compatible.append("pinn")
        if dim and dim >= 5:
            recommendations["very_high_dimensional"] = "pinn"

        # Set attributes
        self._hold("solver_compatible", compatible)
        self._hold("solver_recommendations", recommendations)

        # Set default recommendation
        if "default" not in recommendations:
            if is_grid and dim and dim <= 2:
                recommendations["default"] = "fdm"
            elif is_grid and dim and dim == 3:
                recommendations["default"] = "semi_lagrangian"
            elif is_implicit:
                recommendations["default"] = "gfdm"
            elif compatible:
                recommendations["default"] = compatible[0]

    def validate_solver_type(self, solver_type: str) -> None:
        """
        Validate that solver type is compatible with this problem.

        Args:
            solver_type: Solver type identifier (e.g., "fdm", "gfdm", "particle")

        Raises:
            ValueError: If solver type is incompatible with problem configuration

        Note:
            This method is called by solver constructors to provide early
            error detection with helpful messages.
        """
        # Compatibility should already be detected in __init__
        # If empty, initialization failed - raise explicit error
        if not self.solver_compatible:
            raise RuntimeError("Solver compatibility not detected. This indicates __init__ didn't complete properly.")

        if solver_type not in self.solver_compatible:
            # Build helpful error message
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
        """Get human-readable reason why solver is incompatible."""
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
        """Get helpful suggestion for which solver to use."""
        if not self.solver_recommendations:
            if self.solver_compatible:
                return f"Try using: {self.solver_compatible[0]}"
            return "No compatible solvers found for this configuration"

        # Get default recommendation
        default_solver = self.solver_recommendations.get(
            "default", self.solver_compatible[0] if self.solver_compatible else None
        )

        if not default_solver:
            return "No solver recommendations available"

        # Build recommendation text
        suggestion = f"Use solver '{default_solver}' (recommended for this problem)"

        # Add context-specific recommendations
        additional_recs = []
        if "obstacles" in self.solver_recommendations:
            additional_recs.append(f"obstacles: {self.solver_recommendations['obstacles']}")
        if "fast" in self.solver_recommendations and self.solver_recommendations["fast"] != default_solver:
            additional_recs.append(f"fastest: {self.solver_recommendations['fast']}")
        if "accurate" in self.solver_recommendations and self.solver_recommendations["accurate"] != default_solver:
            additional_recs.append(f"most accurate: {self.solver_recommendations['accurate']}")

        if additional_recs:
            suggestion += f"\n  Alternative recommendations: {', '.join(additional_recs)}"

        return suggestion

    def get_solver_info(self) -> dict[str, Any]:
        """
        Get comprehensive solver compatibility information.

        Returns:
            Dictionary with solver compatibility details:
            - compatible: List of compatible solver types
            - recommendations: Dict of use-case specific recommendations
            - dimension: Problem dimension
            - domain_type: Type of spatial domain
            - complexity: Estimated computational complexity
        """
        # Compatibility should already be detected in __init__
        if not self.solver_compatible:
            raise RuntimeError("Solver compatibility not detected. This indicates __init__ didn't complete properly.")

        return {
            "compatible": self.solver_compatible,
            "recommendations": self.solver_recommendations,
            "dimension": self.dimension,
            "domain_type": self.domain_type,
            "complexity": self._estimate_complexity(),
            "default_solver": self.solver_recommendations.get("default", None),
        }

    def _estimate_complexity(self) -> str:
        """Estimate computational complexity category."""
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
        Get estimated computational cost for the problem.

        Returns:
            Dictionary with cost estimates:
            - total_spatial_points: Total spatial grid points
            - total_points: Total grid points (space × time)
            - memory_per_array_mb: Memory per solution array (MB)
            - estimated_memory_mb: Total estimated memory (MB)
            - is_feasible: Whether problem is computationally feasible
            - warnings: List of warnings about computational costs
        """
        total_spatial_points = int(np.prod(self.spatial_shape))
        total_points = total_spatial_points * (self.Nt + 1)
        memory_per_array_mb = total_points * 8 / (1024**2)
        estimated_total_mb = memory_per_array_mb * 10  # Rough estimate: ~10 arrays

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

    # Issue #670/#671: Legacy default functions removed (Fail Fast principle)
    # - _potential(): Removed - zero potential is now the explicit default
    # - _u_final(): Removed - must be provided via MFGComponents.u_terminal
    # - _m_initial(): Removed - must be provided via MFGComponents.m_initial

    def _refuse_a_hamiltonian_whose_reads_disagree(self, unwalled: Any = None) -> None:
        """Check the Hamiltonian the solvers read, after the soft wall is composed, where it first meets this problem's
        points, at 0, T/2 and T: its doors against its methods (`refuse_a_hamiltonian_whose_reads_disagree`), and, given
        ``unwalled``, the H before the wall, the wall read back through its ``__call__`` (`validate_composed_wall`)
        (#2875, #2901). On a network geometry neither is read: no grid probe applies there (`_has_a_grid_probe`)."""
        import warnings

        from mfgarchon.core.hamiltonian import HamiltonianBase, refuse_a_hamiltonian_whose_reads_disagree
        from mfgarchon.utils.validation import ValidationError
        from mfgarchon.utils.validation.functions import _has_a_grid_probe, validate_composed_wall

        hamiltonian = self._hamiltonian
        if not isinstance(hamiltonian, HamiltonianBase) or self.geometry is None:
            return
        grid = self.geometry.get_spatial_grid()
        if not (isinstance(grid, np.ndarray) and grid.ndim == 2):
            return
        T = float(self.tSpace[-1])
        times = (0.0, 0.5 * T, T)
        # The doors first: their batch reads are the solvers' own, so a potential or a state_penalty that misreads a batch
        # is refused there, by its own door's comparison, before the wall check would read it on a batch (#2901).
        if _has_a_grid_probe(self.geometry):
            refuse_a_hamiltonian_whose_reads_disagree(hamiltonian, grid, times, unwalled)
        if unwalled is not None:
            result = validate_composed_wall(hamiltonian, unwalled, self.geometry, times)
            if not result.is_valid:
                raise ValidationError(result)
            for issue in result.warnings:
                warnings.warn(f"{issue.message} (#2901).", UserWarning, stacklevel=3)

    def _compose_state_penalty_into_potential(self) -> Any:
        """Fold ``state_penalty`` into the Hamiltonian's potential, with the layer's sign, and return the Hamiltonian it
        was folded into, unwalled, for the check that reads the wall back (#2901).

        ``state_penalty`` is COST-signed: positive where the region is expensive. So is the
        Hamiltonian's ``potential`` (#2375 ruling 3), so the composition **adds**::

            V_new(x, t) = V_old(x, t) + scale * state_penalty(x)

        Measured on a Gaussian wall at x = 0.5 with no coupling: a potential amplitude of ``+5``
        raises ``u(0, mid)`` to ``+0.524`` while ``-5`` lowers it to ``-1.319``. The composition
        exists in one place so the sign is written once.

        COPIES rather than rebuilds. An earlier version constructed a fresh
        ``SeparableHamiltonian`` from five of its six constructor parameters, which silently
        dropped ``population_index`` and downgraded a ``QuadraticMFGHamiltonian`` to its base
        class.
        ``copy.copy`` preserves the type and every attribute, and leaves the caller's own object
        unmutated.

        The problem holds the composed Hamiltonian, as ``_hamiltonian`` (#3028); the components' PUBLIC
        field is left as given (user ruling, 2026-11-12, #2702), and nothing is written into them. A copy
        of ``problem.components`` then carries the Hamiltonian the user gave, and a problem built from it
        composes its own wall once. The composed Hamiltonian and Lagrangian are marked as a problem's
        composition (`mark_as_composed_by_a_problem`), so a door given one, as ``hamiltonian_class`` and
        ``lagrangian_class`` hand them out, refuses it (#3028, M2).

        SHAPE. The composed closure returns exactly what the base potential returns, so a
        vectorised base stays vectorised -- ``SeparableHamiltonian`` probes the potential on a
        batch to decide whether it can call it that way, and a composition that changed the
        returned shape defeated that probe. With no base there is nothing to match, so the wall
        alone is squeezed: the per-point call sites wrap it in ``float()``, and in 1-D ``x``
        arrives as ``array([0.3])``.

        The LAGRANGIAN is kept in step. The derivation snapshots the potential into the problem's
        ``_lagrangian`` at construction, before this runs, and
        ``HJBSemiLagrangianSolver`` reads that copy whenever the control cost is non-smooth --
        so composing into the Hamiltonian alone left a solver silently unwalled, which is the
        defect #2002 is about, in a second channel.

        Raises rather than silently skipping when the Hamiltonian cannot carry a potential.
        """
        import copy as _copy

        from mfgarchon.core.hamiltonian import SeparableHamiltonian, SeparableLagrangian

        hamiltonian = self._hamiltonian
        if not isinstance(hamiltonian, SeparableHamiltonian):
            raise NotImplementedError(
                f"state_penalty needs a Hamiltonian that carries a potential; this problem has "
                f"{type(hamiltonian).__name__}. A soft wall is a potential term V(x), so it can "
                f"only be composed where V lives. Either build the problem with a "
                f"SeparableHamiltonian, or fold the penalty into your own Hamiltonian's potential "
                f"directly: `potential` is cost-signed, so the penalty is added to it (#2002, "
                f"#2375 ruling 3)."
            )

        previous = getattr(hamiltonian, "_potential", None)
        if previous is not None:
            previous = _remembered(previous, POTENTIAL_SLOTS, "potential")
        penalty = _remembered(self.state_penalty, REGION_SLOTS, "state_penalty")
        scale = self.state_penalty_scale

        def composed_potential(t: float, x: Any) -> Any:
            import numpy as _np

            wall = scale * wall_values(penalty, x)
            if previous is None:
                squeezed = wall.squeeze()
                return float(squeezed) if squeezed.ndim == 0 else squeezed
            base = previous(t=t, x=x)
            # Match the base's own contract exactly -- it decides the shape, not this wrapper.
            if _np.size(wall) == _np.size(base):
                wall = _np.reshape(wall, _np.shape(base))
            return base + wall

        mark_as_composed_by_a_problem(composed_potential)
        composed = _copy.copy(hamiltonian)
        composed._potential = composed_potential
        mark_as_composed_by_a_problem(composed)
        self._hold("_hamiltonian", composed)

        # Keep every other holder of the potential in step, or a solver reads the unwalled copy.
        # `isinstance`, not `hasattr`: a Lagrangian that carries no potential is a case this does
        # not know how to compose into, and skipping it silently is the very defect being fixed --
        # `HJBSemiLagrangianSolver` would then read an unwalled copy and report a clean answer to
        # a different problem. `SeparableLagrangian` always sets `_potential`; anything else says
        # so out loud.
        lagrangian = self._lagrangian
        if isinstance(lagrangian, SeparableLagrangian):
            walled_lagrangian = _copy.copy(lagrangian)
            walled_lagrangian._potential = composed_potential
            mark_as_composed_by_a_problem(walled_lagrangian)
            self._hold("_lagrangian", walled_lagrangian)
        elif lagrangian is not None:
            raise NotImplementedError(
                f"state_penalty composed into the Hamiltonian's potential, but this problem's "
                f"Lagrangian is a {type(lagrangian).__name__}, which this composition does not "
                f"know how to fold a potential into. `HJBSemiLagrangianSolver` reads the "
                f"Lagrangian whenever the control cost is non-smooth, so leaving it unwalled "
                f"would silently solve a different problem (#2002). Fold the penalty into that "
                f"Lagrangian's own running cost instead -- there it is COST-signed and enters "
                f"with a plus, the opposite of the Hamiltonian's V."
            )
        return hamiltonian

    def _initialize_functions(self) -> None:
        """Initialize the initial density and the terminal value function.

        Issue #670: u_terminal/m_initial must be provided via MFGComponents.
        No silent defaults - Fail Fast principle.
        """
        # Initialize arrays with correct shape for both 1D and n-D
        self._hold("u_terminal", np.zeros(self.spatial_shape))
        self._hold("m_initial", np.zeros(self.spatial_shape))

        # Issue #670: u_terminal and m_initial MUST come from MFGComponents
        has_components = self.components is not None
        has_u_terminal = has_components and self.components.u_terminal is not None
        has_m_initial = has_components and self.components.m_initial is not None

        # Issue #681: Validate IC/BC compatibility before setup
        if has_components and self.geometry is not None:
            from mfgarchon.utils.validation import ValidationError, validate_components

            result = validate_components(
                self.components,
                self.geometry,
                require_m_initial=True,
                require_u_terminal=True,
                terminal_time=float(self.tSpace[-1]),
            )
            if not result.is_valid:
                raise ValidationError(result)

        # Issue #687: Validate an array-type diffusion field
        if self.geometry is not None and self.spatial_shape is not None:
            from mfgarchon.utils.validation import (
                ValidationResult,
                validate_array_dtype,
                validate_field_shape,
            )

            # Validate an array volatility against the shape its kind promises (#2375 ruling 6)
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
                    shape_check = [validate_field_shape(vol, self.spatial_shape, "volatility")]
                arr_result = ValidationResult()
                for check in [
                    validate_array_dtype(vol, "volatility"),
                    *shape_check,
                ]:
                    arr_result.issues.extend(check.issues)
                    if not check.is_valid:
                        arr_result.is_valid = False
                if not arr_result.is_valid:
                    raise ValidationError(arr_result)

        # === u_terminal: MUST be in MFGComponents (Issue #670: no silent default) ===
        if has_u_terminal:
            self._setup_custom_final_value()
        else:
            raise ValueError(
                "u_terminal (terminal condition) must be provided in MFGComponents. "
                "Example: MFGComponents(u_terminal=lambda x: ..., m_initial=lambda x: ...). "
                "See examples/tutorials/01_hello_mfg.py for the classic LQ-MFG setup."
            )

        # === m_initial: MUST be in MFGComponents (Issue #670: no silent default) ===
        if has_m_initial:
            self._setup_custom_initial_density()
        else:
            raise ValueError(
                "m_initial (initial density) must be provided in MFGComponents. "
                "Example: MFGComponents(u_terminal=lambda x: ..., m_initial=lambda x: ...). "
                "See examples/tutorials/01_hello_mfg.py for the classic LQ-MFG setup."
            )

        # A caller-supplied value or callable that is non-finite where the solvers read it is refused here, where it
        # enters, by name: the arrays just built, the volatility, every source the Hamiltonian holds, the source terms
        # that do not take v, the soft wall and the boundary values. One owner, before the checks below read any of them
        # (#2974). The coupling costs and what takes v are read once the costs are bound, below `_initialize_functions`.
        if self.geometry is not None:
            from mfgarchon.utils.validation.functions import _refuse_a_non_finite_source

            _refuse_a_non_finite_source(self)

        # Issue #686: Validate custom functions (Hamiltonian, derivatives)
        # Issue #1642 (C1): the derivative-consistency check runs here (it is on by default) and gates only on an
        # exhibited witness, or a return the owner of its shape refuses (#2875), so a wrong dH_dm/dH_dp is refused at
        # construction instead of silently steering every Picard step. The optimal control is compared with -dH/dp,
        # since the HJB solvers read H and dp and the FP solvers read the control, at 0, T/2 and T (#2901).
        if has_components and self.geometry is not None:
            from mfgarchon.utils.validation import ValidationError, validate_custom_functions

            h_class = self._hamiltonian
            if h_class is not None:
                T = float(self.tSpace[-1])
                func_result = validate_custom_functions(
                    hamiltonian=h_class,
                    dH_dm=h_class.dm,
                    dH_dp=h_class.dp,
                    geometry=self.geometry,
                    optimal_control=h_class.optimal_control,
                    times=(0.0, 0.5 * T, T),
                    m_initial=self.m_initial,
                )
                if not func_result.is_valid:
                    raise ValidationError(func_result)

        # === Issue #672: Validate m_initial before normalization (Fail Fast) ===
        # Check 1: Non-negativity (density must be >= 0)
        if np.any(self.m_initial < 0):
            min_val = np.min(self.m_initial)
            raise ValueError(
                f"m_initial contains negative values (min={min_val:.6e}). "
                "Initial density must be non-negative. "
                f"Check {self._initial_density_source()}."
            )

        # Check 2: Non-zero mass (must have some mass to normalize)
        # #1887: VALIDATE, DO NOT NORMALISE. This block used to rescale whatever `m_initial`
        # returned so that a discrete integral came out 1, silently. A user who writes
        # `m_initial=lambda x: np.exp(-10*(x[0]-0.5)**2)` hands in a function whose integral is about
        # 0.56 and got back something else with nothing said -- the same shape as silent clipping,
        # which this repository has already decided against. Normalising is the caller's job; the
        # library's job is to say what it received.
        #
        # #2145: on the GEOMETRY'S OWN MEASURE. `TensorProductGrid` is endpoint-inclusive, so the
        # two wall nodes own half a cell each and the integral is the trapezoid. Reporting
        # `sum(m)*dx` here while the FP wall conserves the trapezoid would put the two ends of every
        # conservation check on different measures.
        #
        # Three tiers, and only the third presumes a target of 1 -- which is why the third is the
        # one that can be silenced and the one a split-population design may move. `mass = 1` is not
        # a law of the FP equation; it conserves whatever it starts with, and split populations each
        # carry a share by design.
        mass, measure = self._measure_initial_density()

        # TIER 1 -- refuse. One branch, because the other two already have owners upstream and
        # restating them here made a dead branch look load-bearing: a negative density is refused
        # by Check 1 above ("m_initial contains negative values"), and a non-finite one by
        # `_refuse_a_non_finite_source` (#2974). Measured: of the three cases a duplicated tier 1 claimed to own,
        # only a non-positive mass ever reached it. Found by independent review of #2174. Its `isfinite` stays: it
        # reads the mass, a derived state, and finite entries near 1e308 sum to an infinite one (#2974).
        if not np.isfinite(mass) or mass <= 0.0:
            raise ValueError(
                f"m_initial has total mass {mass!r} on the {measure} measure. Initial density must "
                f"integrate to a positive value. Check {self._initial_density_source()}."
            )

        self._hold("initial_mass", float(mass))
        self._hold("initial_mass_measure", measure)

        # TIER 2 -- report, always, WITH THE MEASURE. This is the tier that closes #1887's first
        # cost: a miscoded `m_initial` never announced itself, and the fix is to report the number
        # rather than to demand a particular one. Naming the measure is not decoration -- a bare
        # number would recreate the invisible convention the report exists to remove.
        from mfgarchon.utils.mfg_logging import get_logger

        get_logger(__name__).info(
            "initial density mass %.6g (%s measure); the library does not rescale it", mass, measure
        )

        # TIER 3 -- warn, and only here is a target of 1 assumed. Silence with
        # `warnings.filterwarnings("ignore", message="initial density mass")` when a sub-probability
        # density or a per-population share is intended.
        if abs(mass - 1.0) > self._INITIAL_MASS_TOLERANCE:
            import warnings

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
        """``Model.coupling_cost`` bound to this problem's grid nodes and measure, or None (#1642 stage 1).

        The HJB carries its flat derivative ``delta F / delta m`` at each time slice of m as a cost-signed source
        (`source_composition`), summed with the Hamiltonian's own coupling ``f``. Read-only: the binding is the
        problem's, and a different F is a different ``Model`` (``with_model``). None off a grid even when the model
        declares a cost (`declared_coupling_cost`): there it is bound by the HJB solver that evaluates it, on its own
        points and weights (stage 1b-2).
        """
        return self._coupling_energy

    @property
    def declared_coupling_cost(self) -> Any:
        """``Model.coupling_cost`` as this problem was built with it, bound or not: the specification, not its binding
        (#1642 stage 1b-2). Not None wherever ``coupling_energy`` is not None. None for a problem not built from a
        ``Model``, or with no cost."""
        return self._declared_coupling_cost

    @property
    def terminal_energy(self) -> EnergyFunctional | None:
        """``Model.terminal_coupling`` bound to this problem's nodes and measure, or None (#1642 stage 2).

        The terminal condition carries its flat derivative ``delta G / delta m`` at the density m(T) the HJB solve
        uses (`terminal_value`). Read-only, as ``coupling_energy`` is. None off a grid even when the model declares a
        terminal coupling (`declared_terminal_coupling`): there it is bound by the HJB solver, beside F and on the same
        points and weights (stage 1b's G line).
        """
        return self._terminal_energy

    @property
    def declared_terminal_coupling(self) -> Any:
        """``Model.terminal_coupling`` as this problem was built with it, bound or not: the specification, not its
        binding (#1642, stage 1b's G line). Not None wherever ``terminal_energy`` is not None. None for a problem not
        built from a ``Model``, or with no G."""
        return self._declared_terminal_coupling

    def _refuse_a_binding_not_this_problems(self, field: str, binding: CouplingBinding, who: str) -> None:
        """Refuse ``binding`` of ``Model.<field>`` where it is not this problem's: the one decision of whether a binding is
        this problem's (#3028, M6). `_bind_cost` asks it of the energy a cost's ``bind`` returns, `terminal_value` and
        `coupling_binding_for` of a binding a solver hands in.

        Compared, each named in the refusal, which names ``who`` and the field:

        - the binding's cost, as an object, with the cost this problem declares for ``field``;
        - its nodes with the rows of ``geometry.get_spatial_grid()`` in their order, within ``SAME_MEASURE_RTOL``;
        - its energy, and each part of a sum, by `_refuse_an_energy_not_on_this_measure`: the grid nodes a library cost
          built it on, and on a ``TensorProductGrid`` its weights.

        **What it cannot see** (#3035). An energy that carries no nodes, such as one a user's cost builds, whose weights
        equal this problem's within the tolerance, is accepted on a grid with other nodes. Another problem's energy, on
        an identical grid with another V, is accepted. Off a grid the problem holds no weights a solver's binding
        carries (an HJB-FEM P1 binding's lumped mass differs from ``spatial_measure()`` on the plain mesh), so the
        weights are not compared there, and a binding from a mesh with the same vertices and the other diagonals is
        accepted.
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
        """Refuse ``energy`` where it, or a part of it, is not on this problem's nodes and measure (#3028): the one
        comparison, read by `_refuse_a_binding_not_this_problems` and by the construction for an energy handed in as a
        source (`energy_a_source_reads`, plan v3.1). For the energy and, transitively, each energy a `CombinedEnergy`
        sums (`every_energy_summed_in`, plan v5), each within ``SAME_MEASURE_RTOL`` of the largest magnitude (plan v4):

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
        ``Model.terminal_coupling`` is declared (#1642 stage 2, stage 1b's G line).

        The one owner of an ``MFGProblem``'s terminal datum. Every coupler, the Newton residual and
        ``BaseHJBSolver.solve`` read it, with the density at t = T of the solve it is the terminal of: an iteration's
        HJB solve, its re-imposition and its restore after a diverged step all take the m that HJB solve used.
        Without a terminal coupling ``m_terminal`` is not read, and None is accepted. With one it is required, in the
        points' shape or flattened in their C order.

        On a grid G is the problem's own binding (``terminal_energy``). Off a grid the problem binds none, and G is
        read through ``binding``, the HJB solver's (``BaseHJBSolver.terminal_binding``), bound from this problem's G
        on its own points. A binding handed in is judged by the one check, `_refuse_a_binding_not_this_problems`, on a
        grid as off it, and on a grid the problem's own is read after it (#3028). Refused by name, naming ``reader``:
        a binding that is not this problem's, and no binding for a G declared off a grid. Where the problem declares no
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
                    "through a coupler that passes its binding: problem.solve(), FixedPointIterator or a BlockIterator."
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
        return g + np.asarray(energy.flat_derivative(flat, t=self.T), dtype=float).reshape(g.shape)

    def _derive_what_the_routes_read(self) -> Any:
        """Every piece of state the construction derives from its inputs, in one place (#3028 plan v4): the model form's
        components marked as built from its Model, the Hamiltonian and Lagrangian every route reads, from the fields
        the problem's own components hold, a network's binding of the Hamiltonian, and the soft wall's composition with
        the composition's marks. The construction calls it once, and so does a problem unpickled or copied, from the
        inputs it holds (`__setstate__`). A soft wall is a potential, so it is composed into H rather than handed to a
        solver as a source (#2002). Returns the Hamiltonian before the wall, which the construction checks the composed
        one against (#2901), or None with no wall."""
        if self._v1_model is not None:
            mark_as_built_from_a_model(self.components)
        components = self.components
        hamiltonian, lagrangian = (
            (None, None)
            if components is None
            else derive_the_hamiltonian_and_lagrangian(components.hamiltonian, components.lagrangian)
        )
        self._hold("_hamiltonian", hamiltonian)
        self._hold("_lagrangian", lagrangian)
        self._bind_a_network_hamiltonian()
        return None if self.state_penalty is None else self._compose_state_penalty_into_potential()

    def _bind_a_network_hamiltonian(self) -> None:
        """On a network, the problem's Hamiltonian is the `NetworkHamiltonian` it is given, bound to its network geometry
        (#1472); a Hamiltonian that is not a network's is refused by name, since the network solvers read a
        `NetworkHamiltonian`'s methods, and so is a subclass of it, until #2901 states which of its methods they read.
        The problem holds the bound one, as ``_hamiltonian``, and the components' field is left as given, as with a
        composed Hamiltonian (#2702, #3028)."""
        if not self.is_network or self.components is None:
            return
        from mfgarchon.extensions.topology import NetworkHamiltonian

        given = self._hamiltonian
        if not isinstance(given, NetworkHamiltonian):
            what = "none" if given is None else type(given).__name__
            raise TypeError(
                f"A problem on a {type(self.geometry).__name__} takes a NetworkHamiltonian, whose methods the network "
                f"solvers read, and was given {what} (#1472)."
            )
        if type(given) is not NetworkHamiltonian:
            raise TypeError(
                f"A problem on a {type(self.geometry).__name__} takes a NetworkHamiltonian, and was given "
                f"{type(given).__name__}, a subclass of it. The network solvers read some of a NetworkHamiltonian's "
                "methods and not others, and which is not yet stated (#2901), so a method a subclass overrides would be "
                "read by some solvers and not others. Pass a NetworkHamiltonian built from its fields (#1472)."
            )
        self._hold("_hamiltonian", given.bind(cast("NetworkGeometry", self.geometry)))

    def _bind_cost(self, field: str) -> EnergyFunctional | None:
        """``model.<field>.bind(self)`` for ``coupling_cost`` and ``terminal_coupling``, where this stage binds one; the
        reason by name where it does not (#1642).

        On a geometry that is neither a grid nor a network both are left unbound (stage 1b-2, stage 1b's G line): each
        is bound where it is put to use, by the HJB solver that evaluates it on its own points and weights, and a reader
        that cannot bind it refuses it by name at solve time. Both fields are refused here on a network."""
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

        energy = bound_energy_functional(cost, self)
        # The one check decides by the cost, the grid nodes a library cost built the energy and each part of a sum on, and
        # their weights (#3028 plan v5)
        nodes = np.asarray(self.geometry.get_spatial_grid(), dtype=float)
        self._refuse_a_binding_not_this_problems(
            field, CouplingBinding(energy, nodes, cost), f"{type(cost).__name__}.bind(problem)"
        )
        return energy

    def spatial_measure(self) -> SpatialMeasure:
        """The measure this problem integrates over space with, and its name: the one owner (#2555).

        ``initial_mass`` reads it, and so does the coupling iterators' convergence norm
        (``sweep_change``), so the mass a problem reports and the change its outer
        tolerance bounds are measured alike. ``integrate`` reduces the trailing spatial axes.

        The name is returned rather than assumed because these branches are genuinely different
        objects, not fallbacks of one: a network has no cell volume at all, and an unstructured
        geometry has no quadrature. Reporting a number without saying which of them produced it is
        what #1887 calls the invisible convention.

        The network branch gates on ``self.is_network``, which reads ``geometry.geometry_type``, and not on
        ``self.dimension`` (#2177): a guard on the dimension read a network problem as two-dimensional during its
        own construction, and published ``1/N`` as its mass.

        ``node-sum`` is also the functional the network FP solver conserves --
        ``alg/numerical/network_solvers/fp_network.py`` uses ``float(np.sum(M[0, :]))`` as its own
        total mass -- so this puts ``problem.initial_mass`` on the same measure as the solve.

        Same lesson as #2157: gate on the thing you are about to use. The grid branch reads the geometry's
        ``measure_weights()``, which its ``integrate`` also reads; a geometry with an ``integrate`` and no weights is
        refused rather than measured some other way, since its weights cannot be recovered from ``integrate`` short
        of integrating N indicator fields (#1642).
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
        if self.dimension == 1:
            dx = self._get_spacing() or 1.0
            return SpatialMeasure(np.full(n, dx), "uniform-cell")
        from mfgarchon.geometry import GeometryType

        # A declared Cartesian grid without `measure_weights` is measured on its cells. This is the population that
        # had to report `spatial_discretization` before #1889 retired it, and the gate reads the same
        # declaration `__init__` dispatches on, not `CartesianGrid` inheritance, which the protocol does not ask for.
        if self.geometry is not None and self.geometry.geometry_type == GeometryType.CARTESIAN_GRID:
            get_spacing = getattr(self.geometry, "get_grid_spacing", None)
            spacing = get_spacing() if callable(get_spacing) else None
            if spacing is None:
                raise ValueError(
                    "measuring a field on this geometry needs the grid spacing, and this geometry "
                    f"({type(self.geometry).__name__}) declares a CARTESIAN_GRID with neither measure_weights() nor a "
                    "get_grid_spacing() that returns one."
                )
            return SpatialMeasure(
                np.full(tuple(self.geometry.get_grid_shape()), float(np.prod(spacing))), "uniform-cell"
            )
        return SpatialMeasure.point_average(n)

    def _grid_measure_weights(self) -> Callable[[], NDArray] | None:
        """The geometry's ``measure_weights``, when :meth:`spatial_measure` is its ``"grid"`` branch, else None: that
        branch's one predicate, which :meth:`_measure_initial_density` reads too."""
        weights = getattr(self.geometry, "measure_weights", None)
        return weights if not self.is_network and callable(weights) else None

    def _initial_density_source(self) -> str:
        """The input the problem's initial density came from, as a message names it (#1472)."""
        return "Conditions(m_initial=...)" if self._v1_model is not None else "MFGComponents(m_initial=...)"

    def _inputs_read_by_one_route(self) -> dict[str, ReadBy]:
        """The inputs this problem holds that the default routes do not read, each mapped to the one route that reads it,
        or to None where none does, with the advice a route that does not read it gives, from the problem's state now
        (#3018). `refuse_what_this_route_does_not_read` reads it at every route's entry.

        An `MFGProblem` declares, each read by no route (#3018 stage 2, the user's rulings of 2026-11-30):
        - its own of each name `route_inputs.INPUTS` lists, a subclass's or an instance's (`_holds_its_own`), with the
          input that gives it as advice (Q-1, Q-2), and its own of each name `route_inputs.RETIRED_NAMES` lists that is
          not None, which no route reads (amendment line 55);
        - its components' ``boundary_conditions``, set after construction: line 51's allowance (the approver's ruling of
          2026-11-30). A route that reads them is not refused them, and the routes
          `route_inputs.NOT_READING_A_LATE_BOUNDARY_CONDITION` names, which #3018's census found do not, refuse them,
          until #2684 and the "BC data in Conditions" plan give them an input. Any other assignment of an input, or of
          a public name after construction, is refused at its own line (`_assignment_refused`).
        A subclass that adds inputs read by one route, or by none, declares them beside these.
        """
        declared: dict[str, ReadBy] = {}
        for name, kind in INPUTS.items():
            if self._holds_its_own(name):
                advice = ADVICE_BY_NAME.get(name, INPUT_ADVICE[kind])
                declared[f"its own {name}"] = ReadBy(None, advice[0].upper() + advice[1:], outside_the_constructor=True)
        for name, kind in RETIRED_NAMES.items():
            # held where not None, as StochasticMFGProblem's terminal sources are (#3018, MF-2 of review 3 of #3020)
            if getattr(self, name, None) is not None:
                advice = INPUT_ADVICE[kind]
                declared[f"its own {name}"] = ReadBy(None, advice[0].upper() + advice[1:], outside_the_constructor=True)
        built = self.__dict__.get(_BOUNDARY_CONDITIONS_AS_BUILT, _ABSENT)
        if built is not _ABSENT and self._components_boundary_conditions() is not built:
            # The allowance the approver ruled on line 51 (2026-11-30): refused by the routes that do not read it
            declared["components.boundary_conditions set after construction"] = ReadBy(
                None, LATE_BOUNDARY_CONDITION_ADVICE, NOT_READING_A_LATE_BOUNDARY_CONDITION
            )
        return declared

    def _components_boundary_conditions(self) -> Any:
        """The field ``boundary_conditions`` of this problem's own components, or None where it holds none: what line 51's
        allowance compares, by identity, with the field as built (#3018 stage 2). It resolves no boundary condition;
        `get_boundary_conditions` does (#2530)."""
        components = self.__dict__.get("components")
        return components.boundary_conditions if components is not None else None

    def _library_class(self) -> type:
        """The nearest class of this problem's MRO that is an MFGProblem and that the library defines, decided by its
        module: what an input resolves to there is the library's own, and anything else is the problem's own (#3018
        stage 2, line 49). A library mixin or Protocol listed before MFGProblem is not one (review 3's B-1)."""
        return next(
            cls
            for cls in type(self).__mro__
            if issubclass(cls, MFGProblem) and cls.__module__.split(".")[0] == "mfgarchon"
        )

    def _holds_its_own(self, name: str) -> bool:
        """Whether this problem holds its own ``name``, a subclass's or an instance's (#3018 stage 2, line 49): where
        the library class (`_library_class`) defines it, whether it resolves on this problem, through its instance or
        its class, to something else; where no class of the library defines it, whether the problem has it at all, a
        ``__getattr__`` among the ways, as a route that reads it by getattr finds it."""
        base = inspect.getattr_static(self._library_class(), name, _ABSENT)
        if base is _ABSENT:
            return getattr(self, name, _ABSENT) is not _ABSENT
        return inspect.getattr_static(self, name, _ABSENT) is not base

    def _how_to_set_the_diffusion(self, diffusion: str) -> str:
        """Advice that sets the problem's diffusion to ``diffusion``, through the input its volatility came from: the
        Model's volatility, or the ``diffusion=`` or ``volatility=`` of the problem's own class, whose default is that
        class's: a subclass such as `StochasticMFGProblem` hands its own (#1472)."""
        if self._v1_model is not None:
            return f"set the Model's volatility, which defaults to 0.1, to sqrt(2 * {diffusion})"
        if self._given_diffusion:
            return f"set {type(self).__name__}(diffusion=...) to {diffusion}"
        return f"set {type(self).__name__}(volatility=...) to sqrt(2 * {diffusion})"

    def _measure_initial_density(self) -> tuple[float, str]:
        """The initial density's total mass, and the name of the measure that produced it."""
        try:
            measure = self.spatial_measure()
            return float(measure.integrate(np.asarray(self.m_initial))), measure.name
        except ValueError as exc:
            if self._grid_measure_weights() is None:
                raise
            # The one case that reaches here is a single-node axis, which `quadrature_weights_1d`
            # refuses because a one-node axis has no measure -- returning 0 or dx would both be
            # inventions. That refusal is right, but its message names neither this problem nor
            # `m_initial`, so re-raise with both. Found by independent review of #2145: on a
            # 1-point grid `MFGProblem` used to construct and now did not, with a diagnostic a
            # caller could not act on.
            raise ValueError(
                f"cannot measure m_initial on this geometry: {exc}. A "
                f"{type(self.geometry).__name__} with a one-node axis has zero extent, so it "
                "carries no measure and no Fokker-Planck problem is posed on it. Give the axis "
                "at least two points."
            ) from exc

    # Issue #670: _setup_default_initial_density() removed - m_initial must be explicit

    # Methods inherited from HamiltonianMixin:
    # - H(), dH_dm(), get_hjb_hamiltonian_jacobian_contrib()
    # - get_hjb_residual_m_coupling_term(), _validate_hamiltonian_components()
    #
    # Methods inherited from ConditionsMixin:
    # - get_boundary_conditions()
    # - _setup_custom_initial_density(), _setup_custom_final_value()

    def get_u_terminal(self) -> np.ndarray:
        """Get terminal condition u(T, x). Issue #670: unified naming."""
        return self.u_terminal.copy()

    def get_m_initial(self) -> np.ndarray:
        """Get initial density m(0, x). Issue #670: unified naming."""
        return self.m_initial.copy()

    def get_problem_info(self) -> dict[str, Any]:
        """Get information about the problem."""
        # Get domain info from geometry (modern API)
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
                # Issue #673: jacobian_fd() always available on HamiltonianBase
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

    # ============================================================================
    # components.parameters: the names it no longer carries
    # ============================================================================

    #: Names that ``MFGComponents.parameters`` once carried into this constructor and no longer does, each with what
    #: replaces it (Issue #666, #670, #2554). The dict is free-form -- its readers are ``get_problem_info`` and
    #: ``StochasticMFGProblem``'s conditional copy -- so it would accept these in silence; they are refused by name
    #: instead.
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
        # Issue #670: initial/terminal conditions now ONLY via MFGComponents
        "m_initial": "MFGComponents.m_initial",
        "u_final": "MFGComponents.u_terminal",
        "initial_density": "MFGComponents.m_initial",
        # Issue #1363: the legacy 1-D geometry inputs.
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

    # ============================================================================
    # Solve Method - Primary API for solving MFG problems
    # ============================================================================

    def solve(
        self,
        Nt: int | None = None,
        *,
        max_iterations: int | None = None,
        tolerance: float | None = None,
        absolute_tolerance: float | None = None,
        verbose: bool | None = None,
        config: Any | None = None,
        scheme: Any | None = None,
        hjb_solver: Any | None = None,
        fp_solver: Any | None = None,
    ) -> Any:
        """
        Solve this MFG problem using three-mode API (Issue #580).

        **Three Solving Modes:**

        1. **Safe Mode** (Recommended): Specify validated numerical scheme
            >>> result = problem.solve(scheme=NumericalScheme.FDM_UPWIND)
            Automatically creates dual HJB-FP solver pair with duality guarantee.

        2. **Expert Mode**: Manual solver injection for advanced users
            >>> hjb = HJBFDMSolver(problem)
            >>> fp = FPFDMSolver(problem)
            >>> result = problem.solve(hjb_solver=hjb, fp_solver=fp)
            Full control, but duality validation warnings if mismatched.

        3. **Auto Mode**: Intelligent automatic selection (default)
            >>> result = problem.solve()
            Analyzes geometry and selects appropriate scheme automatically.

        Args:
            Nt: Time discretization steps (Issue #875). If provided, overrides
                the Nt stored at construction time. This separates physics (T)
                from numerics (Nt) — different solvers may want different Nt
                for the same physical problem.
            max_iterations: Maximum fixed-point iterations (unstated: 100)
            tolerance: Bound on the relative L2 change of one fixed-point sweep (unstated: 1e-6;
                docs/user/CONVENTIONS.md § 9)
            absolute_tolerance: If given, the absolute L2 change must also fall below it (unstated:
                None, no absolute criterion; #2555)
            verbose: Show solver progress (unstated: True)
            config: Optional MFGSolverConfig for advanced configuration. Each of the four settings
                above, and ``damping``, comes from its one statement: the argument, or the field the
                caller set in ``config.picard``; one given both ways is refused by name, equal or not,
                and the config is not written into (#2922). ``config.hjb`` / ``config.fp`` fields the
                caller set are translated to solver constructor kwargs (Issue #1155); fields with no
                mapping raise NotImplementedError (fail-loud, Refs #1155). Beside a hand-built solver
                (hjb_solver/fp_solver), which states its side's settings, a field the caller set in
                that side's section, or in a sub-model it holds, is refused by name, a sub-model set
                there among them; None set in a field whose type admits None states nothing
                (#2922).
            scheme: NumericalScheme for Safe Mode (FDM_UPWIND, SL_LINEAR, GFDM, etc.)
            hjb_solver: Pre-initialized HJB solver for Expert Mode
            fp_solver: Pre-initialized FP solver for Expert Mode

        Returns:
            SolverResult with U (value function), M (density), convergence info

        Examples:
            >>> # Safe Mode: Automatic dual pairing
            >>> from mfgarchon.types import NumericalScheme
            >>> result = problem.solve(scheme=NumericalScheme.FDM_UPWIND)

            >>> # Auto Mode: Intelligent selection
            >>> result = problem.solve()

            >>> # Expert Mode: Full control
            >>> hjb = HJBSemiLagrangianSolver(problem, interpolation_method="cubic")
            >>> fp = FPSLSolver(problem)
            >>> result = problem.solve(hjb_solver=hjb, fp_solver=fp)

        Note:
            Cannot mix modes: specify either `scheme` OR (`hjb_solver` + `fp_solver`),
            not both. Omit all to use Auto Mode.
        """
        # An input only a dedicated route reads, or none, is refused here, naming that route (#3018)
        refuse_what_this_route_does_not_read(self, "problem.solve()")
        from mfgarchon.alg.numerical.coupling import FixedPointIterator
        from mfgarchon.config import MFGSolverConfig
        from mfgarchon.config.core import setting_given_once
        from mfgarchon.factory import create_paired_solvers, get_recommended_scheme
        from mfgarchon.utils.adjoint_validation import check_solver_duality

        # Issue #875: Nt override at solve() time
        if Nt is not None and Nt != self.Nt:
            # Nt deeply affects solver setup. For the model/domain/conditions form, reconstruct
            # with the correct Nt and delegate solve to the new problem.
            if self._v1_model is not None:
                # The rebuild carries only what the constructor was given (#3018 stage 2)
                self._refuse_a_rebuild_that_drops("solve(Nt=)")
                new_problem = self._rebuilt(Nt=Nt)
                return new_problem.solve(
                    max_iterations=max_iterations,
                    tolerance=tolerance,
                    absolute_tolerance=absolute_tolerance,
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
        # written into (#2922, #3032). Unstated, the budget, the tolerances and the damping reach the iterator as None
        # and take its defaults; `verbose` takes this route's, True.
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
        # The sections this route reads itself: hjb, fp, backend and logging
        if config is None:
            config = MFGSolverConfig()

        # ═══════════════════════════════════════════════════════════════════════
        # Phase 3: Three-Mode API (Issue #580)
        # ═══════════════════════════════════════════════════════════════════════

        # Mode Detection
        safe_mode = scheme is not None
        expert_mode = hjb_solver is not None or fp_solver is not None

        # Mode Validation: Cannot mix modes
        if safe_mode and expert_mode:
            raise ValueError(
                "Cannot mix Safe Mode (scheme parameter) with Expert Mode "
                "(hjb_solver/fp_solver parameters). Use one mode at a time:\n"
                "  • Safe Mode: problem.solve(scheme=NumericalScheme.FDM_UPWIND)\n"
                "  • Expert Mode: problem.solve(hjb_solver=hjb, fp_solver=fp)\n"
                "  • Auto Mode: problem.solve() [no scheme/solver params]"
            )

        # ─────────────────────────────────────────────────────────────────────
        # Safe Mode: Automatic dual pairing via scheme selection
        # ─────────────────────────────────────────────────────────────────────
        if safe_mode:
            # Convert string to NumericalScheme if needed
            from mfgarchon.types import NumericalScheme

            if isinstance(scheme, str):
                try:
                    scheme = NumericalScheme(scheme)
                except ValueError:
                    raise ValueError(
                        f"Unknown scheme string: {scheme!r}. Valid schemes: {[s.value for s in NumericalScheme]}"
                    ) from None

            # Issue #1155: translate config.hjb / config.fp to solver kwargs.
            # Non-default fields that have clear mappings are threaded; unknown /
            # unsupported non-default fields raise NotImplementedError (fail-loud).
            from mfgarchon.config.translator import fp_config_to_kwargs, hjb_config_to_kwargs

            _hjb_ctor_kw = hjb_config_to_kwargs(config.hjb, scheme)
            _fp_ctor_kw = fp_config_to_kwargs(config.fp, scheme)

            # Create validated dual pair (Phase 2 factory)
            hjb_solver, fp_solver = create_paired_solvers(
                problem=self,
                scheme=scheme,
                hjb_config=_hjb_ctor_kw,
                fp_config=_fp_ctor_kw,
                validate_duality=True,  # Guaranteed dual by construction
            )

            if verbose:
                from mfgarchon.utils.mfg_logging import get_logger

                logger = get_logger(__name__)
                logger.info(f"Safe Mode: Created dual solver pair for {scheme.value}")

        # ─────────────────────────────────────────────────────────────────────
        # Expert Mode: Manual solver injection with duality validation
        # ─────────────────────────────────────────────────────────────────────
        elif expert_mode:
            # Both solvers must be provided
            if hjb_solver is None or fp_solver is None:
                raise ValueError(
                    "Expert Mode requires BOTH hjb_solver and fp_solver. "
                    "You provided only one. Either:\n"
                    "  • Provide both: problem.solve(hjb_solver=hjb, fp_solver=fp)\n"
                    "  • Use Safe Mode: problem.solve(scheme=NumericalScheme.FDM_UPWIND)\n"
                    "  • Use Auto Mode: problem.solve() [omit both]"
                )

            # A hand-built solver states every setting of its side, so a field the caller set in config.hjb or config.fp
            # beside it is a second statement, refused by name, unless it is None in a field whose type admits None (#2922,
            # the user's rulings of 2026-12-01)
            for section, side, solver in ((config.hjb, "hjb", hjb_solver), (config.fp, "fp", fp_solver)):
                for where, leaf, name in _set_leaves(section, f"config.{side}"):
                    setting_given_once(
                        "problem.solve()",
                        name,
                        None,
                        given=solver,
                        given_as=f"problem.solve({side}_solver=), a hand-built solver",
                        sections=((where, leaf),),
                    )

            # Validate duality (educational warnings if mismatched)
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

        # ─────────────────────────────────────────────────────────────────────
        # Auto Mode: Intelligent scheme selection (Phase 3 future work)
        # ─────────────────────────────────────────────────────────────────────
        else:  # auto_mode
            # Phase 3 TODO: Implement geometry introspection
            # For now, get_recommended_scheme() returns FDM_UPWIND as safe default
            recommended_scheme = get_recommended_scheme(self)

            # Issue #1155: translate config.hjb / config.fp to solver kwargs.
            from mfgarchon.config.translator import fp_config_to_kwargs, hjb_config_to_kwargs

            _hjb_ctor_kw = hjb_config_to_kwargs(config.hjb, recommended_scheme)
            _fp_ctor_kw = fp_config_to_kwargs(config.fp, recommended_scheme)

            hjb_solver, fp_solver = create_paired_solvers(
                problem=self,
                scheme=recommended_scheme,
                hjb_config=_hjb_ctor_kw,
                fp_config=_fp_ctor_kw,
                validate_duality=True,
            )

            if verbose:
                from mfgarchon.utils.mfg_logging import get_logger

                logger = get_logger(__name__)
                logger.info(f"Auto Mode: Selected {recommended_scheme.value} (geometry-based recommendation)")

        # ─────────────────────────────────────────────────────────────────────
        # Create fixed-point iterator with selected/validated solvers
        # ─────────────────────────────────────────────────────────────────────
        # Issue #1155: thread the backend from config to the iterator. Its damping, Anderson included, is the one this
        # route read above through the settings' owner, handed as damping= (#2997, #2922).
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
            # statement of each setting (#2922)
            damping=damping,
            # No volatility= override: each solver reads this problem's own volatility, with its
            # declared kind, so both the HJB and FP solvers see the full volatility, as supplied
            # (#1248, #2376). Until #2378 part 2a this forwarded self._volatility without the kind,
            # and ten sites told it apart from a user override by identity. A pair built from another
            # problem's volatility is refused by the iterator's pairing guard (#2420 review).
            **_backend_kw,
        )

        return solver.solve(
            max_iterations=max_iterations, tolerance=tolerance, absolute_tolerance=absolute_tolerance, verbose=verbose
        )

    # ==========================================================================
    # Parameter Variation Helpers for the model/domain/conditions form (Issue #875)
    # ==========================================================================

    def with_model(self, model: Any) -> MFGProblem:
        """Return new problem with different model (game rules).

        Requires that this problem was created with model/domain/conditions.
        """
        if self._v1_model is None:
            raise ValueError("with_model() requires a problem created with model/domain/conditions")
        self._refuse_a_rebuild_that_drops("with_model()")
        return self._rebuilt(model=model)

    def with_domain(self, domain: Any) -> MFGProblem:
        """Return new problem with different domain (spatial geometry)."""
        if self._v1_model is None:
            raise ValueError("with_domain() requires a problem created with model/domain/conditions")
        self._refuse_a_rebuild_that_drops("with_domain()")
        return self._rebuilt(domain=domain)

    def with_conditions(self, conditions: Any) -> MFGProblem:
        """Return new problem with different conditions (time + IC/TC)."""
        if self._v1_model is None:
            raise ValueError("with_conditions() requires a problem created with model/domain/conditions")
        self._refuse_a_rebuild_that_drops("with_conditions()")
        return self._rebuilt(conditions=conditions)

    def _refuse_a_rebuild_that_drops(self, method: str) -> None:
        """Refuse by name what this problem's declaration lists (#3018): ``method``, the call as a message names it,
        builds an `MFGProblem`, which holds none of it, so each would be dropped from the problem it returns. The
        advice is each input's own, as a route's refusal gives it."""
        declared = self._inputs_read_by_one_route()
        if declared:
            raise NotImplementedError(
                f"{method} builds an MFGProblem, which does not hold {', '.join(declared)}, held by this "
                f"{type(self).__name__}: each would be dropped. {advice_for(declared)} (#3018)."
            )

    def _rebuilt(self, **changes: Any) -> MFGProblem:
        """This problem built again from the inputs it was built from, with ``changes`` in their place (#2667).

        The one owner of what a rebuild carries: ``solve(Nt=)``, ``with_model``, ``with_domain`` and
        ``with_conditions`` all read it, so an input the constructor accepted -- ``source_term_hjb``,
        ``state_penalty``, ``nonlocal_operator``, ... -- is not dropped by one of them. The constructor's own
        validation runs again on the result. It builds ``MFGProblem``, not ``type(self)``, as the four sites did.

        A components-form problem is rebuilt from its own record (#2666), which
        ``StochasticMFGProblem.create_conditional_problem`` reads. ``solve(Nt=)`` and ``with_*`` still refuse
        that form before they get here.
        """
        if self._v1_model is None:
            return MFGProblem(**{**self._components_inputs, **changes})
        inputs = {"model": self._v1_model, "domain": self.geometry, "conditions": self._v1_conditions, "Nt": self.Nt}
        return MFGProblem(**{**inputs, **self._v1_inputs, **changes})

    # No with_volatility() or with_T() — these are premature convenience shortcuts
    # that break orthogonality. The volatility lives in Model, T lives in Conditions.
    # Use with_model(Model(hamiltonian=H, volatility=0.2)) or
    # with_conditions(Conditions(u_terminal=..., m_initial=..., T=2.0)) instead.
