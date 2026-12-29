"""``MFGComponents``, the description of the game in the components= form, and the mixins that give `MFGProblem` its
Hamiltonian reads and its initial, terminal and boundary conditions.
"""

from __future__ import annotations

import copy
from dataclasses import KW_ONLY, dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.core.derivatives import DerivativeTensors, to_multi_index_dict
from mfgarchon.core.hamiltonian import HEvalState
from mfgarchon.core.model import refuse_what_does_not_describe_one_game
from mfgarchon.types.callable_protocols import (
    CONDITION_SLOTS,
    _remembered,
    coordinate_tuple,
    keeping_what_it_froze,
    point_tuple,
)
from mfgarchon.types.held import _RefusesWritesOnceBuilt, writes_refused
from mfgarchon.utils.mfg_logging import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mfgarchon.geometry.boundary.conditions import BoundaryConditions
    from mfgarchon.geometry.protocol import GeometryProtocol

# No code reads this
VALUE_BEFORE_SQUARE_LIMIT = 1e150


# === The components ===


# Where each field of a problem's own components is given, in both forms, as the refusal of an assignment of it after
# construction advises
_FIELD_ADVICE: dict[str, str] = {
    "hamiltonian": "Give it as MFGComponents(hamiltonian=) in the components= form, or as Model(hamiltonian=) in the "
    "model/domain/conditions form",
    "lagrangian": "Give it as MFGComponents(lagrangian=) in the components= form; in the model/domain/conditions form "
    "Model(lagrangian=) cannot yet be assembled (#2429)",
    "m_initial": "Give it as MFGComponents(m_initial=) in the components= form, or as Conditions(m_initial=) in the "
    "model/domain/conditions form",
    "u_terminal": "Give it as MFGComponents(u_terminal=) in the components= form, or as Conditions(u_terminal=) in the "
    "model/domain/conditions form",
    "parameters": "Give it as MFGComponents(parameters=) in the components= form, and build a new problem: a built "
    "problem's components refuse an in-place change to their parameters (#3092)",
    "description": "Give it as MFGComponents(description=) in the components= form; the model/domain/conditions form "
    "takes none (#2623)",
    "problem_type": "Give it as MFGComponents(problem_type=) in the components= form; the model/domain/conditions form "
    "takes none (#2623)",
}
_OWN_DATA_ADVICE = "Keep it in the components' parameters: MFGComponents(parameters=) in the components= form"


@dataclass
class MFGComponents(_RefusesWritesOnceBuilt):
    """
    The game as the components= form of `MFGProblem` takes it: a Hamiltonian or a Lagrangian, and the initial and
    terminal conditions.

    ```python
    from mfgarchon.core.hamiltonian import SeparableHamiltonian, QuadraticControlCost

    H = SeparableHamiltonian(
        control_cost=QuadraticControlCost(lambda_=1.0),
        coupling=lambda m: m**2,
        coupling_dm=lambda m: 2 * m,
    )
    components = MFGComponents(hamiltonian=H, m_initial=..., u_terminal=...)
    ```

    Attributes
    ----------
    hamiltonian : HamiltonianBase, optional
        The Hamiltonian H(t, x, p, m). Give it or ``lagrangian``, not both.
    lagrangian : LagrangianBase, optional
        The alternative to ``hamiltonian``. The problem built from these components derives its Hamiltonian from it:
        the ``SeparableHamiltonian`` on a ``SeparableLagrangian``'s control cost, potential and coupling, and
        ``DualHamiltonian`` of any other ``LagrangianBase``. The latter's numerical Legendre step reads one point at a
        time, so the FDM, FVM and semi-Lagrangian schemes, which hand it a batch, raise on it. Under FDM_UPWIND and the
        FVM schemes a Lagrangian that overrides ``conjugate_argmax`` and ``evaluate_hamiltonian``, both reading a
        batch, solves. ``hamiltonian`` stays ``None``, as given; the derived one is ``MFGProblem.hamiltonian_class``.
    m_initial : Callable | NDArray
        The initial density m_0(x), or its values on the problem's grid.
    u_terminal : Callable | NDArray
        The terminal value u_T(x), or its values on the problem's grid.
    boundary_conditions : BoundaryConditions, optional
        The boundary conditions, where the geometry declares none (`ConditionsMixin.get_boundary_conditions`).
    """

    # One of the two
    hamiltonian: Any = None
    lagrangian: Any = None

    m_initial: Callable | NDArray | None = None  # m_0(x): initial density
    u_terminal: Callable | NDArray | None = None  # u_T(x): terminal value function

    # The fields below are keyword-only: a fifth positional argument must not land in boundary_conditions.
    _: KW_ONLY

    boundary_conditions: BoundaryConditions | None = None

    parameters: dict[str, Any] = field(default_factory=dict)
    description: str = "MFG Problem"
    problem_type: str = "mfg"

    def __setattr__(self, name: str, value: Any) -> None:
        """Assign ``name``, refused once a built problem holds these components, private names included: the build
        marks what the problem holds. The boundary conditions are not judged here: the routes that do not read them
        refuse them (`MFGProblem._inputs_some_route_refuses`)."""
        if name != "boundary_conditions" and writes_refused(self):
            advice = _FIELD_ADVICE.get(name, _OWN_DATA_ADVICE)
            raise NotImplementedError(
                f"{_shown_name(self)}.{name} assigned on a problem's own components after MFGProblem.__init__ "
                f"returned: the problem was built from them, and they are assigned only before it returns. {advice} "
                "(#3018)."
            )
        object.__setattr__(self, name, value)

    def __post_init__(self):
        """Refuse what does not describe one game: neither a Hamiltonian nor a Lagrangian, both, one a problem composed
        with its soft wall, or a Hamiltonian that is not a ``HamiltonianBase``. The components hold the fields as
        given: the problem built from them derives its Hamiltonian and Lagrangian from these fields as they are then
        (`derive_the_hamiltonian_and_lagrangian`). In the components= form nothing derived is written into them; a
        model/domain/conditions problem marks its own (`mark_as_built_from_a_model`)."""
        refuse_what_does_not_describe_one_game(self.hamiltonian, self.lagrangian, "MFGComponents")


def own_copy_for_a_problem(components: MFGComponents | None) -> MFGComponents | None:
    """The copy of ``components`` a problem holds, and its record of its inputs replays.

    A construction marks the components it holds as its own, which then refuse an assignment; into a shallow copy,
    the mark leaves the caller's object the caller's to change. Nothing derived is written into them: the problem
    holds what it derives. On the copy the build holds each array as a read-only copy and the parameters as a dict
    that refuses an in-place change; the other values are shared, and no construction writes into the caller's.
    """
    return None if components is None else copy.copy(components)


def _shown_name(components: MFGComponents) -> str:
    """The class a message names: ``MFGComponents`` for the model form's, whose class is a private mark, else the
    caller's own class."""
    return "MFGComponents" if isinstance(components, _ComponentsBuiltFromAModel) else type(components).__name__


class _ComponentsBuiltFromAModel(MFGComponents):
    """The components a model/domain/conditions problem's construction builds from its ``Model`` and ``Conditions``:
    derived, and a description of part of the game, since they hold no field for the Model's ``coupling_cost``,
    ``terminal_coupling``, ``volatility`` or ``volatility_kind``. The class adds no field and is the mark:
    ``copy.copy``, ``copy.deepcopy``, pickle and ``dataclasses.replace`` all keep an object's class, where
    ``dataclasses.replace`` would drop an attribute set on the instance. ``MFGProblem``'s components form refuses it."""

    def __repr__(self) -> str:
        """As ``MFGComponents``: the class is a private mark, not a name a caller builds."""
        return "MFGComponents" + super().__repr__()[len(type(self).__qualname__) :]


def mark_as_built_from_a_model(components: MFGComponents | None) -> None:
    """Mark ``components`` as the ones a model/domain/conditions problem's construction builds from its Model: their
    class becomes `_ComponentsBuiltFromAModel`, which adds no field. The construction's one deriver calls it, for a
    problem built and for one unpickled or copied, whose components a pickle written before the class existed holds
    as plain ``MFGComponents``."""
    if components is not None and type(components) is MFGComponents:
        components.__class__ = _ComponentsBuiltFromAModel


# === Reads of the Hamiltonian ===


class HamiltonianMixin:
    """
    The problem's Hamiltonian and its derivatives read at one grid point, with the momentum given as derivatives of u.

    Read from the inheriting class: ``components``, ``_hamiltonian`` (the one the problem's construction derived),
    ``tSpace``, ``spatial_shape``, ``dimension``, ``geometry``, ``_get_spatial_grid_internal()``.
    """

    # Declared for a type checker: MFGProblem holds them
    components: MFGComponents | None
    _hamiltonian: Any
    is_custom: bool
    tSpace: np.ndarray
    spatial_shape: tuple
    dimension: int

    def _validate_hamiltonian_components(self) -> None:
        """Refuse a problem with no components, or with no Hamiltonian."""
        if self.components is None:
            raise ValueError(
                "MFGComponents must be provided. No default problem is supported.\n\n"
                "Example:\n"
                "  from mfgarchon.core.hamiltonian import SeparableHamiltonian, QuadraticControlCost\n\n"
                "  H = SeparableHamiltonian(\n"
                "      control_cost=QuadraticControlCost(control_cost=1.0),\n"
                "      coupling=lambda m: m**2,\n"
                "      coupling_dm=lambda m: 2*m,\n"
                "  )\n"
                "  components = MFGComponents(hamiltonian=H, m_initial=..., u_terminal=...)\n"
                "  problem = MFGProblem(geometry=grid, components=components, ...)"
            )

        if self._hamiltonian is None:
            raise ValueError(
                "Class-based Hamiltonian must be provided in MFGComponents.\n\n"
                "Example:\n"
                "  from mfgarchon.core.hamiltonian import SeparableHamiltonian, QuadraticControlCost\n\n"
                "  H = SeparableHamiltonian(\n"
                "      control_cost=QuadraticControlCost(control_cost=1.0),\n"
                "      coupling=lambda m: m**2,\n"
                "      coupling_dm=lambda m: 2*m,\n"
                "  )\n"
                "  components = MFGComponents(hamiltonian=H, m_initial=..., u_terminal=...)"
            )

    def H(
        self,
        x_idx: int,
        m_at_x: float,
        derivs: dict[tuple, float] | DerivativeTensors | None = None,
        *,
        t_idx: int | None = None,
        x_position: float | np.ndarray | None = None,
        current_time: float | None = None,
    ) -> float:
        """
        H(t, x, p, m) at one grid point.

        Args:
            x_idx: Grid index
            m_at_x: Density at that point
            derivs: Derivatives of u: DerivativeTensors, or a dict by multi-index such as {(1,): du/dx}
            t_idx: Time index, which gives current_time where that is not given; one beyond the time grid reads t = 0
            x_position: The point itself, read off the grid at x_idx where it is not given
            current_time: The time; 0 where neither it nor t_idx is given
        """
        if derivs is None:
            raise ValueError("Must provide 'derivs' to H()")

        H_class = self._hamiltonian
        if H_class is None:
            raise ValueError(
                "Class-based Hamiltonian must be provided in MFGComponents.\n\n"
                "Example:\n"
                "  from mfgarchon.core.hamiltonian import SeparableHamiltonian, QuadraticControlCost\n\n"
                "  H = SeparableHamiltonian(\n"
                "      control_cost=QuadraticControlCost(control_cost=1.0),\n"
                "      coupling=lambda m: m**2,\n"
                "      coupling_dm=lambda m: 2*m,\n"
                "  )\n"
                "  components = MFGComponents(hamiltonian=H, m_initial=..., u_terminal=...)"
            )

        if isinstance(derivs, DerivativeTensors):
            derivs_dict = to_multi_index_dict(derivs)
        else:
            derivs_dict = derivs

        if derivs_dict:
            dim = max(len(k) for k in derivs_dict) if derivs_dict else 1
            p = np.zeros(dim)
            for i in range(dim):
                key = tuple(1 if j == i else 0 for j in range(dim))
                p[i] = derivs_dict.get(key, 0.0)
        else:
            p = np.zeros(1)

        if x_position is None:
            if isinstance(x_idx, tuple):
                if self.geometry is not None and self.spatial_shape is not None and len(self.spatial_shape) > 1:
                    flat_idx = np.ravel_multi_index(x_idx, self.spatial_shape)
                    spatial_grid = self.geometry.get_spatial_grid()
                    x_position = spatial_grid[flat_idx]
            else:
                spatial_grid = self._get_spatial_grid_internal()
                if spatial_grid is not None:
                    x_position = spatial_grid[x_idx]

        if current_time is None and t_idx is not None:
            current_time = self.tSpace[t_idx] if t_idx < len(self.tSpace) else 0.0
        if current_time is None:
            current_time = 0.0

        # One point, as a tuple of scalars
        x = point_tuple(x_position if x_position is not None else np.zeros(self.dimension))

        return float(H_class.evaluate_H(HEvalState(x=x, m=m_at_x, p=p, t=current_time)))

    def dH_dm(
        self,
        x_idx: int,
        m_at_x: float,
        derivs: dict[tuple, float] | DerivativeTensors | None = None,
        *,
        t_idx: int | None = None,
        x_position: float | np.ndarray | None = None,
        current_time: float | None = None,
    ) -> float:
        """
        dH/dm at one grid point.

        Args:
            x_idx: Grid index
            m_at_x: Density at that point
            derivs: Derivatives of u: DerivativeTensors, or a dict by multi-index such as {(1,): du/dx}
            t_idx: Time index, which gives current_time where that is not given; one beyond the time grid reads t = 0
            x_position: The point itself, read off the grid at x_idx where it is not given
            current_time: The time; 0 where neither it nor t_idx is given
        """
        if derivs is None:
            raise ValueError("Must provide 'derivs' to dH_dm()")

        H_class = self._hamiltonian
        if H_class is None:
            raise ValueError(
                "Class-based Hamiltonian must be provided in MFGComponents.\n\n"
                "Example:\n"
                "  from mfgarchon.core.hamiltonian import SeparableHamiltonian, QuadraticControlCost\n\n"
                "  H = SeparableHamiltonian(\n"
                "      control_cost=QuadraticControlCost(control_cost=1.0),\n"
                "      coupling=lambda m: m**2,\n"
                "      coupling_dm=lambda m: 2*m,\n"
                "  )\n"
                "  components = MFGComponents(hamiltonian=H, m_initial=..., u_terminal=...)"
            )

        if isinstance(derivs, DerivativeTensors):
            derivs_dict = to_multi_index_dict(derivs)
        else:
            derivs_dict = derivs

        if derivs_dict:
            dim = max(len(k) for k in derivs_dict) if derivs_dict else 1
            p = np.zeros(dim)
            for i in range(dim):
                key = tuple(1 if j == i else 0 for j in range(dim))
                p[i] = derivs_dict.get(key, 0.0)
        else:
            p = np.zeros(1)

        if x_position is None:
            if isinstance(x_idx, tuple):
                if self.geometry is not None and self.spatial_shape is not None and len(self.spatial_shape) > 1:
                    flat_idx = np.ravel_multi_index(x_idx, self.spatial_shape)
                    spatial_grid = self.geometry.get_spatial_grid()
                    x_position = spatial_grid[flat_idx]
            else:
                spatial_grid = self._get_spatial_grid_internal()
                if spatial_grid is not None:
                    x_position = spatial_grid[x_idx]

        if current_time is None and t_idx is not None:
            current_time = self.tSpace[t_idx] if t_idx < len(self.tSpace) else 0.0
        if current_time is None:
            current_time = 0.0

        # One point, as a tuple of scalars
        x = point_tuple(x_position if x_position is not None else np.zeros(self.dimension))

        return float(H_class.dH_dm(HEvalState(x=x, m=m_at_x, p=p, t=current_time)))

    def dH_dp(
        self,
        x_idx: int,
        m_at_x: float,
        derivs: dict[tuple, float] | DerivativeTensors,
        t_idx: int | None = None,
        x_position: np.ndarray | None = None,
        current_time: float | None = None,
    ) -> np.ndarray:
        """
        dH/dp at one grid point, an array of one entry per dimension.

        Args:
            x_idx: Grid index
            m_at_x: Density at that point
            derivs: Derivatives of u: DerivativeTensors, or a dict by multi-index such as {(1,): du/dx}
            t_idx: Time index, which gives current_time where that is not given; one beyond the time grid reads t = 0
            x_position: The point itself, read off the grid at x_idx where it is not given
            current_time: The time; 0 where neither it nor t_idx is given
        """
        H_class = self._hamiltonian
        if H_class is None:
            raise ValueError("Class-based Hamiltonian must be provided in MFGComponents.")

        if isinstance(derivs, DerivativeTensors):
            derivs_dict = to_multi_index_dict(derivs)
        else:
            derivs_dict = derivs

        if derivs_dict:
            dim = max(len(k) for k in derivs_dict) if derivs_dict else 1
            p = np.zeros(dim)
            for i in range(dim):
                key = tuple(1 if j == i else 0 for j in range(dim))
                p[i] = derivs_dict.get(key, 0.0)
        else:
            p = np.zeros(1)

        if x_position is None:
            spatial_grid = self._get_spatial_grid_internal()
            if spatial_grid is not None:
                x_position = spatial_grid[x_idx]

        if current_time is None and t_idx is not None:
            current_time = self.tSpace[t_idx] if t_idx < len(self.tSpace) else 0.0
        if current_time is None:
            current_time = 0.0

        # One point, as a tuple of scalars
        x = point_tuple(x_position if x_position is not None else np.zeros(self.dimension))

        return H_class.evaluate_dp(HEvalState(x=x, m=m_at_x, p=p, t=current_time))


# === The initial, terminal and boundary conditions ===


class ConditionsMixin:
    """
    The initial density and the terminal value on the problem's grid, and the boundary conditions its solvers share.

    Read from the inheriting class: ``components``, ``dimension``, ``geometry``, ``tSpace``, the arrays ``m_initial``
    and ``u_terminal`` it writes into, ``_get_spatial_grid_internal()`` and ``_get_num_intervals()``.
    """

    # Declared for a type checker: MFGProblem holds them
    components: MFGComponents | None
    is_custom: bool
    m_init: np.ndarray
    u_fin: np.ndarray
    dimension: int
    geometry: GeometryProtocol

    def _condition_on_grid(self, condition: Any, time_value: float, role: str) -> NDArray | None:
        """``condition`` on the problem's grid, read by the names it declares at ``time_value`` if it declares time, or
        None with no grid to read it on. The grid is its first batch, so its reads are compared here. On a network it
        is read at each node instead, with the node as x."""
        bound = _remembered(condition, CONDITION_SLOTS, role)
        if "x" not in bound.passes:
            advice = keeping_what_it_froze(condition, "Name its space parameter x")
            raise TypeError(
                f"{role} {getattr(condition, '__qualname__', condition)!r} takes time and no space. It is a function of "
                f"space: {advice}."
            )
        if self.geometry is not None:
            from mfgarchon.utils.validation.components import read_a_condition_at_network_nodes

            at_each_node = read_a_condition_at_network_nodes(bound, self.geometry, time_value)
            if at_each_node is not None:
                return at_each_node
        num_intervals = self._get_num_intervals()
        if self.dimension == 1 and num_intervals is not None:
            grid = np.asarray(self._get_spatial_grid_internal())[: num_intervals + 1]
        elif self.geometry is not None:
            grid = np.asarray(self.geometry.get_spatial_grid())
        else:
            return None
        ndim = grid.shape[1] if grid.ndim > 1 else 1
        return np.asarray(bound(t=time_value, x=coordinate_tuple(grid, ndim)), dtype=float)

    def _setup_custom_initial_density(self) -> None:
        """Write the components' initial density into ``m_initial``."""
        if self.components is None or self.components.m_initial is None:
            return

        m_initial = self.components.m_initial

        # An array's shape is checked before this, by `validate_components`
        if isinstance(m_initial, np.ndarray):
            self.m_initial.flat[:] = m_initial.flat[: len(self.m_initial.flat)]
            return

        # Values are not moved: `_initialize_functions` checks them
        values = self._condition_on_grid(m_initial, 0.0, "m_initial")
        if values is None:
            import warnings

            warnings.warn(
                "Cannot setup custom initial density: dimension not 1D and no geometry available. "
                "Using default m_initial initialization.",
                UserWarning,
                stacklevel=2,
            )
            return
        self.m_initial.flat[:] = np.broadcast_to(values.ravel() if values.size > 1 else values, (self.m_initial.size,))

    def _setup_custom_final_value(self) -> None:
        """Write the components' terminal value into ``u_terminal``, read at the terminal time if it declares time."""
        if self.components is None or self.components.u_terminal is None:
            return

        u_terminal = self.components.u_terminal

        # An array's shape is checked before this, by `validate_components`
        if isinstance(u_terminal, np.ndarray):
            self.u_terminal.flat[:] = u_terminal.flat[: len(self.u_terminal.flat)]
            return

        terminal_time = float(self.tSpace[-1])
        values = self._condition_on_grid(u_terminal, terminal_time, "u_terminal")
        if values is None:
            import warnings

            warnings.warn(
                "Cannot setup custom final value: dimension not 1D and no geometry available. "
                "Using default u_terminal initialization.",
                UserWarning,
                stacklevel=2,
            )
            return
        self.u_terminal.flat[:] = np.broadcast_to(
            values.ravel() if values.size > 1 else values, (self.u_terminal.size,)
        )

    def get_boundary_conditions(self) -> BoundaryConditions | Any:
        """The BC this problem's solvers share: the one owner of which channel supplies it.

        A solver handed its own BC uses that one (`BaseMFGSolver._lookup_boundary_conditions`); every other reader
        asks here, so the HJB and the FP of one problem read one BC. A graph geometry's node BCs are its own: the
        owner returns them, None included, and a components BC beside them is refused.

        - The geometry's BC, when the geometry declares one: ``has_explicit_boundary_conditions`` on a `Geometry`,
          and a BC from ``get_boundary_conditions`` on any other `GeometryProtocol`, whose contract answers None
          when none is declared (a point cloud: always None). A components BC
          given as well is a second declaration of the same BC, and the two must declare one condition
          (`BoundaryConditions.declares_the_same_as`); two that differ are refused by name. On the
          ``spatial_bounds=`` route the grid is built with the components BC (`MFGProblem._init_grid`), so there
          the two are one.
        - The components BC, on a geometry that declares none: an implicit domain, a point cloud, a mesh with no BC
          attached. It is refused where part of it would be dropped on this geometry (`wrapped_axes`), and so is one
          bound to another grid whose periodic axes differ from this geometry's; it keeps its own binding.
        - A geometry periodic on every axis, a torus, answers ``BoundaryConditions(dimension=d)``, bound to it: it
          has no face to condition. This comes before the geometry's own default, which on a torus is one it has no
          face for.
        - The geometry's own default, where it has one.
        - Otherwise no channel declares a BC, and it is refused by name.

        A FLUX in the BC it returns is refused (`refuse_shared_flux`): it is the FP's alone, given to the FP solver
        as its own BC.
        """
        from mfgarchon.geometry.base import Geometry, GraphGeometry
        from mfgarchon.geometry.boundary.bc_utils import refuse_shared_flux
        from mfgarchon.geometry.boundary.conditions import BoundaryConditions, wrapped_axes
        from mfgarchon.geometry.protocols.topology import periodic_axes

        geometry = self.geometry
        declared = self.components.boundary_conditions if self.components is not None else None
        if isinstance(geometry, GraphGeometry) and declared is not None:
            raise ValueError(
                "MFGProblem.get_boundary_conditions: a network's node boundary conditions are declared on its "
                "graph geometry (#1471), and components.boundary_conditions is not read on a network. Remove it, "
                "or declare the node BCs on the geometry (set_boundary_conditions) before the problem is built."
            )
        if isinstance(geometry, Geometry):
            geometry_declares = geometry.has_explicit_boundary_conditions()
        else:
            geometry_declares = geometry is not None and geometry.get_boundary_conditions() is not None
        # One exit: every channel's BC leaves through the FLUX refusal, which passes a network's node BCs through.
        if isinstance(geometry, GraphGeometry):
            bc = geometry.get_boundary_conditions()
        elif geometry_declares:
            bc = geometry.get_boundary_conditions()
            if declared is not None and not declared.declares_the_same_as(bc):
                raise ValueError(
                    "MFGProblem.get_boundary_conditions: the problem declares its boundary conditions twice, on "
                    f"the geometry ({type(geometry).__name__}) and in components.boundary_conditions, and the two "
                    "differ. Both solvers read one BC, so one of the two would be dropped. Declare it once, on the "
                    "geometry, or give components the same BC (#2530)."
                )
        elif declared is not None:
            if geometry is not None:
                wrapped_axes(declared, geometry)
                bound_to = declared._query_geometry(None)
                if bound_to is not None and periodic_axes(bound_to) != periodic_axes(geometry):
                    raise ValueError(
                        "MFGProblem.get_boundary_conditions: components.boundary_conditions is bound to a "
                        f"{type(bound_to).__name__} whose periodic axes {periodic_axes(bound_to)} differ from the "
                        f"{periodic_axes(geometry)} the problem's {type(geometry).__name__} declares. Its placements "
                        "are decided on the grid it is bound to, so the two would disagree on which axes wrap. Give a "
                        "BC bound to a grid with the problem's periodic axes, or an unbound one (#3125)."
                    )
            bc = declared
        elif geometry is not None and len(periodic_axes(geometry)) == geometry.dimension:
            bc = BoundaryConditions(dimension=geometry.dimension).bind_geometry(geometry)
        elif geometry is not None and (own := geometry.get_boundary_conditions()) is not None:
            bc = own
        else:
            raise ValueError(
                "MFGProblem.get_boundary_conditions: no channel declares boundary conditions. The geometry "
                f"({type(geometry).__name__}) has none, and components.boundary_conditions is unset. A geometry "
                "a built problem holds takes none later: declare them on a new geometry before its problem is "
                "built -- TensorProductGrid(..., boundary_conditions=bc), or mesh.boundary_conditions = bc on a "
                "new mesh -- and build a new problem from it; or, on a geometry that holds none (an implicit "
                "domain, a point cloud), in components.boundary_conditions (#2589)."
            )
        return refuse_shared_flux(bc, consumer="MFGProblem.get_boundary_conditions")
