"""MFG Components and evaluation mixins.

This module contains:
- MFGComponents: Dataclass for custom MFG problem definition
- HamiltonianMixin: Mixin providing Hamiltonian evaluation methods (H, dH_dm, dH_dp)
- ConditionsMixin: Mixin providing initial/final/boundary condition methods

The mixin pattern allows MFGProblem to inherit these methods while keeping
the logic in separate, focused modules.
"""

from __future__ import annotations

import copy
from dataclasses import KW_ONLY, dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.core.derivatives import DerivativeTensors, to_multi_index_dict
from mfgarchon.core.model import refuse_what_does_not_describe_one_game
from mfgarchon.types.callable_protocols import (
    CONDITION_SLOTS,
    _remembered,
    coordinate_tuple,
    keeping_what_it_froze,
    point_tuple,
)
from mfgarchon.types.held import _RefusesWritesOnceBuilt, writes_refused

# Issue #670: npart, ppart imports removed - no default Hamiltonian
from mfgarchon.utils.mfg_logging import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mfgarchon.geometry.boundary.conditions import BoundaryConditions
    from mfgarchon.geometry.protocol import GeometryProtocol
    from mfgarchon.types import HamiltonianJacobians

# Define a limit for values before squaring to prevent overflow within H
VALUE_BEFORE_SQUARE_LIMIT = 1e150


# ============================================================================
# MFG Components for Custom Problem Definition
# ============================================================================


# Where each field of a problem's own components is given, in both forms, as the refusal of an assignment of it after
# construction advises (#3018 stage 2, line 68)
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
    Container for all components that define a custom MFG problem.

    Issue #673: Class-based Hamiltonian API only (legacy function-based removed).

    Hamiltonian Specification
    -------------------------
    Use class-based Hamiltonian (HamiltonianBase subclass):

    ```python
    from mfgarchon.core.hamiltonian import SeparableHamiltonian, QuadraticControlCost

    H = SeparableHamiltonian(
        control_cost=QuadraticControlCost(control_cost=1.0),
        coupling=lambda m: m**2,
        coupling_dm=lambda m: 2*m,
    )
    components = MFGComponents(hamiltonian=H, m_initial=..., u_terminal=...)
    ```

    Or use Lagrangian (auto-converted via Legendre transform):

    ```python
    from mfgarchon.core.hamiltonian import LagrangianBase

    class MyLagrangian(LagrangianBase):
        convex_in_alpha = True  # the numerical Legendre step's precondition, the author's to state (#3092)

        def __call__(self, t, x, alpha, m):
            return 0.5 * np.sum(alpha**2)

    components = MFGComponents(lagrangian=MyLagrangian(), m_initial=..., u_terminal=...)
    ```

    Attributes
    ----------
    hamiltonian : HamiltonianBase, optional
        Class-based Hamiltonian H(t, x, p, m). Give it or ``lagrangian``, not both (#2901).
    lagrangian : LagrangianBase, optional
        The alternative to ``hamiltonian``. The problem built from these components builds its Hamiltonian (the
        ``SeparableHamiltonian`` on a ``SeparableLagrangian``'s control cost, potential and coupling, ``DualHamiltonian``
        of any other ``LagrangianBase``, which ``as_hamiltonian()`` and ``legendre_transform()`` return too; #3092) and
        holds it:
        ``hamiltonian`` stays ``None``, as given, and the derived Hamiltonian is read through
        ``MFGProblem.hamiltonian_class`` (user ruling, 2026-11-11; #3028).
    m_initial : Callable | NDArray
        Initial density distribution m_0(x).
    u_terminal : Callable | NDArray
        Terminal value function u_T(x).
    boundary_conditions : BoundaryConditions, optional
        Boundary conditions for the domain.
    """

    # Class-based Hamiltonian or Lagrangian (Issue #673)
    hamiltonian: Any = None  # HamiltonianBase instance
    lagrangian: Any = None  # LagrangianBase instance (auto-converted)

    # Initial and terminal conditions
    m_initial: Callable | NDArray | None = None  # m_0(x): initial density
    u_terminal: Callable | NDArray | None = None  # u_T(x): terminal value function

    # The fields below are keyword-only: u_final, once the fifth field, is deleted, and a fifth positional argument
    # must not land in boundary_conditions.
    _: KW_ONLY

    # Boundary conditions
    boundary_conditions: BoundaryConditions | None = None

    # Problem parameters and metadata
    parameters: dict[str, Any] = field(default_factory=dict)
    description: str = "MFG Problem"
    problem_type: str = "mfg"

    def __setattr__(self, name: str, value: Any) -> None:
        """Assign ``name``, refused once a built problem holds these components, private names included (#3018 stage 2,
        line 66): the build marks what the problem holds (#3092). The boundary conditions are not judged, line 51's
        allowance (the approver's ruling of 2026-11-30)."""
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
        with its soft wall, or a Hamiltonian that is not a ``HamiltonianBase``. The components hold the fields as given:
        the problem built from them derives its Hamiltonian and Lagrangian from these fields as they are then
        (`derive_the_hamiltonian_and_lagrangian`, #3028). In the components= form nothing derived is written into
        them; a model/domain/conditions problem marks its own (`mark_as_built_from_a_model`)."""
        refuse_what_does_not_describe_one_game(self.hamiltonian, self.lagrangian, "MFGComponents")


def own_copy_for_a_problem(components: MFGComponents | None) -> MFGComponents | None:
    """The copy of ``components`` a problem holds, and its record of its inputs replays (#2702, #3028).

    A construction marks the components it holds as its own, which then refuse an assignment (#3018 stage 2; the build's
    walk, #3092); into a shallow copy, the mark leaves the caller's components object the caller's to change. Nothing
    derived is written into them: the problem holds what it derives (#3028). On the copy the build holds each array as a
    read-only copy and the parameters as a dict that refuses an in-place change (#3092); the other values are shared, and no construction
    writes into the caller's (#2702's census). ``MFGProblem`` reads this.
    """
    return None if components is None else copy.copy(components)


def _shown_name(components: MFGComponents) -> str:
    """The class a message names: ``MFGComponents`` for the model form's, whose class is a private mark, else the
    caller's own class."""
    return "MFGComponents" if isinstance(components, _ComponentsBuiltFromAModel) else type(components).__name__


class _ComponentsBuiltFromAModel(MFGComponents):
    """The components a model/domain/conditions problem's construction builds from its ``Model`` and ``Conditions``:
    derived, and a description of part of the game, since they hold no field for the Model's ``coupling_cost``,
    ``terminal_coupling``, ``volatility`` or ``volatility_kind`` (#3028 plan v3, § 4.7). The class adds no field and is
    the mark: ``copy.copy``, ``copy.deepcopy``, pickle and ``dataclasses.replace`` all keep an object's class, where
    ``dataclasses.replace`` would drop an attribute set on the instance. ``MFGProblem``'s components form refuses it."""

    def __repr__(self) -> str:
        """As ``MFGComponents``: the class is a private mark, not a name a caller builds."""
        return "MFGComponents" + super().__repr__()[len(type(self).__qualname__) :]


def mark_as_built_from_a_model(components: MFGComponents | None) -> None:
    """Mark ``components`` as the ones a model/domain/conditions problem's construction builds from its Model: their
    class becomes `_ComponentsBuiltFromAModel`, which adds no field (#3028 plan v3 § 4.7). The construction's one deriver
    calls it, for a problem built and for one unpickled or copied, whose components a pickle written before the class
    existed holds as plain ``MFGComponents`` (plan v4, review 2's B2)."""
    if components is not None and type(components) is MFGComponents:
        components.__class__ = _ComponentsBuiltFromAModel


# ============================================================================
# Hamiltonian Mixin - H, dH_dm, Jacobian, Coupling
# ============================================================================


class HamiltonianMixin:
    """
    Mixin class providing Hamiltonian evaluation methods.

    Provides:
    - H(): Hamiltonian evaluation
    - dH_dm(): Hamiltonian derivative w.r.t. density
    - get_hjb_hamiltonian_jacobian_contrib(): Jacobian for Newton methods
    - get_hjb_residual_m_coupling_term(): Coupling terms

    Required attributes from the inheriting class:
    - components: MFGComponents | None
    - _hamiltonian: the Hamiltonian the problem's construction derived (#3028)
    - is_custom: bool
    - tSpace: np.ndarray
    - spatial_shape: tuple
    - dimension: int
    - _get_spatial_grid_internal(): method
    - _get_num_intervals(): method
    - _get_spacing(): method
    """

    # Type hints for attributes expected from MFGProblem
    components: MFGComponents | None
    _hamiltonian: Any
    is_custom: bool
    tSpace: np.ndarray
    spatial_shape: tuple
    dimension: int

    def _validate_hamiltonian_components(self) -> None:
        """Validate Hamiltonian-related components.

        Issue #670, #673: Class-based Hamiltonian required - no function-based API.
        """
        # Issue #670: components must be provided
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

        # Issue #673: Class-based Hamiltonian required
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
        Hamiltonian function H(t, x, p, m).

        Issue #673: Class-based Hamiltonian API only - no legacy function support.

        Args:
            x_idx: Grid index (0 to Nx)
            m_at_x: Density at grid point x_idx
            derivs: Derivatives - DerivativeTensors or tuple-key dict {(1,): du/dx}
            t_idx: Time index (optional)
            x_position: Actual position coordinate (computed from x_idx if not provided)
            current_time: Actual time value (computed from t_idx if not provided)

        Returns:
            Hamiltonian value H(t, x, p, m)
        """
        if derivs is None:
            raise ValueError("Must provide 'derivs' to H()")

        # Get class-based Hamiltonian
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

        # Convert derivs to numpy p array for class-based H(t, x, p, m)
        if isinstance(derivs, DerivativeTensors):
            derivs_dict = to_multi_index_dict(derivs)
        else:
            derivs_dict = derivs

        # Extract momentum p from derivs dict
        if derivs_dict:
            dim = max(len(k) for k in derivs_dict) if derivs_dict else 1
            p = np.zeros(dim)
            for i in range(dim):
                key = tuple(1 if j == i else 0 for j in range(dim))
                p[i] = derivs_dict.get(key, 0.0)
        else:
            p = np.zeros(1)

        # Compute x_position if not provided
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

        # Compute current_time if not provided
        if current_time is None and t_idx is not None:
            current_time = self.tSpace[t_idx] if t_idx < len(self.tSpace) else 0.0
        if current_time is None:
            current_time = 0.0

        # One point, as a tuple of scalars
        x = point_tuple(x_position if x_position is not None else np.zeros(self.dimension))

        # Call class-based Hamiltonian directly: H(t, x, p, m)
        return float(H_class(x=x, m=m_at_x, p=p, t=current_time))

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
        Hamiltonian derivative with respect to density dH/dm.

        Issue #673: Class-based Hamiltonian API only - no legacy function support.

        Args:
            x_idx: Grid index (0 to Nx)
            m_at_x: Density at grid point x_idx
            derivs: Derivatives - DerivativeTensors or tuple-key dict {(1,): du/dx}
            t_idx: Time index (optional)
            x_position: Actual position coordinate (computed from x_idx if not provided)
            current_time: Actual time value (computed from t_idx if not provided)

        Returns:
            Derivative dH/dm at (t, x, p, m)
        """
        if derivs is None:
            raise ValueError("Must provide 'derivs' to dH_dm()")

        # Get class-based Hamiltonian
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

        # Convert derivs to numpy p array
        if isinstance(derivs, DerivativeTensors):
            derivs_dict = to_multi_index_dict(derivs)
        else:
            derivs_dict = derivs

        # Extract momentum p from derivs dict
        if derivs_dict:
            dim = max(len(k) for k in derivs_dict) if derivs_dict else 1
            p = np.zeros(dim)
            for i in range(dim):
                key = tuple(1 if j == i else 0 for j in range(dim))
                p[i] = derivs_dict.get(key, 0.0)
        else:
            p = np.zeros(1)

        # Compute x_position if not provided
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

        # Compute current_time if not provided
        if current_time is None and t_idx is not None:
            current_time = self.tSpace[t_idx] if t_idx < len(self.tSpace) else 0.0
        if current_time is None:
            current_time = 0.0

        # One point, as a tuple of scalars
        x = point_tuple(x_position if x_position is not None else np.zeros(self.dimension))

        # Call class-based Hamiltonian.dm() directly: dm(t, x, p, m)
        return float(H_class.dm(x=x, m=m_at_x, p=p, t=current_time))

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
        Hamiltonian derivative with respect to momentum dH/dp.

        Issue #673: Class-based Hamiltonian API - calls H.dp() directly.

        Args:
            x_idx: Grid/point index
            m_at_x: Density at the point
            derivs: Derivatives - DerivativeTensors or tuple-key dict
            t_idx: Time index (optional)
            x_position: Actual position coordinate (optional)
            current_time: Actual time value (optional)

        Returns:
            Array of shape (dimension,) containing dH/dp_i for each dimension.
        """
        # Get class-based Hamiltonian
        H_class = self._hamiltonian
        if H_class is None:
            raise ValueError("Class-based Hamiltonian must be provided in MFGComponents.")

        # Convert derivs to numpy p array
        if isinstance(derivs, DerivativeTensors):
            derivs_dict = to_multi_index_dict(derivs)
        else:
            derivs_dict = derivs

        # Extract momentum p from derivs dict
        if derivs_dict:
            dim = max(len(k) for k in derivs_dict) if derivs_dict else 1
            p = np.zeros(dim)
            for i in range(dim):
                key = tuple(1 if j == i else 0 for j in range(dim))
                p[i] = derivs_dict.get(key, 0.0)
        else:
            p = np.zeros(1)

        # Compute x_position if not provided
        if x_position is None:
            spatial_grid = self._get_spatial_grid_internal()
            if spatial_grid is not None:
                x_position = spatial_grid[x_idx]

        # Compute current_time if not provided
        if current_time is None and t_idx is not None:
            current_time = self.tSpace[t_idx] if t_idx < len(self.tSpace) else 0.0
        if current_time is None:
            current_time = 0.0

        # One point, as a tuple of scalars
        x = point_tuple(x_position if x_position is not None else np.zeros(self.dimension))

        # Call class-based Hamiltonian.dp() directly: dp(t, x, p, m)
        return H_class.dp(x=x, m=m_at_x, p=p, t=current_time)

    def get_hjb_hamiltonian_jacobian_contrib(
        self,
        U_for_jacobian_terms: np.ndarray,
        t_idx_n: int,
    ) -> HamiltonianJacobians | None:
        """
        Compute Hamiltonian Jacobian components for advanced HJB solvers.

        Returns structured Jacobian coefficients (diagonal, lower, upper) that form
        a tridiagonal matrix for Newton/policy iteration schemes.

        Issue #673: Class-based Hamiltonian API - uses H.jacobian_fd() method.

        Args:
            U_for_jacobian_terms: Current value function estimate, shape (Nx,)
            t_idx_n: Time index for evaluation

        Returns:
            HamiltonianJacobians dataclass with diagonal, lower, upper components,
            or None if not applicable.
        """
        # Issue #673: Get Jacobian from class-based Hamiltonian
        H_class = self._hamiltonian
        # Issue #1068: getattr with sentinel replaces hasattr() for optional-method check.
        # Body remains pass: solver reads H.jacobian_fd() directly when it needs it.
        if H_class is not None and getattr(H_class, "jacobian_fd", None) is not None:
            # Solver will use H.jacobian_fd() directly when needed
            # Return None here - let solver handle it with full context
            pass

        # No custom jacobian - return None (solver will use FD approximation)
        return None

    def get_hjb_residual_m_coupling_term(
        self,
        M_density_at_n_plus_1: np.ndarray,
        U_n_current_guess_derivatives: dict[str, np.ndarray],
        x_idx: int,
        t_idx_n: int,
    ) -> float | None:
        """Optional coupling term for residual computation.

        Issue #673: Coupling is now part of the HamiltonianBase class.
        This method returns None - coupling handled via H.dm().
        """
        # Issue #673: Coupling is inside Hamiltonian - no separate coupling_func
        return None


# ============================================================================
# Conditions Mixin - Initial, Final, Boundary Conditions
# ============================================================================


class ConditionsMixin:
    """
    Mixin class providing initial/final/boundary condition methods.

    Provides:
    - _setup_custom_initial_density(): Initial density setup
    - _setup_custom_final_value(): Final value setup
    - get_boundary_conditions(): Boundary condition access

    Required attributes from the inheriting class:
    - components: MFGComponents | None
    - is_custom: bool
    - m_init: np.ndarray
    - u_fin: np.ndarray
    - dimension: int
    - _get_spatial_grid_internal(): method
    - _get_num_intervals(): method
    """

    # Type hints for attributes expected from MFGProblem
    components: MFGComponents | None
    is_custom: bool
    m_init: np.ndarray
    u_fin: np.ndarray
    dimension: int
    geometry: GeometryProtocol

    def _condition_on_grid(self, condition: Any, time_value: float, role: str) -> NDArray | None:
        """``condition`` on the problem's grid, read by the names it declares at ``time_value`` if it declares time
        (#2431, #2875), or None with no grid to read it on. The grid is its first batch, so its reads are compared here.
        On a network it is read at each node instead, with the node as x (#1472)."""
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
        """Setup custom initial density function m_0(x)."""
        if self.components is None or self.components.m_initial is None:
            return

        m_initial = self.components.m_initial

        # Issue #681: Handle NDArray m_initial (shape validated in _initialize_functions)
        if isinstance(m_initial, np.ndarray):
            self.m_initial.flat[:] = m_initial.flat[: len(self.m_initial.flat)]
            return

        # Issue #672: Remove silent clamping - validation happens in _initialize_functions()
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
        """Setup custom final value function u_T(x), read at the terminal time if it declares time."""
        if self.components is None or self.components.u_terminal is None:
            return

        u_terminal = self.components.u_terminal

        # Issue #681: Handle NDArray u_terminal (shape validated in _initialize_functions)
        if isinstance(u_terminal, np.ndarray):
            self.u_terminal.flat[:] = u_terminal.flat[: len(self.u_terminal.flat)]
            return

        terminal_time = float(self.tSpace[-1]) if len(self.tSpace) > 0 else 0.0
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
        """The BC this problem's solvers share: the one owner of which channel supplies it (#2530, row B9).

        A solver handed its own BC uses that one (`BaseMFGSolver._lookup_boundary_conditions`); every other reader
        asks here, so the HJB and the FP of one problem read one BC. A graph geometry's node BCs are its own (#1471):
        the owner returns them, None included, and a components BC beside them is refused.

        - The geometry's BC, when the geometry declares one: ``has_explicit_boundary_conditions`` on a `Geometry`,
          and a BC from ``get_boundary_conditions`` on any other `GeometryProtocol`, whose contract answers None
          when none is declared (a point cloud: always None). A components BC
          given as well is a second declaration of the same BC, and the two must declare one condition
          (`BoundaryConditions.declares_the_same_as`); two that differ are refused by name. On the
          ``spatial_bounds=`` route the grid is built with the components BC (`MFGProblem._init_grid`), so there
          the two are one.
        - The components BC, on a geometry that declares none: an implicit domain, a point cloud, a mesh with no
          BC attached. It is refused where part of it would be dropped on this geometry
          (`BoundaryConditions.refuse_faces_absent_from`), and so is one bound to another grid whose periodic axes
          differ from this geometry's; it keeps its own binding (#3125).
        - A geometry periodic on every axis, a torus, answers ``BoundaryConditions(dimension=d)``, bound to it: it has
          no face to condition (#3125). This comes before the geometry's own default, which on a torus is one it has
          no face for.
        - The geometry's own default, where it has one.
        - Otherwise no channel declares a BC, and it is refused by name (#2589).

        A FLUX in the BC it returns is refused (`refuse_shared_flux`): it is the FP's alone, given to the FP solver as
        its own BC (#2581, user ruling 2026-10-09, B-2).
        """
        from mfgarchon.geometry.base import Geometry, GraphGeometry
        from mfgarchon.geometry.boundary.bc_utils import refuse_shared_flux
        from mfgarchon.geometry.boundary.conditions import BoundaryConditions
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
        # One exit: every channel's BC leaves through the FLUX refusal (B-2), which passes a network's node BCs through.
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
                declared.refuse_faces_absent_from(geometry)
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
