"""
Base solver classes, one per paradigm.

This module defines the foundational classes that all algorithm paradigms inherit from,
ensuring consistent interfaces while allowing paradigm-specific customization.

Boundary conditions:
    A solver reads its boundary conditions through `BaseMFGSolver.get_boundary_conditions`. A numerical solver also has
    `apply_boundary_conditions`, which applies them to a field.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.core.route_inputs import refuse_what_this_route_does_not_read
from mfgarchon.utils.exceptions import INNER_FAILURE_POLICIES, InnerSolveFailure

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mfgarchon.config import BaseConfig
    from mfgarchon.core import MFGProblem
    from mfgarchon.geometry.boundary import BoundaryConditions


class SchemeFamily(Enum):
    """
    Numerical scheme families for duality validation.

    This enum is used internally by the solver pairing system to validate
    HJB-FP duality relationships without relying on fragile class name matching.

    Solvers annotate themselves with a _scheme_family class attribute to enable refactoring-safe duality checking.

    Usage (solver implementation):
        >>> class HJBFDMSolver(BaseHJBSolver):
        ...     _scheme_family = SchemeFamily.FDM

    Usage (duality validation):
        >>> hjb_family = getattr(hjb_solver, '_scheme_family', SchemeFamily.GENERIC)
        >>> fp_family = getattr(fp_solver, '_scheme_family', SchemeFamily.GENERIC)
        >>> if hjb_family == fp_family and hjb_family != SchemeFamily.GENERIC:
        ...     # Same family → likely dual

    Scheme Families
    ---------------

    **FDM** (Finite Difference Methods):
        - Structured grid discretization
        - Discrete adjoint: div and grad are matrix transposes
        - Examples: Upwind, centered differences
        - Duality: Type A (exact discrete transpose)

    **SL** (Semi-Lagrangian):
        - Characteristic-based discretization
        - Discrete adjoint: Forward splatting (scatter) is transpose of backward interpolation (gather)
        - Examples: Linear interpolation, cubic interpolation
        - Duality: Type A (exact discrete transpose)

    **FVM** (Finite Volume Methods):
        - Conservation form discretization
        - Discrete adjoint: Numerical flux must be consistent
        - Examples: Godunov, Lax-Friedrichs, Roe
        - Duality: Type A (exact discrete transpose)

    **GFDM** (Meshfree/Generalized Finite Differences):
        - Point cloud discretization with weighted least squares
        - Continuous adjoint: Asymmetric neighborhoods prevent discrete transpose
        - Examples: RBF-FD, GFDM, particle methods
        - Duality: Type B (continuous only, L_FP = L_HJB^T + O(h))

    **FEM** (Finite Element Methods):
        - Variational discretization on unstructured meshes
        - Discrete adjoint: Mass and stiffness matrices are symmetric
        - Examples: P1 (linear), P2 (quadratic) Lagrange elements
        - Duality: Type A (exact discrete transpose for symmetric bilinear forms)
        - Backend: scikit-fem assembly

    **PINN** (Physics-Informed Neural Networks):
        - Neural network discretization
        - Shared architecture for dual solvers
        - Duality: Type B (continuous only)
          - The library has no solver of this family

    **GENERIC** (Unknown/Custom):
        - Default for solvers without explicit family annotation
        - Used as fallback when _scheme_family attribute missing
        - Duality: Unknown (validation skipped)

    See Also
    --------
    - NumericalScheme: User-facing enum for Safe Mode API
    - check_solver_duality(): Validation function using this enum
    """

    FDM = "fdm"  # Finite Difference Methods
    SL = "semi_lagrangian"  # Semi-Lagrangian
    FVM = "fvm"  # Finite Volume
    FEM = "fem"  # Finite Element Methods
    GFDM = "gfdm"  # Meshfree GFDM (strong-form, Type B)
    # Meshfree Galerkin / MLS (weak-form). Experimental (#3057).
    MESHLESS_GALERKIN = "meshless_galerkin"
    PINN = "pinn"  # Physics-Informed Neural Network; no solver of the library has it
    GENERIC = "generic"  # Unknown/custom solvers

    def __str__(self) -> str:
        """Human-readable string representation."""
        return self.value


def refuse_another_number_of_levels(solver: object, name: str, field: Any, Nt: int) -> None:
    """Refuse a trajectory whose first axis is not the problem's ``Nt + 1`` time levels: the one check of every array over
    time that a solver is handed. Marched at the problem's step, another number of levels is another horizon."""
    levels = np.shape(field)[0]
    if levels != Nt + 1:
        raise ValueError(
            f"{type(solver).__name__}: {name} has {levels} time levels, and this problem has Nt + 1 = {Nt + 1}: one at "
            "t = 0 and one at the end of each step."
        )


class BaseMFGSolver(ABC):
    """
    Abstract base class for all MFG solvers across paradigms.

    This class defines the common interface that all solvers must implement,
    regardless of their mathematical approach (numerical, optimization).
    """

    #: The BC a caller handed the solver, which outranks the problem's; a solver that takes one sets it.
    _boundary_conditions: BoundaryConditions | None = None

    def __init__(self, problem: MFGProblem, config: BaseConfig) -> None:
        """
        Initialize the solver with a problem and configuration.

        Args:
            problem: The MFG problem to solve
            config: Solver-specific configuration
        """
        refuse_what_this_route_does_not_read(problem, type(self))
        self.problem = problem
        self.config = config
        self._is_solved = False
        self._solution: Any | None = None

    @abstractmethod
    def solve(self) -> Any:  # Concrete solvers should override with specific return type
        """
        Solve the MFG problem.

        Returns:
            SolverResult object containing u(t,x), m(t,x) and metadata.
            It supports tuple unpacking.
        """

    @abstractmethod
    def validate_solution(self) -> dict[str, float]:
        """
        Validate the computed solution.

        Returns:
            Dictionary of validation metrics (Nash gap, mass conservation, etc.)
        """

    @property
    def is_solved(self) -> bool:
        """Check if the solver has computed a solution."""
        return self._is_solved

    @property
    def solution(self) -> Any:
        """Get the computed solution."""
        if not self._is_solved:
            raise RuntimeError("Solver has not been run. Call solve() first.")
        return self._solution

    def get_boundary_conditions(self) -> BoundaryConditions | None:
        """
        The BC this solver solves with: the one it was handed, else the problem's (`_lookup_boundary_conditions`).

        Returns:
            BoundaryConditions object; None only for a graph geometry that declares no node BCs.

        Raises:
            NotImplementedError: the resolved BC is one this solver cannot honour (`_validate_bc_support`). Checked
                here, at every read, and not only at construction: on a geometry that declares no BC, the problem's BC
                is the components' `boundary_conditions`, which can still be given after a solver is built,
                and a solver reading it live would otherwise solve one it never checked. A geometry a built problem
                holds cannot change its own BC.
        """
        bc = self._lookup_boundary_conditions()
        self._validate_bc_support(bc)
        return bc

    def _lookup_boundary_conditions(self) -> BoundaryConditions | None:
        """The BC a solver was handed (``_boundary_conditions``), else the problem's, from its one owner,
        `MFGProblem.get_boundary_conditions`. Without the support check of `get_boundary_conditions`."""
        # Deliberately NOT `self.boundary_conditions`. That attribute carries two meanings in the tree -- the BC a
        # caller handed the constructor, and a cache of the geometry's BC -- and honouring it here would make a
        # geometry-derived cache outrank a later geometry change. Solvers that accept an explicit BC store it under the
        # underscored name; see #1975 for why NO_FLUX and NEUMANN are not spellings of one condition on the FP side.
        bc = (
            self._boundary_conditions
            if self._boundary_conditions is not None
            else self.problem.get_boundary_conditions()
        )
        return bc  # None on a graph geometry with no node BCs: its documented answer

    #: Does this solver apply the *value* attached to a NEUMANN segment, or only its type? A solver that reads only the
    #: type sets this to False, and the gate below then refuses a nonzero value.
    honors_inhomogeneous_neumann: bool = True

    #: Why a solver that sets ``honors_inhomogeneous_neumann = False`` refuses a Neumann value; the gate below appends
    #: it, and a solver with a reason of its own overrides it. No FP solver reaches the gate with a NEUMANN value:
    #: BaseFPSolver reads a shared NEUMANN(0) as zero flux and refuses a shared NEUMANN(g != 0) and an explicit NEUMANN.
    _inhomogeneous_neumann_gap: str = "Use g = 0, or a solver that honours a Neumann value."

    #: Declared per solver. With `None` the gate below checks nothing.
    _SUPPORTED_BC_TYPES: frozenset | None = None

    @property
    def supported_bc_types(self) -> frozenset | None:
        """The `BoundaryCapable` protocol member: the solver's `_SUPPORTED_BC_TYPES`."""
        return self._SUPPORTED_BC_TYPES

    def _validate_bc_support(self, bc: Any) -> None:
        """Fail loud if ``bc`` requests a ``BCType`` this solver does not declare in ``supported_bc_types`` (the
        ``BoundaryCapable`` protocol).

        Without this gate an unsupported BC type is silently collapsed to the solver's default (usually Neumann /
        no-flux) and the solver returns a wrong answer with no error. No-op when the solver does not declare
        ``supported_bc_types``, when ``bc`` is ``None``, or when ``bc`` is not a ``BoundaryConditions`` (a graph
        geometry's node-BC config).
        """
        supported = getattr(self, "supported_bc_types", None)
        if supported is None or bc is None:
            return
        segments = getattr(bc, "segments", None)
        if segments is None:
            return  # not a BoundaryConditions object (a graph geometry's node-BC config)
        from mfgarchon.geometry.boundary import BCType
        from mfgarchon.geometry.boundary.types import segment_robin_coefficients

        requested = {seg.bc_type for seg in segments}
        default = getattr(bc, "default_bc", None)
        if default is not None:
            requested.add(default)
        if not self.honors_inhomogeneous_neumann:
            from mfgarchon.geometry.boundary.bc_utils import describe_inhomogeneous_bc_data

            # Declaring BCType.NEUMANN is not the same as honouring the value attached to it. A value that one half of
            # the pair applies and the other drops makes the coupled solve integrate a pair that is not adjoint, and it
            # can still converge, so the problem is refused. Whether the value is verifiably zero, over the segments and
            # the default, is `describe_inhomogeneous_bc_data`'s answer.
            ignored = describe_inhomogeneous_bc_data(bc, bc_types={BCType.NEUMANN})
            if ignored:
                timed = "<callable>" in ignored
                detail = (
                    "a time-dependent value cannot be checked for being identically zero here, "
                    "so it is refused rather than assumed homogeneous; pass 0.0 if it is"
                    if timed
                    else f"the value(s) {ignored} would not be honoured"
                )
                raise NotImplementedError(
                    f"{type(self).__name__} declares BCType.NEUMANN but honours only the "
                    f"homogeneous case: {detail} (Issue #1686). {self._inhomogeneous_neumann_gap}"
                )

        unsupported = requested - set(supported)
        if unsupported:
            raise NotImplementedError(
                f"{type(self).__name__} does not support boundary condition type(s) "
                f"{sorted(t.name for t in unsupported)} (supported: "
                f"{sorted(t.name for t in supported)}). Passing it would silently apply a different "
                f"default boundary condition and solve the wrong problem (Issue #1456). Use a solver "
                f"that supports it, or change the problem's boundary conditions."
            )
        for seg in segments:
            if seg.bc_type == BCType.ROBIN and segment_robin_coefficients(seg, where=type(self).__name__)[1] == 0:
                raise NotImplementedError(
                    f"{type(self).__name__}: the ROBIN condition {seg.name!r} has beta=0, so it says nothing of a slope or "
                    "a flux. A wall that holds a value is BCType.DIRICHLET."
                )


class InnerSolveRecord:
    """What a solver says of a time step whose solve stops short of its tolerance."""

    @property
    def on_inner_failure(self) -> str:
        """What this solver does when an inner solve stops without converging: "raise" (the default) or
        "record", see ``INNER_FAILURE_POLICIES``. A coupled solve sets "record" for its sweeps."""
        return getattr(self, "_on_inner_failure", "raise")

    @on_inner_failure.setter
    def on_inner_failure(self, policy: str) -> None:
        if policy not in INNER_FAILURE_POLICIES:
            raise ValueError(
                f"{type(self).__name__}: on_inner_failure is {policy!r}; it takes {list(INNER_FAILURE_POLICIES)} (#2644)."
            )
        self._on_inner_failure = policy

    def _begin_inner_solve_record(self) -> None:
        """Start the record of this solve's inner failures; a solver whose inner solve iterates calls it on entry."""
        self._inner_solve_failures: list[InnerSolveFailure] | None = []

    def inner_solve_failures(self) -> tuple[InnerSolveFailure, ...] | None:
        """The time steps of this solver's latest solve whose inner solve did not converge.

        ``None`` means nothing is recorded: this solver does not track its inner solves, or it has not solved yet. A
        coupling loop can certify nothing from it either way. An empty tuple means every step it solved converged.
        A solver whose inner solve iterates starts the record on entry (``_begin_inner_solve_record``), so that a
        coupled result built on steps that are not roots of their equation is not reported as converged.
        """
        record = getattr(self, "_inner_solve_failures", None)
        return None if record is None else tuple(record)


class BaseNumericalSolver(BaseMFGSolver):
    """Base class for numerical methods (FDM, FEM, spectral, etc.)."""

    # Subclasses should override with their discretization type
    discretization_type: str = "FDM"

    def __init__(self, problem: MFGProblem, config: BaseConfig) -> None:
        super().__init__(problem, config)
        self.convergence_history: list[float] = []

    def _detect_dimension(self) -> int:
        """
        Detect spatial dimension from geometry (unified interface).

        Returns
        -------
        int
            Problem dimension (1, 2, 3, ...)

        Raises
        ------
        ValueError
            If dimension cannot be determined from problem.
        """
        # Primary: geometry.dimension
        try:
            return self.problem.geometry.dimension
        except AttributeError:
            pass

        # Fallback: problem.dimension attribute
        try:
            return self.problem.dimension
        except AttributeError:
            pass

        raise ValueError(
            "Cannot determine problem dimension. "
            "Ensure problem has 'geometry' with 'dimension' attribute or 'dimension' property."
        )

    def _refuse_data_at_random_points(self, data: str, instead: str) -> None:
        """Refuse a standalone solve whose problem read ``data``, a function of the user's, at points that its domain drew
        at random and nobody kept (#2778): an array of a fitting length would be read as if it stood at this solver's
        points. An array of the user's own is taken as given."""
        from mfgarchon.utils.validation.functions import _draws_its_nodes

        problem = self.problem
        if _draws_its_nodes(problem.geometry) and callable(getattr(problem.components, data)):
            raise NotImplementedError(
                f"{type(self).__name__}.solve() takes {data} from the problem, which read it at "
                f"{problem.num_spatial_points} random points of its {type(problem.geometry).__name__}, and not at this "
                f"solver's points. Call {instead}."
            )

    @abstractmethod
    def discretize(self) -> None:
        """Set up the spatial and temporal discretization."""

    def apply_boundary_conditions(
        self,
        field: NDArray[np.floating],
        time: float | None = None,
    ) -> NDArray[np.floating]:
        """
        Apply boundary conditions to a field using unified dispatch.

        This method provides a standard way for numerical solvers to apply BCs.
        It delegates to the geometry/boundary/dispatch.py infrastructure.

        Args:
            field: Field array to apply BCs to (interior values)
            time: Time for time-dependent BCs (None, the default, reads a constant or g(x) value and refuses one that
            declares t)

        Returns:
            Field with BCs applied (may be padded for FDM methods)

        Note:
            Solvers can override this method for custom BC handling,
            but using the unified dispatch is recommended.
        """
        bc = self.get_boundary_conditions()
        if bc is None:
            return field  # No BCs to apply

        from mfgarchon.geometry.boundary.dispatch import apply_bc

        return apply_bc(
            geometry=self.problem.geometry,
            field=field,
            boundary_conditions=bc,
            time=time,
            discretization=self.discretization_type,
        )

    def get_convergence_info(self) -> dict[str, Any]:
        """Get convergence information."""
        return {
            "iterations": len(self.convergence_history),
            "final_error": self.convergence_history[-1] if self.convergence_history else None,
            "convergence_rate": self._estimate_convergence_rate(),
        }

    def _estimate_convergence_rate(self) -> float | None:
        """Estimate convergence rate from history."""
        if len(self.convergence_history) < 3:
            return None

        errors = self.convergence_history[-3:]
        if errors[-1] == 0 or errors[-2] == 0:
            return None

        return abs(errors[-1] / errors[-2])


class BaseOptimizationSolver(BaseMFGSolver):
    """Base class for optimization methods (variational, optimal transport, etc.)."""

    def __init__(self, problem: MFGProblem, config: BaseConfig) -> None:
        super().__init__(problem, config)
        self.objective_history: list[float] = []

    @abstractmethod
    def compute_objective(self, variables: Any) -> float:
        """Compute the objective function value."""

    @abstractmethod
    def compute_gradient(self, variables: Any) -> Any:
        """Compute the gradient of the objective function."""
