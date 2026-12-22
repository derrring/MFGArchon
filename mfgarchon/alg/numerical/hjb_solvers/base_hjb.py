from __future__ import annotations

import math
import numbers
from abc import abstractmethod
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sparse

from mfgarchon.alg.base_solver import BaseNumericalSolver, SchemeFamily
from mfgarchon.backends.compat import backend_aware_assign, backend_aware_copy, has_nan_or_inf, to_numpy
from mfgarchon.config.mfg_methods import NewtonConfig
from mfgarchon.core.hamiltonian import HEvalState, _population_rows, checked_control
from mfgarchon.types.callable_protocols import coordinate_tuple, evaluate_solver_source
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read, run_a_naming_read
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.core.mfg_problem import CouplingBinding
    from mfgarchon.geometry.boundary import BoundaryConditions, ConstraintProtocol

# BC-aware gradient computation (Issue #542 fix)
# Validated in: mfg-research/experiments/crowd_evacuation_2d/runners/exp14b_fdm_bc_fix_validation.py
# Issue #638: Import Robin BC ghost cell computation
# Issue #625: Migrated from tensor_calculus to operators/stencils (tensor_calculus deprecated v0.18.0)
from mfgarchon.geometry.boundary import pad_array_with_ghosts
from mfgarchon.geometry.boundary.applicator_fdm import dirichlet_wall_rows
from mfgarchon.geometry.boundary.conditions import bound_to, wrapped_axes
from mfgarchon.operators.stencils.finite_difference import (
    DEFAULT_NUMERICAL_HAMILTONIAN,
    NumericalHamiltonian,
    gradient_backward,
    gradient_central,
    gradient_forward,
    laplacian_with_bc,
    upwind_momentum,
    upwind_momentum_derivatives,
)
from mfgarchon.utils.pde_coefficients import (
    get_spatial_grid,
    resolve_volatility_override,
)

logger = get_logger(__name__)
if TYPE_CHECKING:
    from mfgarchon.backends.base_backend import BaseBackend
    from mfgarchon.config import BaseConfig
    from mfgarchon.core.mfg_problem import MFGProblem, SpatialMeasure

    # from mfgarchon.utils.aux_func import npart, ppart # Not needed here if problem provides jacobian parts

# Default Newton solver parameters shared across HJB solvers (Issue #966)
DEFAULT_NEWTON_MAX_ITERATIONS: int = 30
#: The inner stop's default rtol, stated once, as `NewtonConfig.tolerance`'s default (#1885).
DEFAULT_NEWTON_TOLERANCE: float = NewtonConfig.model_fields["tolerance"].default
#: kappa in the inner stop's arithmetic floor, kappa * eps * (||U^{n+1}|| + dt ||F_n(U^{n+1})||) / dt (#1885).
ARITHMETIC_FLOOR_FACTOR: float = 100.0


@dataclass(frozen=True)
class InnerSolveFailure:
    """A backward time step whose nonlinear solve returned something that is not a root (#1878).

    ``residual`` is the member's own measure of where its solve stopped, compared with ``tolerance``, and ``measure``
    names it: the members measure different quantities (a residual norm of the iterate returned, the size of the last
    step, a policy change, a fixed-point step's residual at the iterate it started from), so a reader compares
    ``residual`` with its own ``tolerance`` and never with another member's (#2644). ``steps`` is how many solver steps
    the returned iterate is from the start, and ``reason`` says why the solve stopped.
    """

    t_idx: int
    residual: float
    tolerance: float
    steps: int
    reason: str
    measure: str


#: What a solver does when an inner nonlinear solve stops without converging (#2644). "raise", the default, refuses
#: the iterate. "record" keeps it, appends the failure to the solver's record for a reader, and warns; a coupled
#: solve sets it on its HJB solvers for its sweeps and reads the record at its verdict (#1878). "fallback", which only
#: HJB-FDM takes, retries a failed nD Newton step with value iteration and records if that fails too; on HJB-FDM's other
#: inner solves, 1-D Newton and the nD fixed point, it records as "record" does.
INNER_FAILURE_POLICIES: tuple[str, ...] = ("raise", "record")


def checked_inner_budget(budget: object, name: str, solver: str, minimum: int = 1) -> int:
    """An inner iteration's budget, a number of steps: an integer (a ``numbers.Integral`` that is not a bool) of at
    least ``minimum``, or refused by name (#2644). A float was truncated or failed later without naming itself. A
    solver's minimum is 1: a budget of 0 takes no step, so it would hand the starting value back as the step's answer,
    or fail every step by construction. The module-level Newton step's is 0, where a budget of 0 measures and reports
    its starting iterate (#1878).
    """
    if isinstance(budget, (bool, np.bool_)) or not isinstance(budget, numbers.Integral):
        raise TypeError(
            f"{solver}: {name} is {budget!r}; an inner iteration's budget is a number of steps, and an integer is "
            "required (#2644)."
        )
    if budget < minimum:
        raise ValueError(
            f"{solver}: {name} is {budget!r}; an inner iteration needs a budget of at least {minimum} (#2644)."
        )
    return int(budget)


def checked_inner_tolerance(tolerance: object, name: str, solver: str) -> float:
    """An inner HJB solve's relative tolerance, the rtol of `hjb_step_threshold` (#1885): None takes
    ``DEFAULT_NEWTON_TOLERANCE``, and anything but a finite number greater than 0 is refused by name. NaN compared
    false with every bound, so a check of ``<= 0`` let it through.
    """
    if tolerance is None:
        return DEFAULT_NEWTON_TOLERANCE
    value = math.nan
    if isinstance(tolerance, numbers.Real) and not isinstance(tolerance, (bool, np.bool_)):
        value = float(tolerance)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(
            f"{solver}: {name} is {tolerance!r}; the inner stop's relative tolerance must be a finite number "
            "greater than 0 (#1885)."
        )
    return value


def report_inner_solve_failure(
    failure: InnerSolveFailure,
    *,
    policy: str,
    record: list[InnerSolveFailure] | None,
    solver: str,
    steps_unit: str = "step(s)",
) -> None:
    """An HJB inner nonlinear solve that stopped without a root, in the HJB's words, handed to the one owner,
    ``mfgarchon.utils.exceptions.report_inner_failure`` (#2644).

    Every HJB inner iteration that can exhaust its budget hands its failure here and says nothing itself, so the
    caller gets one answer in one channel: a ``ConvergenceError`` under "raise", or a record and one
    ``RuntimeWarning`` under "record". A ``logger.warning`` was the channel before, and no warning filter and no
    result could see it.
    """
    from mfgarchon.utils.exceptions import report_inner_failure

    if policy not in ("raise", "record", "fallback"):
        raise ValueError(
            f"{solver}: on_inner_failure is {policy!r}, not one of 'raise', 'record' or 'fallback' (#2644)."
        )
    message = (
        f"{solver} did not converge at t_idx={failure.t_idx}: {failure.reason} after {failure.steps} {steps_unit}, "
        f"residual {failure.residual:.3e} against a tolerance of {failure.tolerance:.3e} ({failure.measure}). The "
        "iterate for this time "
        "step is not a root of the discrete HJB (#2644)."
    )
    report_inner_failure(
        failure,
        message,
        solver=solver,
        steps=failure.steps,
        residual=failure.residual,
        # "fallback" has already retried when a failure reaches here, and records as "record" does.
        policy="raise" if policy == "raise" else "record",
        record=record,
        on_raise=" To keep the iterate, set on_inner_failure='record' and read inner_solve_failures().",
        on_record=" A coupled solve reads inner_solve_failures() and does not report convergence over it (#1878).",
        stacklevel=3,
    )


def _checked_step_policy(on_failure: str, failures: list[InnerSolveFailure] | None, where: str) -> None:
    """A module-level Newton entry's policy, refused at entry by name rather than when a step first fails: "raise", or
    "record" with a failures list to record into (#2644 review 3, M-5)."""
    if on_failure not in ("raise", "record"):
        raise ValueError(f"{where}: on_failure is {on_failure!r}; it takes 'raise' or 'record' (#2644).")
    if on_failure == "record" and failures is None:
        raise ValueError(
            f"{where}: on_failure='record' needs a failures list to record into; pass failures=[] (#2644)."
        )


def _one_sided_differences_1d(
    U_array: np.ndarray,
    Dx: float,
    bc: BoundaryConditions | None = None,
    *,
    time: float,
    periods: dict[int, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(backward, forward)`` differences of a 1D array, with the same ghost padding the gradient uses (#2313).

    Both are affine in ``U_array``, so the analytic Jacobian can extract their bands; the upwind momentum and its
    derivatives are then functions of these two arrays alone. ``periods`` is ``periodic_axes`` of the grid: a periodic
    axis wraps, and ``bc`` governs the faces of the others (#3125).
    """
    u_work = pad_array_with_ghosts(U_array, bc, ghost_depth=1, time=time, spacing=Dx, periods=periods)
    return gradient_backward(u_work, axis=0, h=Dx)[1:-1], gradient_forward(u_work, axis=0, h=Dx)[1:-1]


def _compute_gradient_array_1d(
    U_array: np.ndarray,
    Dx: float,
    bc: BoundaryConditions | None = None,
    upwind: bool = False,
    *,
    time: float,
    numerical_hamiltonian: NumericalHamiltonian = DEFAULT_NUMERICAL_HAMILTONIAN,
    periods: dict[int, float] | None = None,
) -> np.ndarray:
    """
    Compute gradient for entire 1D array using BC-aware computation.

    Uses operators/stencils with ghost cell padding from geometry/boundary.

    Args:
        U_array: Solution array of shape (Nx,)
        Dx: Spatial grid spacing
        bc: Boundary conditions of a face that is not periodic. None governs no face, so the axis must be periodic.
        upwind: If True, the upwind momentum of ``numerical_hamiltonian`` (#2313); otherwise the central gradient
        time: Current time for time-dependent BCs
        numerical_hamiltonian: ``"engquist_osher"`` (default) or ``"rouy_tourin"``; read only when ``upwind``
        periods: ``periodic_axes`` of the grid; a periodic axis wraps (#3125)

    Returns:
        Gradient array of shape (Nx,) with du/dx at each point

    Note:
        Issue #542 fix. Validated in:
        mfg-research/experiments/crowd_evacuation_2d/runners/exp14b_fdm_bc_fix_validation.py
        Achieves 23x error reduction (47.98% -> 2.06%) for Tower-on-Beach problem.

        Issue #625: Migrated from tensor_calculus to operators/stencils.
    """
    Nx = len(U_array)
    if Nx <= 1 or abs(Dx) < 1e-14:
        return np.zeros(Nx)

    # `Dx` is threaded so the buffer does not fall back to dx = 1.0, which applied an
    # inhomogeneous Neumann value as g/h rather than g (#1904).
    u_work = pad_array_with_ghosts(U_array, bc, ghost_depth=1, time=time, spacing=Dx, periods=periods)

    # Compute gradient with selected scheme
    if upwind:
        grad = upwind_momentum(
            gradient_backward(u_work, axis=0, h=Dx), gradient_forward(u_work, axis=0, h=Dx), numerical_hamiltonian
        )
    else:
        grad = gradient_central(u_work, axis=0, h=Dx)

    return grad[1:-1]


def _compute_laplacian_1d(
    U_array: np.ndarray,
    Dx: float,
    bc: BoundaryConditions | None = None,
    domain_bounds: np.ndarray | None = None,
    *,
    time: float,
    periods: dict[int, float] | None = None,
) -> np.ndarray:
    """
    Compute Laplacian for entire 1D array using BC-aware computation.

    Delegates to operators/stencils/finite_difference.laplacian_with_bc
    for unified ghost cell handling, matching the nD path (Issue #639).

    Args:
        U_array: Solution array of shape (Nx,)
        Dx: Spatial grid spacing
        bc: Boundary conditions of a face that is not periodic. None governs no face, so the axis must be periodic.
        domain_bounds: Unused (kept for backward compatibility)
        time: Current time for time-dependent BCs
        periods: ``periodic_axes`` of the grid; a periodic axis wraps (#3125)

    Returns:
        Laplacian array of shape (Nx,) with d^2u/dx^2 at each point
    """
    Nx = len(U_array)
    if Nx <= 1 or abs(Dx) < 1e-14:
        return np.zeros(Nx)

    # Delegate to unified stencil infrastructure (Issue #639)
    return laplacian_with_bc(U_array, [Dx], bc=bc, time=time, periods=periods)


def _get_bc_info_1d(
    bc: BoundaryConditions,
    side: str,
    time: float | None = None,
    geometry: Any = None,
) -> tuple:
    """
    Extract full BC info for a given side from BoundaryConditions (Issue #638).

    Returns (bc_type, value, alpha, beta) to support Robin BC:
        alpha*u + beta*du/dn = value

    For non-Robin BC, alpha=1.0, beta=0.0 (Dirichlet-like encoding).

    Args:
        bc: Boundary conditions object
        side: "left" or "right"
        time: Current time for time-dependent BCs
        geometry: The solver's grid, on which the owner decides a region or sdf_region placement

    Returns:
        Tuple (BCType, value, alpha, beta)
    """
    from mfgarchon.geometry.boundary.types import BCType, BoundaryFace, segment_robin_coefficients, segment_value

    # The face owner's segment (#2512 row B1), the one the residual's ghosts impose: its type, value and
    # (for ROBIN) coefficients come from that one segment. This read placed a `boundary=` segment ahead of
    # any other, whatever the priority, so the wall rows and the ghosts could impose different conditions
    # in one solve (#2624); and it gave a ROBIN default the coefficients (1, 0), which are a Dirichlet wall.
    target_face = BoundaryFace(0, "min" if side == "left" else "max")
    where = f"the 1-D HJB boundary read of face {target_face.to_string()}"
    seg = bc.segment_for_face(target_face, geometry)
    value = segment_value(seg, t=time, time_keyword="time", x=None, where=where)
    alpha, beta = segment_robin_coefficients(seg, where=where) if seg.bc_type == BCType.ROBIN else (1.0, 0.0)
    return seg.bc_type, value, alpha, beta


class BaseHJBSolver(BaseNumericalSolver):
    """Base class for Hamilton-Jacobi-Bellman equation solvers."""

    # Scheme family trait for duality validation (Issue #580)
    _scheme_family = SchemeFamily.GENERIC

    # --- Signature gate (#2020) ------------------------------------------------------------
    # An abstract method's signature is a DECLARATION, and Python does not enforce it: a subclass
    # may override with `(*args, **kwargs)` and nothing checks. That is the structural reason six
    # solvers silently discarded `source_term` for months -- `**kwargs` converts the loud TypeError
    # a narrower signature would have raised into silence, and a signature-keyed census then reads
    # the swallower as accepting the parameter.
    #
    # Scoped to the two parameters with an incident history rather than to every declared name:
    # `source_term` (#1424, #2020) and `volatility` (#1316, #1783). A blanket "must name every
    # declared parameter" rule is NOT satisfiable here -- the base declares `M_density` while
    # implementations use other names for it, so it would fail almost every solver in the tree and
    # would be a rename, not a gate.
    #
    # Fires at class-definition time, so an offending solver cannot be imported rather than failing
    # at some caller far away. A solver that cannot support a parameter still NAMES it and raises
    # inside -- that is what HJBWENOSolver does for multi-D `source_term`, and it is the honest
    # shape: refusal is a behaviour, not an absent signature.
    _GUARDED_PARAMETERS = ("source_term", "volatility")

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        import inspect as _inspect

        own = cls.__dict__.get("solve_hjb_system")
        if own is None:
            return
        params = _inspect.signature(own).parameters
        if not any(p.kind is _inspect.Parameter.VAR_KEYWORD for p in params.values()):
            # No **kwargs: an unnamed parameter raises TypeError at the call site, which is loud.
            return
        missing = [p for p in cls._GUARDED_PARAMETERS if p not in params]
        if missing:
            raise TypeError(
                f"{cls.__name__}.solve_hjb_system accepts **kwargs but does not name {missing}. "
                f"**kwargs would swallow {'them' if len(missing) > 1 else 'it'} silently -- no "
                f"error, no warning, and a solve that quietly ignores what the caller asked for "
                f"(#2020). Name the parameter and either honour it or raise NotImplementedError "
                f"inside; refusing is a behaviour, an absent signature is not."
            )

    #: The values ``on_inner_failure`` takes on this solver; HJB-FDM's nD Newton adds "fallback" (#2644).
    _inner_failure_policies: tuple[str, ...] = INNER_FAILURE_POLICIES

    @property
    def on_inner_failure(self) -> str:
        """What this solver does when an inner nonlinear solve stops without converging (#2644): "raise" (the
        default) or "record", see ``INNER_FAILURE_POLICIES``. A coupled solve sets "record" for its sweeps."""
        return getattr(self, "_on_inner_failure", "raise")

    @on_inner_failure.setter
    def on_inner_failure(self, policy: str) -> None:
        if policy not in self._inner_failure_policies:
            raise ValueError(
                f"{type(self).__name__}: on_inner_failure is {policy!r}; it takes {list(self._inner_failure_policies)} "
                "(#2644)."
            )
        self._on_inner_failure = policy

    def _begin_inner_solve_record(self) -> None:
        """Start the record of this solve's inner failures; a solver whose inner solve iterates calls it on entry."""
        self._inner_solve_failures: list[InnerSolveFailure] | None = []

    def _inner_solve_failed(self, failure: InnerSolveFailure) -> None:
        """Hand an inner solve that stopped without a root to the owner, under this solver's policy (#2644)."""
        report_inner_solve_failure(
            failure,
            policy=self.on_inner_failure,
            record=getattr(self, "_inner_solve_failures", None),
            solver=type(self).__name__,
        )

    def inner_solve_failures(self) -> tuple[InnerSolveFailure, ...] | None:
        """The time steps of the latest ``solve_hjb_system`` whose nonlinear solve did not converge (#1878).

        ``None`` means this solver does not track its inner solves, so a coupling loop can certify nothing
        from it either way: a solver whose solve has no inner iteration never starts a record. An empty tuple
        means every step it solved converged. A solver whose inner solve iterates starts the record on entry
        (``_begin_inner_solve_record``), so that a coupled result built on steps that are not roots of the
        discrete HJB is not reported as converged.
        """
        record = getattr(self, "_inner_solve_failures", None)
        return None if record is None else tuple(record)

    def coupling_binding(self) -> CouplingBinding | None:
        """``Model.coupling_cost`` bound on this solver's own points and weights, or None (#1642 stage 1b-2).

        None by default: the solver evaluates the solved problem's own binding, on its grid (`coupling_binding_for`).
        A solver that integrates on its own points and weights binds the cost of the problem it was built from there,
        as HJB-FEM P1 does on its dofs. It is read off a grid only: on a grid the solved problem's own binding is read,
        whatever this returns. The couplers built on ``BaseCouplingIterator``, ``MultiPopulationIterator`` and
        the standalone ``solve()`` hand it to ``compose_hjb_source``; off a grid, a declared cost with no binding of its
        own is refused there.
        """
        return None

    def terminal_binding(self) -> CouplingBinding | None:
        """``Model.terminal_coupling`` bound on this solver's own points and weights, or None (#1642, stage 1b's G
        line).

        None by default, as `coupling_binding` is, and read where it is: off a grid, by the couplers that hand
        `coupling_binding` to ``compose_hjb_source``, which hand this to ``problem.terminal_value``.
        """
        return None

    def __init__(self, problem: MFGProblem, config: BaseConfig | None = None) -> None:
        # Maintain backward compatibility - if no config provided, create a minimal one
        if config is None:
            config = type("MinimalConfig", (), {})()

        super().__init__(problem, config)
        self.hjb_method_name = "BaseHJB"

        # Validate solver compatibility if problem supports it (Phase 3.1.5)
        self._validate_problem_compatibility()

    def _validate_problem_compatibility(self) -> None:
        """
        Validate that this solver is compatible with the problem.

        This method checks if the problem has solver compatibility detection
        (Phase 3.1 unified interface) and validates compatibility if available.
        For older problems without this feature, validation is skipped.
        """
        # Issue #543 Phase 2: Replace hasattr with try/except
        try:
            # Get solver type identifier from subclass
            solver_type = self._get_solver_type_id()
            if solver_type is not None:
                self.problem.validate_solver_type(solver_type)
        except AttributeError:
            # Backward compatibility: problem doesn't have validate_solver_type
            return
        except ValueError as e:
            # Re-raise with solver class information
            raise ValueError(f"Cannot use {self.__class__.__name__} with this problem.\n\n{e!s}") from e

    def _get_solver_type_id(self) -> str | None:
        """
        Get solver type identifier for compatibility checking.

        Subclasses should override this to return their type identifier.
        Returns None if solver type cannot be determined (skips validation).
        """
        # Map class names to solver type IDs
        class_name = self.__class__.__name__
        type_mapping = {
            "HJBFDMSolver": "fdm",
            "HJBSemiLagrangianSolver": "semi_lagrangian",
            "HJBWENOSolver": "semi_lagrangian",  # WENO is a semi-Lagrangian variant
            "HJBGFDMSolver": "gfdm",
            "HJBNetworkSolver": "network_solver",
            "HJBDGMSolver": "dgm",
            "HJBPINNSolver": "pinn",
        }
        return type_mapping.get(class_name)

    # === Hamiltonian single source of truth (Issue #1071) ===

    def _hamiltonian_control_cost(self):
        """Control-cost component of the problem's Hamiltonian -- the #1071 single source.

        The Hamiltonian class (``problem.hamiltonian_class``) is the canonical source of
        the control-cost weight ``lambda`` and the optimal control ``alpha* = -dH/dp``.
        This returns its ``ControlCostBase`` component, which exposes ``.lambda_``,
        ``.optimal_control(p)``, ``.dp(p)`` and ``.evaluate(p)``.

        Fail loud when the problem carries no Hamiltonian class (or a Hamiltonian without a
        control-cost component): there is then no canonical control cost to read, and a
        solver must not silently fall back to a scalar placeholder (Issue #1071, the root
        of the #1247 Howard lambda desync).
        """
        H_class = getattr(self.problem, "hamiltonian_class", None)
        if H_class is None:
            raise ValueError(
                f"{type(self).__name__}: problem.hamiltonian_class is None; cannot derive the "
                "control-cost lambda / optimal control from the Hamiltonian single source "
                "(Issue #1071)."
            )
        control_cost = getattr(H_class, "control_cost", None)
        if control_cost is None:
            raise ValueError(
                f"{type(self).__name__}: the Hamiltonian {type(H_class).__name__} exposes no "
                "control_cost component; cannot derive lambda / optimal control (Issue #1071)."
            )
        return control_cost

    def _control_cost_lambda(self) -> float:
        """Control-cost weight ``lambda`` from the Hamiltonian single source (Issue #1071), for a Hamiltonian as the
        library ships it (#2901).

        The cost's ``lambda_`` stands for the control's scale only where the cost is known to be the Hamiltonian's:
        a ``SeparableHamiltonian`` or ``QuadraticMFGHamiltonian`` and a ``QuadraticControlCost`` exactly as the library
        ships them, which ``why_the_drift_is_not_the_control_costs`` decides (#2914). Any other Hamiltonian is refused,
        since its own methods may describe another one, and the cost's answer would then be returned with no error
        (#2901). A problem always carries a Hamiltonian (#670), and holds no control cost of its own (#2977).
        """
        from mfgarchon.utils.pde_coefficients import why_the_drift_is_not_the_control_costs

        control_cost = self._hamiltonian_control_cost()
        hamiltonian = self.problem.hamiltonian_class
        why = why_the_drift_is_not_the_control_costs(hamiltonian)
        if why is not None:
            raise NotImplementedError(
                f"{type(self).__name__} reads the control cost's lambda_ as the control's scale, which is known to be "
                f"the Hamiltonian's only for a SeparableHamiltonian or QuadraticMFGHamiltonian and a "
                f"QuadraticControlCost as the library ships them, and this problem's {type(hamiltonian).__name__} is "
                f"not ({why}), on a {getattr(self.problem, 'dimension', '?')}-D problem (#2901, #2914)."
            )
        lambda_val = float(control_cost.lambda_)
        if lambda_val <= 0:
            raise ValueError(
                f"Control cost lambda must be positive, got {lambda_val} from "
                f"{type(hamiltonian).__name__}.control_cost (Issue #1071)."
            )
        return lambda_val

    # Implementation of BaseMFGSolver abstract methods
    def solve(self) -> np.ndarray:
        """
        Solve standalone HJB equation (single-agent optimal control).

        This method solves the HJB equation in standalone mode, against a frozen density: it passes the uniform
        density ``m = 1 / |Omega|`` at every time. That has no population effect only where the coupling vanishes
        there; otherwise H is evaluated at that constant density, and a terminal coupling's derivative is added to
        u(T) at it. It is suitable for:
        - Single-agent optimal control problems
        - HJB solver comparison and benchmarking
        - Algorithm testing and validation

        For Mean Field Games with population coupling, use through MFG fixed-point
        solver which calls solve_hjb_system() with density from Fokker-Planck equation.

        Returns:
            np.ndarray: Value function U(t,x) of shape (Nt+1, Nx+1) for 1D problems
                       or (Nt+1, *spatial_shape) for nD problems.

        Raises:
            NotImplementedError: The problem declares an HJB source (`hjb_source_fields`: ``source_term_hjb``,
                ``nonlocal_operator``, a ``coupling_cost``), which this entry has no route for; the message names the
                routes that do (#2666). A coupling cost this solver does not bind is refused for that instead (#1642).

        Example:
            >>> from mfgarchon.core.mfg_problem import MFGProblem
            >>> from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
            >>> from mfgarchon.geometry import TensorProductGrid
            >>> grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[101])
            >>> problem = MFGProblem(geometry=grid, Nt=50, T=1.0)
            >>> solver = HJBFDMSolver(problem)
            >>> U = solver.solve()  # Standalone HJB solution
            >>> print(U.shape)  # (51, 101)
        """
        # Create the uniform density the standalone mode freezes (see the docstring: not the absence of coupling)
        # Using geometry-first API (works for any dimension)
        Nt_points = self.problem.Nt + 1  # Time points (Nt intervals + 1)

        # Get spatial info from geometry
        spatial_shape = self.problem.geometry.get_grid_shape()  # tuple of Nx_points per dim
        bounds = self.problem.geometry.get_bounds()

        # Compute domain volume for normalization
        volume = 1.0
        for dim in range(len(spatial_shape)):
            volume *= bounds[1][dim] - bounds[0][dim]

        # Create uniform density: shape (Nt_points, *spatial_shape)
        full_shape = (Nt_points, *spatial_shape)
        m_uniform = np.ones(full_shape) / volume

        # u(T) at the frozen density's m(T): a terminal coupling adds its derivative there (#1642)
        U_terminal = self.problem.terminal_value(
            m_uniform[-1], binding=self.terminal_binding(), reader=f"{type(self).__name__}.solve"
        )

        # Initial guess for nonlinear solver: repeat terminal condition across time
        U_prev_picard = np.tile(U_terminal, (Nt_points,) + (1,) * len(spatial_shape))

        # Issue #2666: this entry passes no source, so a problem that declares one was solved without it and
        # nothing said so. The predicate is the composition owner's own -- whatever it would compose is refused --
        # rather than a restated list of fields. Refused rather than composed: the coupled loops recompose the
        # source from the iterates every sweep, and a nonlocal term bound here would read the initial guess.
        from mfgarchon.alg.numerical.coupling.source_composition import compose_hjb_source, hjb_source_fields

        if (
            compose_hjb_source(
                self.problem,
                m_uniform,
                U_prev_picard,
                binding=self.coupling_binding(),
                reader=f"{type(self).__name__}.solve()",
            )
            is not None
        ):
            # Named for the message only; the predicate above decides, so a field the owner learns to compose
            # is refused even before it is named here.
            named = hjb_source_fields(self.problem)
            raise NotImplementedError(
                f"{type(self).__name__}.solve() has no route for the problem's HJB source "
                f"({', '.join(named) or 'composed by compose_hjb_source'}): it passes no source to solve_hjb_system, "
                "so it would return the value function of a problem without it (#2666). Solve the coupled MFG "
                "instead -- problem.solve(), "
                "or a coupling iterator such as FixedPointIterator, which composes the source from its iterates "
                "every sweep -- or pass the source yourself: solver.solve_hjb_system(M, U_terminal, U_guess, "
                "source_term=compose_hjb_source(problem, M, U_guess, binding=solver.coupling_binding())), with "
                "compose_hjb_source from mfgarchon.alg.numerical.coupling.source_composition. That binds the M and "
                "U_guess you pass, so a nonlocal term reads U_guess, not the solution."
            )

        # Solve using the specific solver's implementation
        return self.solve_hjb_system(m_uniform, U_terminal, U_prev_picard)

    def validate_solution(self) -> dict[str, float]:
        """Validate the HJB solution."""
        # Basic validation - can be extended by specific solvers
        return {
            "hjb_residual": 0.0,  # Placeholder
            "boundary_error": 0.0,  # Placeholder
            "terminal_condition_error": 0.0,  # Placeholder
        }

    def discretize(self) -> None:
        """Set up spatial and temporal discretization for HJB equation."""
        # Most HJB solvers will discretize based on the problem geometry
        # This is a placeholder that can be overridden

    @abstractmethod
    def solve_hjb_system(
        self,
        M_density: np.ndarray,
        U_terminal: np.ndarray,
        U_coupling_prev: np.ndarray,
        volatility: float | np.ndarray | None = None,
        source_term: Callable | None = None,
        volatility_kind: str | None = None,
    ) -> np.ndarray:
        """
        Solve the HJB system given density evolution and boundary conditions.

        This is the main method that specific HJB solvers must implement.

        The HJB equation is:
            -∂u/∂t + H(∇u, x, t, m) - S(t, x) = 0

        where S is an optional source term (default: 0), and H includes the
        diffusion term -(σ²/2)Δu internally.

        The source_term enables:
        - Non-local operators: J[v] for jump-diffusion MFG
        - Regime-switching cross-terms: λ_{kj}(v^k - v^j)
        - Penalty for variational inequalities: (1/ε)max(0, Ψ-v)
        - Common Noise Lions derivative correction (Layer 2)

        Args:
            M_density: Density field m(t,x) from Fokker-Planck equation
                                        For MFG: from previous Picard iteration
                                        For standalone: uniform density
            U_terminal: Terminal condition u(T,x) at final time
            U_coupling_prev: Value function from previous Picard iteration
                               For MFG: actual previous iterate U^{k-1}
                               For standalone: initial guess (zeros, terminal condition, etc.)
            volatility: Volatility override -- the SDE volatility σ or Σ, not the diffusion
                        (optional): None uses problem.volatility with the problem's kind; a
                        float is a constant isotropic σ; an array needs volatility_kind;
                        a callable σ(t, x, m) is read per point.
            volatility_kind: "field" (one σ per point) or "tensor" (a (d, k) noise matrix)
                             for an array override (#2378 part 2a, #2375 ruling 6).
            source_term: Optional source/sink term S(t, x) in the HJB equation.
                         Read by the names it declares, of t and x, with x a coordinate tuple; it
                         returns one value per point, of shape (N,) or the grid's, or a constant.
                         Subtracted from H in the residual: F(u) = (u-u_next)/dt + H - S = 0.
                         Default: None (classical MFG, no source term).

        Returns:
            np.ndarray: Value function U(t,x) solution

        Note:
            For MFG consistency, the same volatility should be used in both
            HJB and FP solvers. The coupling solver handles this synchronization.
        """


def _calculate_derivatives(
    U_array: np.ndarray,
    i: int,
    Dx: float,
    Nx: int,
    upwind: bool = False,
    precomputed_gradient: np.ndarray | None = None,
    numerical_hamiltonian: NumericalHamiltonian = DEFAULT_NUMERICAL_HAMILTONIAN,
) -> dict[tuple[int], float]:
    """
    Calculate derivatives using standard tuple multi-index notation.

    This function computes 1D derivatives and returns them in tuple notation:
    - derivs[(0,)] = u (function value)
    - derivs[(1,)] = ∂u/∂x (first derivative)

    Supports both central difference (default) and upwind discretization:
    - Central: p = (p_forward + p_backward) / 2 (second-order accurate)
    - Upwind: the numerical Hamiltonian's momentum, from `upwind_momentum` (#2313)

    Args:
        U_array: Solution array
        i: Spatial index
        Dx: Spatial grid spacing
        Nx: Number of spatial points
        upwind: If True, the upwind momentum of ``numerical_hamiltonian`` (#2313)
        precomputed_gradient: Optional precomputed gradient array from _compute_gradient_array_1d.
                              If provided, uses this instead of local computation.
                              This enables BC-aware gradients (Issue #542 fix).
        numerical_hamiltonian: Which preset's upwind momentum to take when ``upwind`` and no precomputed gradient
                              is given: ``"engquist_osher"`` (default) or ``"rouy_tourin"`` (#2313).

    Returns:
        Dictionary with tuple keys: {(0,): u, (1,): p}

    See:
        - docs/gradient_notation_standard.md
        - mfgarchon.core.DerivativeTensors for modern derivative representation
    """
    # Backend compatibility - tensor to scalar conversion (Issue #543 acceptable)
    # PyTorch tensors have .item() method, NumPy arrays don't
    # hasattr checks throughout this function are for external library compatibility
    if hasattr(U_array[i], "item"):
        u_i = U_array[i].item()
    else:
        u_i = float(U_array[i])

    # Handle edge cases
    if Nx == 1:
        return {(0,): u_i, (1,): 0.0}

    if abs(Dx) < 1e-14:
        return {(0,): u_i, (1,): np.nan}

    # Use precomputed gradient if available (Issue #542 fix for BC-aware computation)
    if precomputed_gradient is not None:
        p_value = float(precomputed_gradient[i])
        if np.isnan(p_value) or np.isinf(p_value):
            return {(0,): u_i, (1,): np.nan}
        return {(0,): u_i, (1,): p_value}

    # Legacy path: compute derivatives locally with periodic BC (% Nx indexing)
    # Extract neighbor values
    # Backend compatibility - tensor to scalar conversion (Issue #543 acceptable)
    if hasattr(U_array[(i + 1) % Nx], "item"):
        u_ip1 = U_array[(i + 1) % Nx].item()
    else:
        u_ip1 = float(U_array[(i + 1) % Nx])

    if hasattr(U_array[(i - 1 + Nx) % Nx], "item"):  # Issue #543 acceptable
        u_im1 = U_array[(i - 1 + Nx) % Nx].item()
    else:
        u_im1 = float(U_array[(i - 1 + Nx) % Nx])

    # Check for NaN/Inf in values
    if np.isinf(u_i) or np.isinf(u_ip1) or np.isinf(u_im1) or np.isnan(u_i) or np.isnan(u_ip1) or np.isnan(u_im1):
        return {(0,): u_i, (1,): np.nan}

    # Compute forward and backward differences
    p_forward = (u_ip1 - u_i) / Dx
    p_backward = (u_i - u_im1) / Dx

    # Check for NaN/Inf in derivatives
    if np.isinf(p_forward) or np.isnan(p_forward):
        p_forward = np.nan
    if np.isinf(p_backward) or np.isnan(p_backward):
        p_backward = np.nan

    # Choose discretization based on upwind flag
    if np.isnan(p_forward) or np.isnan(p_backward):
        p_value = np.nan
    elif upwind:
        # The same rule as the array path, from its one owner (#2308, #2313): this branch restated it as an
        # `if` on sign(central), which a search for the array form could not see.
        p_value = float(upwind_momentum(np.array([p_backward]), np.array([p_forward]), numerical_hamiltonian)[0])
    else:
        # Central difference (default, second-order accurate)
        p_value = (p_forward + p_backward) / 2.0

    return {(0,): u_i, (1,): p_value}


def _volatility_at_n(problem: Any, volatility_at_n: float | np.ndarray | None) -> float | np.ndarray:
    """The volatility an HJB assembly uses at t_n: ``volatility_at_n``, or the problem's own.

    A scalar or per-point array is used as is. A callable problem volatility needs a time and a
    density to evaluate, which only the per-timestep driver has, so it is refused here rather than
    replaced by a collapsed scalar (#2376).
    """
    sigma = problem.volatility if volatility_at_n is None else volatility_at_n
    if callable(sigma):
        raise NotImplementedError(
            "The HJB assembly needs the volatility evaluated at t_n (volatility_at_n); the problem's "
            "volatility is a callable, which the per-timestep driver evaluates and passes in (#2376)."
        )
    return sigma


def compute_hjb_residual(
    U_n_current_newton_iterate: np.ndarray,  # U_kp1_n in notebook's getFnU_withM
    U_n_plus_1_from_hjb_step: np.ndarray,  # U_kp1_np1 in notebook
    M_density_at_n_plus_1: np.ndarray,  # M_k_np1 in notebook
    problem: MFGProblem,
    t_idx_n: int,  # Time index for U_n
    backend=None,  # Backend for MPS/CUDA support
    volatility_at_n: float | np.ndarray | None = None,  # SDE volatility at t_n (not D = sigma^2/2)
    use_upwind: bool = True,  # Use the upwind momentum (True) or central (False)
    bc: BoundaryConditions | None = None,  # Boundary conditions (Issue #542 fix)
    domain_bounds: np.ndarray | None = None,  # Domain bounds for BC
    current_time: float = 0.0,  # Current time for time-dependent BCs
    bc_values: dict[str, float] | None = None,  # Issue #574: Per-boundary BC values
    source_term: np.ndarray | None = None,  # MMS verification: pre-evaluated S(t, x)
    source_callable: Callable | None = None,  # #2975: what source_term was evaluated from, to name a non-finite part
    cross_density_at_n: np.ndarray | None = None,  # Issue #1071: stacked (K*Nx,) cross-density at this timestep
    numerical_hamiltonian: NumericalHamiltonian = DEFAULT_NUMERICAL_HAMILTONIAN,  # Issue #2313
    name_a_non_finite_term: bool = False,  # #2975: a failed step's start state, where a non-finite read is named
) -> np.ndarray:
    Nx = problem.geometry.get_grid_shape()[0]
    dx = problem.geometry.get_grid_spacing()[0]
    dt = problem.dt
    bc = bound_to(bc, problem.geometry)  # no copy inside a Newton step, which hands a bound BC
    periods = wrapped_axes(bc, problem.geometry)

    # The volatility at t_n; None is the problem's own. NumPy broadcasts a scalar automatically.
    sigma = _volatility_at_n(problem, volatility_at_n)

    if backend is not None:
        Phi_U = backend.zeros((Nx,))
    else:
        Phi_U = np.zeros(Nx)

    if has_nan_or_inf(U_n_current_newton_iterate, backend):
        if backend is not None:
            return backend.full((Nx,), float("nan"))
        return np.full(Nx, np.nan)

    # Time derivative: (U_n_current - U_{n+1})/dt
    # Notebook FnU[i] += -(Ukp1_np1[i] - Ukp1_n[i])/dt;  (U_n - U_{n+1})/dt
    if abs(dt) < 1e-14:
        if not np.allclose(U_n_current_newton_iterate, U_n_plus_1_from_hjb_step, rtol=1e-9, atol=1e-9):
            pass
    else:
        time_deriv_term = (U_n_current_newton_iterate - U_n_plus_1_from_hjb_step) / dt
        if has_nan_or_inf(time_deriv_term, backend):
            if backend is not None:
                return backend.full((Nx,), float("nan"))
            Phi_U[:] = np.nan
            return Phi_U
        Phi_U += time_deriv_term

    # Diffusion term: -(sigma^2/2) * (U_n_current)_xx
    # Notebook FnU[i] += - ((sigma**2)/2.) * (Ukp1_n[i+1]-2*Ukp1_n[i]+Ukp1_n[i-1])/(dx**2)
    if abs(dx) > 1e-14 and Nx > 1:
        # Backend compatibility - PyTorch .roll() vs NumPy BC-aware Laplacian (Issue #543 acceptable)
        if backend is not None and hasattr(U_n_current_newton_iterate, "roll"):
            # PyTorch tensors have .roll() method (no BC support for GPU yet)
            U_xx = (
                U_n_current_newton_iterate.roll(-1)
                - 2 * U_n_current_newton_iterate
                + U_n_current_newton_iterate.roll(1)
            ) / dx**2
        else:
            # NumPy: use BC-aware Laplacian (Issue #542 fix)
            U_xx = _compute_laplacian_1d(
                U_n_current_newton_iterate,
                dx,
                bc=bc,
                domain_bounds=domain_bounds,
                time=current_time,
                periods=periods,
            )
        if has_nan_or_inf(U_xx, backend):
            if backend is not None:
                return backend.full((Nx,), float("nan"))
            Phi_U[:] = np.nan
            return Phi_U

        # Apply diffusion term (NumPy broadcasts scalar automatically)
        # Works for both constant σ (scalar) and σ(x,t) (array)
        Phi_U += -diffusion_from_volatility(sigma, kind="field") * U_xx

    # Precompute BC-aware gradient for entire array (Issue #542 fix).
    # This avoids the per-point %Nx periodic fallback that ignores the actual BC.
    #
    # Issue #1384: the original gate `backend is None` left the DEFAULT single-population
    # NumPy path on the periodic %Nx gradient regardless of BC, because hjb_fdm.py sets
    # effective_backend=NumPyBackend (≠ None) for single-population solves. The diffusion
    # term was already BC-aware for this path via the non-torch Laplacian gate (above);
    # the gradient was not. Mirror that gate: use the BC-aware gradient for any non-torch
    # (NumPy-like) array, not only backend is None. The batch Hamiltonian path below keeps
    # its `backend is None` gate; the per-point loop, now fed the BC-aware gradient, serves a
    # NumPy single-population solve only with analytic_jacobian=False since #1884. Interior momenta are unchanged to ≤1 ULP; only the two
    # boundary points move, and only for non-periodic BC (periodic ≤1 ULP everywhere).
    # Validated in: scripts/validation/hjb_1d_bc_gradient.py
    precomputed_grad = None
    _grad_uses_torch_roll = backend is not None and hasattr(U_n_current_newton_iterate, "roll")
    if not _grad_uses_torch_roll:
        precomputed_grad = _compute_gradient_array_1d(
            U_n_current_newton_iterate,
            dx,
            bc=bc,
            upwind=use_upwind,
            time=current_time,
            numerical_hamiltonian=numerical_hamiltonian,
            periods=periods,
        )

    # For m-coupling term, original notebook passed gradUkn, gradUknim1 (from prev Picard iter)
    # but mdmH_withM itself didn't use them. We'll pass an empty dict for now.
    U_n_derivatives_for_m_coupling: dict[str, Any] = {}  # Not used by MFGProblem's term

    # Issue #789: Batch Hamiltonian path — single H_class() call replaces per-point loop
    # Conditions: precomputed_grad available (BC-aware), no backend (NumPy), H_class exists
    # Issue #1071: the multi-population cross-density (cross_density_at_n) is honored only on this
    # batch path; the per-point fallback below calls problem.H() (the uncoupled Hamiltonian),
    # which would silently drop the cross-density coupling — so fail loud rather than decouple.
    H_class = problem.hamiltonian_class
    if cross_density_at_n is not None and not (precomputed_grad is not None and backend is None):
        raise NotImplementedError(
            "Multi-population cross-coupling requires the batch Hamiltonian path "
            "(precomputed_grad available, backend=None); the per-point problem.H() fallback "
            "cannot honor the cross-density coupling and would silently decouple (Issue #1071)."
        )
    if precomputed_grad is not None and backend is None and H_class is not None:
        # Build batch arrays
        x_grid = problem.geometry.get_spatial_grid()  # (Nx, 1)
        # The population's own density is m, in a multi-population solve too (#2335). The stacked cross-density the
        # backward loop indexed to this timestep (integer n_idx_hjb, #1071) goes beside it as cross_density, one row per
        # population, which only a density term that declares that slot reads; with no stack, a term reads the own row.
        # HEvalState stays physics-only: no dt on the state, and no reverse-engineered round(t/dt).
        m_grid = np.asarray(M_density_at_n_plus_1, dtype=float)  # (Nx,)
        cross_grid = (
            None
            if cross_density_at_n is None
            else _population_rows(cross_density_at_n, m_grid.size, "compute_hjb_residual")
        )
        p_grid = precomputed_grad.reshape(-1, 1)  # (Nx, 1)

        # Single batch call — eliminates per-point problem.H() overhead.
        # Issue #1071: consume the single-source residual primitive (H only); the
        # Jacobian below independently calls evaluate_dp (∂H/∂p only), so the
        # residual never computes the drift gradient.
        H_values = H_class.evaluate_H(
            HEvalState(x=x_grid, p=p_grid, m=m_grid, t=current_time, cross_density=cross_grid)
        ).ravel()

        # Mask: propagate NaN from existing Phi_U or from NaN gradients
        nan_mask = np.isnan(Phi_U) | np.isnan(precomputed_grad) | ~np.isfinite(H_values)
        Phi_U[~nan_mask] += H_values[~nan_mask]
        Phi_U[nan_mask & ~np.isnan(Phi_U)] = np.nan  # New NaN from grad/H

        # Subtract source term (MMS verification): F(u) = ... - S = 0
        if source_term is not None:
            Phi_U -= source_term

        residual = _impose_dirichlet_rows(Phi_U, U_n_current_newton_iterate, bc, current_time, problem.geometry)
        if name_a_non_finite_term:
            _refuse_a_non_finite_hjb_term(
                residual,
                problem,
                current_time,
                x_grid,
                p_grid,
                m_grid,
                H_values,
                source_term,
                source_callable,
                cross_grid,
                volatility=sigma,
            )
        return residual

    # Fallback: per-point loop for backend != None or missing precomputed_grad
    H_point = np.full(Nx, np.nan)  # each point's H and p, so a non-finite term can be named (#2975)
    p_point = np.full(Nx, np.nan)
    for i in range(Nx):
        # Backend compatibility - tensor to scalar conversion (Issue #543 acceptable)
        phi_val = Phi_U[i].item() if hasattr(Phi_U[i], "item") else float(Phi_U[i])
        if np.isnan(phi_val):
            continue

        derivs = _calculate_derivatives(
            U_n_current_newton_iterate,
            i,
            dx,
            Nx,
            upwind=use_upwind,
            precomputed_gradient=precomputed_grad,
            numerical_hamiltonian=numerical_hamiltonian,
        )

        if np.any(np.isnan(list(derivs.values()))):
            Phi_U[i] = float("nan")
            continue
        p_point[i] = float(derivs[(1,)])

        # Backend compatibility - tensor to scalar conversion (Issue #543 acceptable)
        m_val = (
            M_density_at_n_plus_1[i].item()
            if hasattr(M_density_at_n_plus_1[i], "item")
            else float(M_density_at_n_plus_1[i])
        )
        hamiltonian_val = problem.H(x_idx=i, m_at_x=m_val, derivs=derivs, t_idx=t_idx_n)
        H_point[i] = hamiltonian_val
        if np.isnan(hamiltonian_val) or np.isinf(hamiltonian_val):
            Phi_U[i] = float("nan")
            continue
        else:
            Phi_U[i] += hamiltonian_val

        # m-coupling term (Issue #673: always None, kept for API compatibility)
        m_coupling_term = problem.get_hjb_residual_m_coupling_term(
            M_density_at_n_plus_1, U_n_derivatives_for_m_coupling, i, t_idx_n
        )
        if m_coupling_term is not None:
            if np.isnan(m_coupling_term) or np.isinf(m_coupling_term):
                Phi_U[i] = float("nan")
                continue
            Phi_U[i] += m_coupling_term

    # Subtract source term (MMS verification): F(u) = ... - S = 0
    if source_term is not None:
        Phi_U -= source_term

    residual = _impose_dirichlet_rows(Phi_U, U_n_current_newton_iterate, bc, current_time, problem.geometry)
    if name_a_non_finite_term:
        # The per-point path is the one `HJBFDMSolver(analytic_jacobian=False)` takes on NumPyBackend; its arrays are
        # named as numpy reads them (#2975).
        _refuse_a_non_finite_hjb_term(
            to_numpy(residual, backend),
            problem,
            current_time,
            problem.geometry.get_spatial_grid(),
            p_point,
            np.asarray(to_numpy(M_density_at_n_plus_1, backend), dtype=float),
            H_point,
            None if source_term is None else to_numpy(source_term, backend),
            source_callable,
            volatility=sigma,
        )
    return residual


def _refuse_a_non_finite_hjb_term(
    residual: np.ndarray,
    problem: MFGProblem,
    current_time: float,
    x_grid: np.ndarray | list[np.ndarray],
    p_grid: np.ndarray,
    m_grid: np.ndarray,
    H_values: np.ndarray | None,
    source_values: np.ndarray | None,
    source_callable: Callable | None,
    cross_rows: np.ndarray | None = None,
    solver: str = "HJBFDMSolver's Newton step",
    volatility: Any = None,
) -> None:
    """The HJB-FDM residual's naming of a non-finite read (#2975), run on a step that failed, at its start state.

    A row the residual keeps, its Dirichlet rows imposed, that is non-finite at the start state comes from a value the
    step read there. The first such value is named, in the order the residual assembles them, each re-read as the
    residual reads it:

    - the volatility of the diffusion term, a number or one per row;
    - the terms of H that read x alone: the wall (`wall_values`), then each potential H holds (`_hamiltonian_terms_at`);
    - the density handed to the step, and the population rows beside it, where they entered H's value
      (`_a_handed_density_that_entered`): a density H does not read at that row is discarded there, and not named;
    - the density terms H holds (`_hamiltonian_density_terms_at`), then H's value itself, which is what an own
      ``__call__`` gives;
    - the source, by its part when it is the problem's composed source (`ComposedHJBSource.parts`), else as
      ``source_term``.

    The first value non-finite at a row the residual keeps is named at the first such row, with its (t, x, p, m). A part
    that returns one number holds at every row. A row non-finite with every read finite is left to the Newton step's
    policy (#2644). Each read is run through `run_a_naming_read`, one at a time: one that fails with a computation's
    error is not named, and the order goes on (#2981's review 4).
    """
    bad = np.flatnonzero(~np.isfinite(np.asarray(residual, dtype=float)))
    if bad.size == 0:
        return
    from mfgarchon.alg.numerical.coupling.source_composition import ComposedHJBSource

    n = np.shape(residual)[0]
    points = _grid_points(x_grid, n)
    momenta = np.asarray(p_grid, dtype=float).reshape(n, -1)
    densities = np.asarray(m_grid, dtype=float).ravel()

    def at_rows(read: Callable[[], Any]) -> np.ndarray:
        return _per_row(read(), bad.size)

    def at_bad_rows(value: Any) -> np.ndarray:
        return _per_row(value, n)[bad]

    def refuse(reads: dict[str, Callable[[], Any]]) -> None:
        for name, read in reads.items():
            at_bad = run_a_naming_read(partial(at_rows, read))
            if at_bad is None:
                continue
            non_finite = np.flatnonzero(~np.isfinite(at_bad))
            if non_finite.size == 0:
                continue
            row = int(bad[non_finite[0]])
            state = f"t={current_time:g}, x={points[row].tolist()}, p={momenta[row].tolist()}"
            state += f", m={float(densities[row]):.6g}"
            refuse_a_non_finite_read(
                solver, f"{state} (of the {bad.size} non-finite row(s) the residual keeps)", {name: at_bad}
            )

    if volatility is not None:
        refuse({"volatility": lambda: _per_row(volatility, n)[bad]})
    if H_values is not None and not np.all(np.isfinite(_per_row(H_values, n)[bad])):
        H = problem.hamiltonian_class
        rows = coordinate_tuple(points[bad], points.shape[1])
        cross = None if cross_rows is None else np.asarray(cross_rows, dtype=float)[:, bad]
        refuse(_hamiltonian_terms_at(problem, current_time, rows))
        entered = _a_handed_density_that_entered(
            lambda m, c: H.evaluate_H(HEvalState(x=points[bad], p=momenta[bad], m=m, t=current_time, cross_density=c)),
            densities[bad],
            cross,
        )
        refuse({name: partial(np.asarray, values) for name, values in entered.items()})
        named = _hamiltonian_density_terms_at(problem, densities[bad], cross)
        named[f"{type(H).__name__}'s value"] = lambda: _per_row(H_values, n)[bad]
        refuse(named)
    if source_values is not None and not np.all(np.isfinite(_per_row(source_values, n)[bad])):
        if isinstance(source_callable, ComposedHJBSource):
            # Read as the step read the sum: `evaluate_solver_source` calls a closure the library composed with the
            # solver's own x.
            parts = run_a_naming_read(lambda: source_callable.parts(current_time, x_grid)) or {}
            refuse({name: partial(at_bad_rows, value) for name, value in parts.items()})
        refuse({"source_term": lambda: _per_row(source_values, n)[bad]})


def _a_handed_density_that_entered(
    evaluate: Callable[[np.ndarray, np.ndarray | None], Any],
    m_rows: np.ndarray,
    cross_rows: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """The density handed to a step, and the population rows beside it (``cross_rows``, one row per population), at the
    rows where a value the step computed from them is non-finite, kept non-finite only where they entered that value
    (#2975). ``evaluate(m, cross)`` is the value at those rows. It is finite with both given a finite density in place
    of a non-finite one (1.0) where the handed densities are the cause; then the density is named where the value with
    only the populations' rows replaced is still non-finite, and the populations' rows where the value with only the
    density replaced is. Elsewhere the entry is 0.0: a density the value does not read at that row is discarded, and
    not named. Each evaluation is a naming read (`run_a_naming_read`): one that fails with a computation's error leaves
    the test inconclusive, so nothing is named and the caller's order goes on (#2981's reviews 3 and 4)."""
    m = np.asarray(m_rows, dtype=float).ravel()
    cross = None if cross_rows is None else np.asarray(cross_rows, dtype=float)
    m_bad = ~np.isfinite(m)
    cross_bad = np.zeros(m.size, dtype=bool) if cross is None else ~np.all(np.isfinite(cross), axis=0)
    if not (m_bad.any() or cross_bad.any()):
        return {}
    m_in_place = np.where(m_bad, 1.0, m)
    cross_in_place = None if cross is None else np.where(np.isfinite(cross), cross, 1.0)

    def finite(m_given: np.ndarray, cross_given: np.ndarray | None) -> np.ndarray | None:
        value = run_a_naming_read(lambda: np.asarray(evaluate(m_given, cross_given), dtype=float).reshape(m.size, -1))
        return None if value is None else np.all(np.isfinite(value), axis=1)

    caused = finite(m_in_place, cross_in_place)
    if caused is None:
        return {}
    m_still = finite(m, cross_in_place)
    named = {"M_density": np.zeros(m.size) if m_still is None else np.where(m_bad & caused & ~m_still, m, 0.0)}
    if cross is not None:
        first = np.array(
            [cross[np.flatnonzero(~np.isfinite(cross[:, j]))[0], j] if cross_bad[j] else 0.0 for j in range(m.size)]
        )
        cross_still = finite(m_in_place, cross)
        named["cross_density"] = (
            np.zeros(m.size) if cross_still is None else np.where(cross_bad & caused & ~cross_still, first, 0.0)
        )
    return named


def _per_row(value: Any, n: int) -> np.ndarray:
    """``value`` as ``n`` rows: a term that returns one number holds at every row (#2975)."""
    flat = np.asarray(value, dtype=float).ravel()
    return np.full(n, flat[0]) if flat.size == 1 else flat


def _grid_points(x_grid: np.ndarray | list[np.ndarray], n: int) -> np.ndarray:
    """The ``n`` points of a geometry's grid, one row each: as `get_spatial_grid` hands an array of points, or, from a
    geometry that hands one array per axis, the rows of their columns. For the naming of a non-finite term (#2975)."""
    if isinstance(x_grid, list):
        return np.column_stack([np.ravel(axis) for axis in x_grid]).reshape(n, -1)
    return np.asarray(x_grid, dtype=float).reshape(n, -1)


def _hamiltonian_terms_at(
    problem: MFGProblem,
    current_time: float,
    rows: tuple[np.ndarray, ...],
) -> dict[str, Callable[[], object]]:
    """The terms of H's value that read x alone, at the points ``rows`` (one array per axis), each a read for the naming
    to run, through the function H's evaluation reads it with (#2975): the wall (`wall_values`), then each potential H
    holds (`_read_of_the_potential`). The wall, which is composed into H's potential, is named as itself. A read is run
    only when the naming reaches it, so one that fails does not stop the others (#2981's review 4)."""
    from mfgarchon.core.hamiltonian import _read_of_the_potential, held_sources
    from mfgarchon.core.mfg_problem import wall_values
    from mfgarchon.types.callable_protocols import POTENTIAL_SLOTS

    H = problem.hamiltonian_class
    reads: dict[str, Callable[[], object]] = {}
    if callable(problem.state_penalty):
        reads["state_penalty"] = lambda: wall_values(problem.state_penalty, rows)
    for parameter, (attr, slots) in held_sources(H).items():
        if getattr(H, attr, None) is not None and slots == POTENTIAL_SLOTS:
            reads[f"{type(H).__name__}'s {parameter}"] = partial(_read_of_the_potential, H, attr, rows, current_time)
    return reads


def _hamiltonian_density_terms_at(
    problem: MFGProblem, m_rows: np.ndarray, cross_rows: np.ndarray | None = None
) -> dict[str, Callable[[], object]]:
    """The density terms H holds, at the densities ``m_rows``, each a read for the naming to run, as H's evaluation
    reads it (`_read_of_the_density`): with the population rows the step handed (``cross_rows``, #2335), else the own
    row (#2975). H's value is the caller's to add, read as it read it. A read is run only when the naming reaches it
    (#2981's review 4)."""
    from mfgarchon.core.hamiltonian import _own_rows, _read_of_the_density, held_sources
    from mfgarchon.types.callable_protocols import DENSITY_SLOTS

    H = problem.hamiltonian_class

    def density_term(attr: str) -> object:
        return _read_of_the_density(
            H, attr, m_rows, _own_rows(m_rows) if cross_rows is None else cross_rows, m_rows.size
        )

    reads: dict[str, Callable[[], object]] = {}
    for parameter, (attr, slots) in held_sources(H).items():
        if getattr(H, attr, None) is not None and slots == DENSITY_SLOTS:
            reads[f"{type(H).__name__}'s {parameter}"] = partial(density_term, attr)
    return reads


def _impose_dirichlet_rows(
    Phi_U: np.ndarray, U: np.ndarray, bc: BoundaryConditions | None, time: float, geometry: Any = None
) -> np.ndarray:
    """Replace each Dirichlet wall row of the residual with ``u_wall - g`` (see `_dirichlet_wall_values`)."""
    for idx, g in _dirichlet_wall_values(bc, time, geometry, Phi_U.shape[0]):
        Phi_U[idx] = U[idx] - g
    return Phi_U


def _dirichlet_wall_values(
    bc: BoundaryConditions | None, time: float, geometry: Any, n: int
) -> list[tuple[int, float]]:
    """``(index, g)`` for each 1-D wall node carrying a Dirichlet condition.

    A prescribed node has no PDE row: its equation is ``u_wall - g = 0``. The residual and the
    Jacobian both replace the wall row with it, so Newton's root already satisfies the condition and
    the post-solve write of ``g`` is a no-op. Solving the PDE row there and overwriting afterwards
    returned an array that was not the root Newton certified: the #1900 law failed by 4.2e+01 (at `93c490ba`) on
    `dirichlet_bc` (#2515), the same shape #1900 removed for Neumann.

    Read from `dirichlet_wall_rows` on the ``n`` nodes, the tensor grid's one statement of which rows a Dirichlet
    condition replaces, which the inner stop's PDE rows also read (#1885).
    """
    wall, values = dirichlet_wall_rows(bc, (n,), time, geometry)
    return [(int(idx), float(values[idx])) for idx in np.flatnonzero(wall)]


def _extract_bands(Nx: int, apply, label: str):
    """Bands of a linear operator, recovered by probing it. `apply(vec)` is that operator.

    Shared by every band extraction in this module so the machinery has one owner: the Laplacian and
    the central gradient differ only in what `apply` does, and the upwind gradient -- which is not
    linear and has no bands to probe -- is built from those two by `_advection_bands`. A second copy
    of this would be the same defect class the extraction exists to close.

        Returns ``(sub, diag, sup)`` with ``sub[i] = L[i, i-1]``, ``diag[i] = L[i, i]``,
        ``sup[i] = L[i, i+1]`` -- the convention `J_L`/`J_D`/`J_U` use.

        Extracted rather than restated. The Jacobian used to write the interior three-point stencil by
        hand, which is right in the interior and wrong at both ends: the true end rows are
        ``[-1, 1]/dx^2`` under no-flux and ``[-3, 1]/dx^2`` under Dirichlet against the hardcoded
        ``[-2, 1]/dx^2``. That is #1894, and a second implementation of this operator is what caused it.

        Under periodic BC the operator is *cyclic* tridiagonal -- row 0 reads ``[-2, 1, 0 ... 0, 1]``,
        the interior stencil plus a wrap term the hardcoded version simply omitted -- so the corners
        ``L[0, Nx-1]`` and ``L[Nx-1, 0]`` are returned too and the caller carries them as extra bands.

    Two tiers. Comb probes recover a banded operator in O(Nx); a control vector none of them was
        built from decides whether that held, and one probe per column -- exact for any structure --
        is used when it did not. ~~Obstacle masks, nonlocal terms and Robin BCs all produce operators
        the comb cannot attribute, so the fallback is reached in practice rather than defensively.~~
        [CORRECTED 2026-08-12, and the correction was itself wrong -- see below] Measured over every
        BC constructible in this repo, including Robin: tier 1 succeeds for all of them. Probe counts
        are 4 / 5 / 6 at Nx = 3 / 4 / 5, **12 at Nx = 6**, and a flat 8 for every Nx >= 7, identically
        under no-flux, Dirichlet and periodic.

        Nx = 6 is the one size where the comb degenerates: `edges` takes {0, 1, 4, 5}, leaving
        `interior = [2, 3]`, whose length below 3 collapses `stride` to 1 -- so the single comb probes
        two ADJACENT columns, `pack` cannot attribute them, the control vector fails, and tier 2 runs.
        It is not a BC effect; a hand-built pure tridiagonal operator pays it too. The bands are still
        exact there, because tier 2 is exact for any structure. `tests/conftest.py`'s `tiny_problem`
        is Nx = 6, so this fires in-tree on every run.

        ~~at a constant 9 probes for every Nx ... reached by no in-tree configuration~~ was written
        here on 2026-08-12 and is false on both halves. The "9" was lifted from a review that had
        measured Nx in {9, 21, 101, 401} and restated as a universal without carrying its population;
        the true count on that set is 8. This is the defect class the correction was documenting.
    """

    def column(cols) -> np.ndarray:
        probe = np.zeros(Nx)
        probe[cols] = 1.0
        return apply(probe)

    def pack(columns, isolated) -> tuple:
        """Bands plus off-band (row, col, value) triples, from a map of column index -> its column.

        Off-band entries are read only from columns in `isolated` -- those probed alone. A comb
        response is nonzero near EVERY tooth, so attributing its far rows to each tooth mints one
        spurious entry per (tooth, other tooth's row) pair: 240 of them at Nx=21 under no-flux,
        where the true operator has none. The control vector then always failed and tier 2 always
        ran, making the whole O(Nx) tier dead code -- measured as `Nx + 9` probes for every Nx and
        every BC. A comb can see the three band positions and nothing else; if a comb column really
        does carry an off-band entry, the control catches it and tier 2 runs, which is the contract.
        """
        sub, diag, sup = np.zeros(Nx), np.zeros(Nx), np.zeros(Nx)
        extras: list[tuple[int, int, float]] = []
        for j, col in columns.items():
            tol = 1e-9 * max(float(np.abs(col).max()), 1.0)
            diag[j] = col[j]
            if j >= 1:
                sup[j - 1] = col[j - 1]
            if j + 1 < Nx:
                sub[j + 1] = col[j + 1]
            if j not in isolated:
                continue
            for i in np.nonzero(np.abs(col) > tol)[0]:
                if abs(int(i) - j) > 1:
                    extras.append((int(i), j, float(col[i])))
        return sub, diag, sup, extras

    def reconstruct(sub, diag, sup, extras, vec) -> np.ndarray:
        out = diag * vec
        if Nx > 1:
            out[1:] += sub[1:] * vec[:-1]
            out[:-1] += sup[:-1] * vec[1:]
        for i, j, value in extras:
            out[i] += value * vec[j]
        return out

    # Control vector no probe was built from.
    check = np.linspace(-1.0, 1.0, Nx) + 0.37
    want = apply(check)
    scale = max(float(np.abs(want).max()), 1.0)

    # Tier 1: comb probes, O(Nx). Exact when the operator is banded, which is the common case --
    # the wrap columns get their own probes because a comb mixes columns and an off-band entry
    # cannot then be attributed, and because the wrap POSITION depends on the periodic convention
    # (exclusive puts it at (0, Nx-1); ENDPOINT_INCLUSIVE, which TensorProductGrid uses, at
    # (0, Nx-2)). Assuming that position is how the first version of this got grid periodics wrong.
    edges = sorted({0, 1, Nx - 2, Nx - 1} & set(range(Nx)))
    columns = {j: column([j]) for j in edges}
    interior = [j for j in range(Nx) if j not in edges]
    stride = 3 if len(interior) >= 3 else 1
    for k in range(min(stride, max(len(interior), 1))):
        cols = interior[k::stride]
        if cols:
            shared = column(cols)
            for j in cols:
                columns[j] = shared

    packed = pack(columns, isolated=set(edges))
    if np.allclose(reconstruct(*packed, check), want, rtol=1e-9, atol=1e-9 * scale):
        return packed

    # Tier 2: one probe per column, O(Nx^2). Exact for any structure -- obstacle masks, nonlocal
    # terms and Robin or inhomogeneous-Neumann BCs (#574) all produce operators the comb cannot attribute.
    # Reached only when tier 1's control fails, so the cost is paid only where it is needed; the FD
    # fallback assembly is already O(Nx^2), and the analytic path keeps O(Nx) wherever tier 1 holds.
    packed = pack({j: column([j]) for j in range(Nx)}, isolated=set(range(Nx)))
    if not np.allclose(reconstruct(*packed, check), want, rtol=1e-9, atol=1e-9 * scale):
        raise ValueError(
            f"the {label} is not linear in U, so it has no Jacobian to extract (max mismatch "
            f"{float(np.abs(reconstruct(*packed, check) - want).max()):.3e}). #1894."
        )
    return packed


def _bc_laplacian_bands(
    Nx: int, dx: float, bc: BoundaryConditions | None, time: float, periods: dict[int, float] | None = None
) -> tuple[Any, ...]:
    """Bands of the BC-aware Laplacian, extracted from the operator `compute_hjb_residual` applies.

    The Jacobian used to write the interior three-point stencil by hand, which is right in the
    interior and wrong at both ends: the true end rows are ``[-1, 1]/dx^2`` under no-flux and
    ``[-3, 1]/dx^2`` under Dirichlet against the hardcoded ``[-2, 1]/dx^2``. That is #1894, and a
    second implementation of this operator is what caused it. Under periodic BC the operator is
    *cyclic* tridiagonal, so the corners come back as ``extras`` and the caller carries them.
    """
    zero = _compute_laplacian_1d(np.zeros(Nx), dx, bc=bc, time=time, periods=periods)

    def apply(vec):
        return _compute_laplacian_1d(vec, dx, bc=bc, time=time, periods=periods) - zero

    return _extract_bands(Nx, apply, "BC-aware Laplacian")


def _advection_bands(
    U: np.ndarray,
    dx: float,
    bc,
    time: float,
    upwind: bool,
    numerical_hamiltonian: NumericalHamiltonian = DEFAULT_NUMERICAL_HAMILTONIAN,
    periods: dict[int, float] | None = None,
):
    """Bands of ``d(p)/dU``, the momentum the residual evaluates ``H`` at, linearised at ``U``.

    The advection block used to restate the stencil by hand -- central as ``[-1/2dx, 0, +1/2dx]``, upwind as a
    one-sided pair chosen by ``sign(precomputed_grad)``. Both wall rows were wrong for every BC (#1896 item 4): at Nx=9
    the true no-flux central row 0 is ``{0: -4, 1: +4}`` and the Dirichlet one ``{0: +4, 1: +4}``, against a hardcoded
    ``{1: +4}``. So every operator here is extracted from the residual's own ghost-padded differences, never restated.

    Central is affine in ``U`` and is extracted directly. The upwind momentum is not, but it is a function of two affine
    operators, the backward and forward differences (`_one_sided_differences_1d`), through the numerical-Hamiltonian
    owner (#2313)::

        d(p_i)/dU = (dp/da)_i * row_i(backward) + (dp/db)_i * row_i(forward)

    with ``(dp/da, dp/db)`` from `upwind_momentum_derivatives` at this ``U``. The residual's momentum comes from the
    same owner and the same two arrays, so the branch the Jacobian takes is the one the residual took. That replaces a
    measured-branch reconstruction whose tie-break restated the Rouy-Tourin rule (#1896 item 3), and it gives the exact
    Jacobian of ``engquist_osher``, whose rows at a local maximum use both differences. Where ``rouy_tourin`` is not
    differentiable (``a+ = -b- > 0``) the derivatives pick one branch, an element of the Clarke Jacobian.
    """
    U = np.asarray(U, dtype=float)
    Nx = len(U)

    def extract(op, label):
        zero = op(np.zeros(Nx))
        return _extract_bands(Nx, lambda vec: op(vec) - zero, label)

    if not upwind:
        return extract(
            lambda vec: _compute_gradient_array_1d(vec, dx, bc=bc, upwind=False, time=time, periods=periods),
            "central gradient operator",
        )

    b_sub, b_diag, b_sup, b_extras = extract(
        lambda vec: _one_sided_differences_1d(vec, dx, bc=bc, time=time, periods=periods)[0],
        "backward difference operator",
    )
    f_sub, f_diag, f_sup, f_extras = extract(
        lambda vec: _one_sided_differences_1d(vec, dx, bc=bc, time=time, periods=periods)[1],
        "forward difference operator",
    )
    backward, forward = _one_sided_differences_1d(U, dx, bc=bc, time=time, periods=periods)
    d_backward, d_forward = upwind_momentum_derivatives(backward, forward, numerical_hamiltonian)

    sub = d_backward * b_sub + d_forward * f_sub
    diag = d_backward * b_diag + d_forward * f_diag
    sup = d_backward * b_sup + d_forward * f_sup

    merged: dict[tuple[int, int], float] = {}
    for weights, extras in ((d_backward, b_extras), (d_forward, f_extras)):
        for i, j, value in extras:
            merged[(i, j)] = merged.get((i, j), 0.0) + float(weights[i]) * value
    # A wrap entry is zero on the branch that does not reach across it -- row 0's forward difference reads U[1], not
    # the wrap column -- so drop what vanished rather than carry an entry that changes nnz but not the operator.
    band_scale = max(float(np.abs(np.concatenate([sub, diag, sup])).max()), 1.0)
    extras = [(i, j, v) for (i, j), v in sorted(merged.items()) if abs(v) > 1e-12 * band_scale]

    return sub, diag, sup, extras


def compute_hjb_jacobian(
    U_n_current_newton_iterate: np.ndarray,  # U_new_n_tmp in notebook Newton step
    U_k_n_from_prev_picard: np.ndarray,  # U_k_n (or Uoldn) in notebook Jacobian
    M_density_at_n_plus_1: np.ndarray,
    problem: MFGProblem,
    t_idx_n: int,
    backend=None,  # Backend for MPS/CUDA support
    volatility_at_n: float | np.ndarray | None = None,  # SDE volatility at t_n (not D = sigma^2/2)
    use_upwind: bool = True,  # Use the upwind momentum (True) or central (False)
    bc: BoundaryConditions | None = None,  # Boundary conditions (Issue #542 fix)
    domain_bounds: np.ndarray | None = None,  # Domain bounds for BC
    current_time: float = 0.0,  # Current time for time-dependent BCs
    cross_density_at_n: np.ndarray | None = None,  # Issue #1071: stacked (K*Nx,) cross-density at this timestep
    numerical_hamiltonian: NumericalHamiltonian = DEFAULT_NUMERICAL_HAMILTONIAN,  # Issue #2313
) -> sparse.csr_matrix:
    Nx = problem.geometry.get_grid_shape()[0]
    dx = problem.geometry.get_grid_spacing()[0]
    dt = problem.dt
    bc = bound_to(bc, problem.geometry)  # no copy inside a Newton step, which hands a bound BC
    periods = wrapped_axes(bc, problem.geometry)
    eps = 1e-7

    # The volatility at t_n; None is the problem's own. NumPy broadcasts a scalar automatically.
    sigma = _volatility_at_n(problem, volatility_at_n)

    # For Jacobian, we always need NumPy arrays for scipy.sparse
    # Convert backend arrays to NumPy if needed
    if backend is not None:
        from mfgarchon.backends.compat import to_numpy

        U_n_np = to_numpy(U_n_current_newton_iterate, backend)
    else:
        U_n_np = U_n_current_newton_iterate

    # Issue #1384: mirror the residual's BC-aware gradient in the per-point FD Jacobian
    # fallback. That fallback perturbs U and recomputes the Hamiltonian momentum via
    # _calculate_derivatives; with no precomputed gradient it uses the legacy periodic
    # %Nx stencil, so the two boundary Jacobian rows wrap periodically even under
    # non-periodic BC. With the residual now BC-aware, a periodic boundary Jacobian is a
    # severe J != dF/dU mismatch that makes Newton diverge for Dirichlet BC (the residual
    # one-sided gradient against a pinned boundary value has no periodic counterpart).
    # Feeding the same BC-aware gradient makes the boundary rows consistent: at the wall the
    # BC-aware momentum does not depend on the opposite end, so the spurious periodic corner
    # coupling vanishes (and was dropped by spdiags anyway). Torch (GPU) keeps the periodic
    # path (no BC support yet), matching the residual; periodic BC returns the %Nx-identical
    # array, so the assembled Jacobian is byte-identical there.
    _jac_uses_torch_roll = backend is not None and hasattr(U_n_current_newton_iterate, "roll")
    _jac_bc_aware = not _jac_uses_torch_roll

    def _bc_grad(u_arr: np.ndarray) -> np.ndarray | None:
        """BC-aware gradient of a perturbed state for the FD Jacobian (None => legacy %Nx)."""
        if _jac_bc_aware:
            return _compute_gradient_array_1d(
                u_arr,
                dx,
                bc=bc,
                upwind=use_upwind,
                time=current_time,
                numerical_hamiltonian=numerical_hamiltonian,
                periods=periods,
            )
        return None

    J_D = np.zeros(Nx)
    J_L = np.zeros(Nx)
    J_U = np.zeros(Nx)
    J_extras: list[tuple[int, int, float]] = []  # off-band entries, periodic wrap only

    if has_nan_or_inf(U_n_current_newton_iterate, backend):
        return sparse.diags([np.full(Nx, np.nan)], [0], shape=(Nx, Nx)).tocsr()

    # Extracted once: the diffusion block applies it, and the FD fallback reads the periodic wrap columns from it.
    _lap_bands = _bc_laplacian_bands(Nx, dx, bc, current_time, periods) if abs(dx) > 1e-14 and Nx > 1 else None

    # Time derivative part: d/dU_n_current[j] of (U_n_current[i] - U_{n+1}[i])/dt
    if abs(dt) > 1e-14:
        J_D += 1.0 / dt

    # Diffusion part: d/dU_n_current[j] of -(sigma^2/2) * (U_n_current)_xx[i]
    # NumPy broadcasts scalar σ automatically to match array shapes
    if abs(dx) > 1e-14 and Nx > 1:
        # d/dU_j of -D*(L U)_i is -D*L[i,j], with D = sigma^2/2 and L the SAME operator the
        # residual applies. Restating L's interior stencil here left both end rows wrong by
        # 1/dx^2 -- exactly proportional to sigma^2, absent at sigma=0, which is why every
        # measurement taken on the sigma=0 fixture missed it (#1894).
        _diffusion = diffusion_from_volatility(sigma, kind="field")
        _sub, _diag, _sup, _extras = _lap_bands
        J_D += -_diffusion * _diag
        J_L += -_diffusion * _sub
        J_U += -_diffusion * _sup
        # Periodic wrap: entries a [-1, 0, +1] band structure cannot hold. Omitting them is what the
        # hardcoded stencil did -- correct on the entries it had, and short by these (#1894).
        #
        # Index the diffusion by ROW. `_diffusion` is an (Nx,) array for a volatility field, and
        # dRes_i/dU_j = -D_i * L[i, j], so the scalar band value belongs with D at the row. Writing
        # `-_diffusion * v` put the whole array in each entry, `Jac[i, j] += <array>` raised
        # ValueError, and the pre-existing handler below replaced the entire Jacobian with
        # (1/dt)*I -- a plausible wrong answer, not a crash. The bands above already do this right
        # by elementwise broadcast; only the off-band entries needed the explicit row index.
        _D_row = np.broadcast_to(np.asarray(_diffusion, dtype=float), (Nx,))
        J_extras += [(i, j, -float(_D_row[i]) * v) for i, j, v in _extras]
        # Note: For spatially varying σ(x), this assumes σ is smooth.
        # More accurate treatment would include ∂σ/∂x terms (Phase 3 extension)

    # Hamiltonian part: analytical Jacobian via chain rule (Issue #789)
    # dΦ/dU_j = (dH/dp)_i * (dp_i/dU_j), where dp/dU comes from the gradient stencil.
    # Issue #1071: the multi-pop cross-density (cross_density_at_n) is honored only on the batch
    # dp() path; the per-point problem.H() fallback below would silently drop the coupling.
    H_class = problem.hamiltonian_class
    if cross_density_at_n is not None and not (backend is None and H_class is not None and abs(dx) > 1e-14 and Nx > 1):
        raise NotImplementedError(
            "Multi-population cross-coupling requires the batch Jacobian path "
            "(backend=None, Nx>1); the per-point problem.H() fallback cannot honor the "
            "cross-density coupling and would silently decouple (Issue #1071)."
        )
    if backend is None and H_class is not None and abs(dx) > 1e-14 and Nx > 1:
        # Compute BC-aware gradient for stencil direction
        precomputed_grad = _compute_gradient_array_1d(
            U_n_np,
            dx,
            bc=bc,
            upwind=use_upwind,
            time=current_time,
            numerical_hamiltonian=numerical_hamiltonian,
            periods=periods,
        )

        # Build batch arrays for H_class.dp()
        x_grid = problem.geometry.get_spatial_grid()  # (Nx, 1)
        # The own density is m, and the stacked cross-density goes beside it, as in compute_hjb_residual (#2335).
        m_grid = np.asarray(M_density_at_n_plus_1, dtype=float)  # (Nx,)
        cross_grid = (
            None
            if cross_density_at_n is None
            else _population_rows(cross_density_at_n, m_grid.size, "compute_hjb_jacobian")
        )
        p_grid = precomputed_grad.reshape(-1, 1)  # (Nx, 1)

        # Single batch call: dH/dp at all grid points.
        # Issue #1071: consume the single-source Jacobian primitive (∂H/∂p only);
        # this never recomputes the Hamiltonian value H.
        dH_dp = checked_control(
            H_class.evaluate_dp(HEvalState(x=x_grid, p=p_grid, m=m_grid, t=current_time, cross_density=cross_grid)),
            p_grid,
            reader="compute_hjb_jacobian",
            source=H_class,
            m=m_grid,
            method="evaluate_dp",
        ).ravel()  # the checked (Nx, 1), as (Nx,)

        # dp_i/dU_j: row i of the SAME gradient operator the residual applied, extracted rather than
        # restated. Restating it wrote the interior stencil into the wall rows, which are one-sided
        # under every BC: central row 0 is {0: -4, 1: +4} under no-flux and {0: +4, 1: +4} under
        # Dirichlet against the hardcoded {1: +4} -- wrong in magnitude, and in sign between the two.
        # The upwind branch was restated too, selecting on sign(grad_upwind) where the residual
        # selects on sign(central); they part at a median 10 of 41 nodes on a noisy field (200
        # seeds, range 6 to 16) and at none at all on a monotone one, which is what every test
        # used (#1896 items 3 and 4).
        _g_sub, _g_diag, _g_sup, _g_extras = _advection_bands(
            U_n_np, dx, bc, current_time, use_upwind, numerical_hamiltonian, periods
        )
        J_D += dH_dp * _g_diag
        J_L += dH_dp * _g_sub
        J_U += dH_dp * _g_sup
        # Row-index dH_dp for the same reason the diffusion block row-indexes sigma (#1894 B1).
        J_extras += [(i, j, float(dH_dp[i]) * v) for i, j, v in _g_extras]
    else:
        # Fallback: per-point numerical FD Jacobian for backend or no H_class.
        #
        # Which columns row i depends on is read from the Laplacian the residual applies -- its bands,
        # plus its `extras` for a periodic wrap -- not restated as `(i - 1) % Nx` and `(i + 1) % Nx`. On
        # the endpoint-inclusive periodic grid a TensorProductGrid builds, node Nx-1 is node 0, so row 0's
        # ghost is U[Nx-2] and row Nx-1's is U[1]. The `% Nx` neighbours name columns Nx-1 and 0 instead,
        # whose entries the band assembly below drops, so the Hamiltonian half of both wrap entries was
        # never computed: J[0, Nx-2] = -18 against a derivative of the residual of -155.7 on the #1822
        # fixture at 6c0610d2, and Newton stalled at t_idx 9 (#1834). On the NumPy path the gradient operator
        # the residual applies has the same neighbour structure as this Laplacian, which is what makes
        # reading one off the other valid. Under torch with a BC the residual still uses the legacy `% Nx`
        # roll while this reads the BC-aware bands -- a mismatch that predates #1834 and is not closed here.
        wrap_columns: dict[int, list[int]] = {}
        if _lap_bands is not None:
            for _row, _col, _ in _lap_bands[3]:
                wrap_columns.setdefault(_row, []).append(_col)

        def _hamiltonian_derivative(i: int, j: int) -> float:
            """Central FD of row i's Hamiltonian in U[j]; 0.0 where either side is not finite."""
            values = []
            for sign in (1.0, -1.0):
                U_perturbed = U_n_np.copy()
                U_perturbed[j] += sign * eps
                derivs = _calculate_derivatives(
                    U_perturbed,
                    i,
                    dx,
                    Nx,
                    upwind=use_upwind,
                    precomputed_gradient=_bc_grad(U_perturbed),
                    numerical_hamiltonian=numerical_hamiltonian,
                )
                if np.any(np.isnan(list(derivs.values()))):
                    return 0.0
                values.append(problem.H(i, M_density_at_n_plus_1[i], derivs=derivs, t_idx=t_idx_n))
            if np.any(~np.isfinite(values)):
                return 0.0
            return float((values[0] - values[1]) / (2 * eps))

        for i in range(Nx):
            J_D[i] += _hamiltonian_derivative(i, i)
            if Nx > 1:
                if i > 0:
                    J_L[i] += _hamiltonian_derivative(i, i - 1)
                if i < Nx - 1:
                    J_U[i] += _hamiltonian_derivative(i, i + 1)
                J_extras += [(i, j, _hamiltonian_derivative(i, j)) for j in wrap_columns.get(i, ())]

    # Assemble sparse Jacobian
    # The original notebook used rolled J_L and J_U for its spdiags call:
    # spdiags([np.roll(ML,-1),MD,np.roll(MU,1)],[-1,0,1],Nx,Nx)
    # where ML[j] was dRes[j]/dU[j-1] and MU[j] was dRes[j]/dU[j+1]
    # So, np.roll(J_L, -1)[k] = J_L[k+1] = dRes[k+1]/dU[k] (for offset -1)
    # And np.roll(J_U, 1)[k] = J_U[k-1] = dRes[k-1]/dU[k] (for offset 1)
    # This matches the spdiags convention if J_L and J_U are the direct band contributions.

    J_L_for_spdiags = np.roll(J_L, -1) if Nx > 1 else J_L
    J_U_for_spdiags = np.roll(J_U, 1) if Nx > 1 else J_U

    diagonals_data = [J_L_for_spdiags, J_D, J_U_for_spdiags] if Nx > 1 else [J_D]
    offsets = [-1, 0, 1] if Nx > 1 else [0]

    try:
        Jac = sparse.spdiags(diagonals_data, offsets, Nx, Nx, format="csr")
    except ValueError:
        fallback_diag = np.ones(Nx) * (1.0 / dt if abs(dt) > 1e-14 else 1.0)
        Jac = sparse.diags([fallback_diag], [0], shape=(Nx, Nx)).tocsr()

    # Periodic wrap, assembled OUTSIDE that handler on purpose. A [-1, 0, +1] structure cannot hold
    # these, and the hardcoded stencil this replaced simply left them out -- correct on the entries
    # it had, two short (#1894). Inside the try, a ValueError from this loop was caught by a handler
    # meant for the band shapes and silently swapped the whole Jacobian for (1/dt)*I; the solve then
    # returned a non-root with only a "Newton did not converge" warning pointing nowhere near the
    # cause. An assembly bug here must propagate.
    if J_extras:
        Jac = Jac.tolil()
        for _i, _j, _v in J_extras:
            Jac[_i, _j] += _v
        Jac = Jac.tocsr()

    dirichlet_walls = _dirichlet_wall_values(bc, current_time, problem.geometry, Nx)
    if dirichlet_walls:
        Jac = Jac.tolil()
        for idx, _ in dirichlet_walls:
            Jac[idx, :] = 0.0
            Jac[idx, idx] = 1.0

    Jac = Jac.tocsr()
    return Jac


def hjb_residual_norm(residual: np.ndarray, measure: SpatialMeasure) -> float:
    """The one owner of "how large is this HJB residual": the problem's measure's L2 norm over every row (#1885).

    Every inner HJB stop compares it with `hjb_step_threshold`, and the line searches and step caps on those paths read
    the same measure, so a merit decreases the quantity the stop reads. It is the measure's, not ``||F||_2 * sqrt(dx)``:
    that weighted a wall node as a whole cell, and a path with no ``dx`` had nothing to scale by (#2566).
    """
    return float(measure.l2(residual))


def hjb_step_threshold(
    rtol: float,
    measure: SpatialMeasure,
    u_next: np.ndarray,
    residual_at_u_next: np.ndarray,
    pde_rows: np.ndarray | None,
    problem: MFGProblem,
) -> float:
    """The bound tau_n of the inner HJB stop on the step from U^{n+1} to U^n, the one place it is formed (#1885):

        tau_n = rtol (osc U^{n+1} + dt osc_P F_n(U^{n+1})) / T + kappa eps (||U^{n+1}|| + dt ||F_n(U^{n+1})||) / dt.

    ``residual_at_u_next`` is the step's residual F_n at U^{n+1}, and ``pde_rows`` the rows P that hold the PDE, the
    complement of those the path's boundary writer replaces (None for every row). The norm, ``osc`` and ``osc_P`` are
    ``measure``'s, ``osc_P`` in the measure restricted to P. dt and T are the problem's. The first term scales with U and
    no constant added to U changes it; the second is the arithmetic's floor, F's terms including U^n / dt, with eps
    double precision's and kappa `ARITHMETIC_FLOOR_FACTOR`. What the bound certifies is stated in CONVENTIONS,
    § *The measure*, *What a tolerance bounds*.
    """
    dt, horizon = float(problem.dt), float(problem.T)
    u = np.asarray(u_next, dtype=float)
    f = np.asarray(residual_at_u_next, dtype=float)
    relative = rtol * (measure.osc(u) + dt * measure.osc(f, rows=pde_rows)) / horizon
    floor = ARITHMETIC_FLOOR_FACTOR * np.finfo(float).eps * (measure.l2(u) + dt * measure.l2(f)) / dt
    return float(relative + floor)


def newton_hjb_step(
    U_n_current_newton_iterate: np.ndarray,  # U_new_n_tmp in notebook
    U_n_plus_1_from_hjb_step: np.ndarray,  # U_new_np1 in notebook
    U_k_n_from_prev_picard: np.ndarray,  # U_k_n in notebook
    M_density_at_n_plus_1: np.ndarray,
    problem: MFGProblem,
    t_idx_n: int,
    backend=None,  # Add backend parameter for MPS/CUDA support
    volatility_at_n: float | np.ndarray | None = None,  # SDE volatility at t_n (not D = sigma^2/2)
    use_upwind: bool = True,  # Use the upwind momentum (True) or central (False)
    bc: BoundaryConditions | None = None,  # Boundary conditions (Issue #542 fix)
    domain_bounds: np.ndarray | None = None,  # Domain bounds for BC
    current_time: float = 0.0,  # Current time for time-dependent BCs
    bc_values: dict[str, float] | None = None,  # Issue #574
    source_term: np.ndarray | None = None,  # MMS verification
    source_callable: Callable | None = None,  # #2975: what source_term was evaluated from, to name a non-finite part
    cross_density_at_n: np.ndarray | None = None,  # Issue #1071: stacked (K*Nx,) cross-density at this timestep
    numerical_hamiltonian: NumericalHamiltonian = DEFAULT_NUMERICAL_HAMILTONIAN,  # Issue #2313
) -> tuple[np.ndarray, float, float]:
    measure = problem.spatial_measure()

    if has_nan_or_inf(U_n_current_newton_iterate, backend):
        return U_n_current_newton_iterate, np.inf, np.inf

    residual_F_U = compute_hjb_residual(
        U_n_current_newton_iterate,
        U_n_plus_1_from_hjb_step,
        M_density_at_n_plus_1,
        problem,
        t_idx_n,
        backend,
        volatility_at_n,
        use_upwind,
        bc=bc,
        domain_bounds=domain_bounds,
        current_time=current_time,
        bc_values=bc_values,  # Issue #574
        source_term=source_term,
        source_callable=source_callable,
        cross_density_at_n=cross_density_at_n,  # Issue #1071
        numerical_hamiltonian=numerical_hamiltonian,
    )
    # Issue #1745: the residual at the CURRENT iterate is already in hand for the linear
    # solve. Returning it costs nothing and gives the caller the quantity that actually says
    # whether this is a root; the step norm below says only that the iteration stopped moving.
    residual_norm = hjb_residual_norm(to_numpy(residual_F_U, backend), measure)

    if has_nan_or_inf(residual_F_U, backend):
        return U_n_current_newton_iterate, np.inf, np.inf

    # Jacobian uses U_k_n_from_prev_picard for its H-part if problem provides specific terms
    jacobian_J_U = compute_hjb_jacobian(
        U_n_current_newton_iterate,  # For time/diffusion deriv
        U_k_n_from_prev_picard,  # For specific H-deriv
        M_density_at_n_plus_1,
        problem,
        t_idx_n,
        backend,
        volatility_at_n,
        use_upwind,
        bc=bc,
        domain_bounds=domain_bounds,
        current_time=current_time,
        cross_density_at_n=cross_density_at_n,  # Issue #1071
        numerical_hamiltonian=numerical_hamiltonian,
    )
    if np.any(np.isnan(jacobian_J_U.data)) or np.any(np.isinf(jacobian_J_U.data)):
        return U_n_current_newton_iterate, np.inf, np.inf

    delta_U = np.zeros_like(U_n_current_newton_iterate)
    l2_error_of_step = np.inf
    try:
        Nx = problem.geometry.get_grid_shape()[0]
        if not jacobian_J_U.nnz > 0 and Nx > 0:
            pass
        else:
            # Original notebook's RHS for Newton solve was effectively:
            # b = Jac * U_current_newton_iterate - Residual(U_current_newton_iterate)
            # And it solved Jac * U_next_newton_iterate = b
            # This is equivalent to Jac * delta_U = -Residual
            # where delta_U = U_next_newton_iterate - U_current_newton_iterate
            delta_U = sparse.linalg.spsolve(jacobian_J_U, -residual_F_U)

        if np.any(np.isnan(delta_U)) or np.any(np.isinf(delta_U)):
            delta_U = np.zeros_like(U_n_current_newton_iterate)
        else:
            l2_error_of_step = float(measure.l2(delta_U))

    except (ValueError, RuntimeError) as e:
        # Issue #547: Replace silent fallback with logged warning
        # Sparse solver can fail due to singular matrix, shape mismatch, etc.
        logger.warning(
            "Newton iteration linear solve failed: %s. "
            "Using zero update (delta_U = 0) for this step. "
            "This may indicate numerical instability.",
            e,
        )
        # delta_U already initialized to zeros above, l2_error_of_step = inf

    max_delta_u_norm = 1e2
    current_delta_u_norm = float(measure.l2(delta_U))
    if not np.isfinite(current_delta_u_norm):
        # A finite step whose norm overflows: clipping would scale it by 1e2/inf = 0 and report a zero step
        # norm, so the caller would re-measure the same point until its budget ran out (#1878).
        return U_n_current_newton_iterate, np.inf, residual_norm
    if current_delta_u_norm > max_delta_u_norm and current_delta_u_norm > 1e-9:
        delta_U = delta_U * (max_delta_u_norm / current_delta_u_norm)
        l2_error_of_step = float(measure.l2(delta_U))

    U_n_next_newton_iterate = U_n_current_newton_iterate + delta_U

    return U_n_next_newton_iterate, l2_error_of_step, residual_norm


def solve_hjb_timestep_newton(
    U_n_plus_1_from_hjb_step: np.ndarray,  # U_new[n+1] in notebook
    U_k_n_from_prev_picard: np.ndarray,  # U_k[n] in notebook
    M_density_at_n_plus_1: np.ndarray,  # M_k[n+1] in notebook
    problem: MFGProblem,
    max_newton_iterations: int | None = None,
    newton_tolerance: float | None = None,
    t_idx_n: int | None = None,  # time index for U_n being solved
    backend: BaseBackend | None = None,
    volatility_at_n: float | np.ndarray | None = None,  # SDE volatility at t_n (not D = sigma^2/2)
    use_upwind: bool = True,  # Use the upwind momentum (True) or central (False)
    bc: BoundaryConditions | None = None,  # Boundary conditions (Issue #542 fix)
    domain_bounds: np.ndarray | None = None,  # Domain bounds for BC
    current_time: float = 0.0,  # Current time for time-dependent BCs
    bc_values: dict[str, float] | None = None,  # Issue #574: Per-boundary BC values
    source_term: np.ndarray | None = None,  # MMS verification
    source_callable: Callable | None = None,  # #2975: what source_term was evaluated from, to name a non-finite part
    cross_density_at_n: np.ndarray | None = None,  # Issue #1071: stacked (K*Nx,) cross-density at this timestep
    failures: list[InnerSolveFailure] | None = None,  # Issue #1878: collects this step if it does not converge
    numerical_hamiltonian: NumericalHamiltonian = DEFAULT_NUMERICAL_HAMILTONIAN,  # Issue #2313
    on_failure: str = "raise",  # #2644: the owner's policy for a step that does not converge; "record" needs failures
) -> np.ndarray:
    """
    Solve HJB timestep using Newton's method.

    Args:
        U_n_plus_1_from_hjb_step: Solution at next time step
        U_k_n_from_prev_picard: Solution from previous Picard iteration
        M_density_at_n_plus_1: Density at next time step
        problem: MFG problem instance
        max_newton_iterations: Maximum Newton iterations (new parameter name)
        newton_tolerance: The inner stop's relative tolerance, rtol in `hjb_step_threshold`'s bound (#1885); None
            is ``DEFAULT_NEWTON_TOLERANCE``
        t_idx_n: Time index for current solution
        bc_values: Per-boundary BC values (Issue #574)
    """
    _checked_step_policy(on_failure, failures, "solve_hjb_timestep_newton")
    # Set defaults if still None
    if max_newton_iterations is None:
        max_newton_iterations = DEFAULT_NEWTON_MAX_ITERATIONS
    # The module-level step keeps a budget of 0, which measures and reports its starting iterate (#1878); a solver's
    # budget is at least 1.
    max_newton_iterations = checked_inner_budget(
        max_newton_iterations, "max_newton_iterations", "solve_hjb_timestep_newton", minimum=0
    )
    newton_tolerance = checked_inner_tolerance(newton_tolerance, "newton_tolerance", "solve_hjb_timestep_newton")
    if t_idx_n is None:
        t_idx_n = 0
    bc = bound_to(bc, problem.geometry)  # once per step at most, for the residuals and Jacobians below

    # Initial guess for Newton for U_n is U_{n+1} (from current HJB backward step)
    # Use backend-aware copy from compatibility layer
    U_n_current_newton_iterate = backend_aware_copy(U_n_plus_1_from_hjb_step, backend)

    if has_nan_or_inf(U_n_current_newton_iterate, backend):
        return U_n_current_newton_iterate

    # The stop's bound, from the residual at U^{n+1}, the start, and the rows its Dirichlet walls do not replace (#1885).
    residual_at_start = compute_hjb_residual(
        backend_aware_copy(U_n_plus_1_from_hjb_step, backend),
        U_n_plus_1_from_hjb_step,
        M_density_at_n_plus_1,
        problem,
        t_idx_n,
        backend,
        volatility_at_n,
        use_upwind,
        bc=bc,
        domain_bounds=domain_bounds,
        current_time=current_time,
        bc_values=bc_values,
        source_term=source_term,
        source_callable=source_callable,
        cross_density_at_n=cross_density_at_n,
        numerical_hamiltonian=numerical_hamiltonian,
    )
    U_next = np.asarray(to_numpy(U_n_plus_1_from_hjb_step, backend), dtype=float)
    wall, _ = dirichlet_wall_rows(bc, U_next.shape, current_time, problem.geometry)
    threshold = hjb_step_threshold(
        newton_tolerance,
        problem.spatial_measure(),
        U_next,
        to_numpy(residual_at_start, backend),
        ~wall,
        problem,
    )

    final_residual_norm = np.inf
    converged = False
    stop_reason = "iteration budget exhausted"
    steps = 0

    # One pass more than the step budget: the last pass only measures the iterate being returned, so a solve
    # that spends its budget reports that iterate's residual rather than its predecessor's. It assembles a
    # Jacobian nobody uses, and only on a solve that did not converge.
    for iiter in range(max_newton_iterations + 1):
        U_n_next_newton_iterate, step_norm, residual_norm = newton_hjb_step(
            U_n_current_newton_iterate,
            U_n_plus_1_from_hjb_step,
            U_k_n_from_prev_picard,  # Pass U from prev Picard for Jacobian
            M_density_at_n_plus_1,
            problem,
            t_idx_n,
            backend,  # Pass backend for MPS/CUDA support
            volatility_at_n,  # the volatility at t_n
            use_upwind,  # Pass advection scheme flag
            bc=bc,
            domain_bounds=domain_bounds,
            current_time=current_time,
            bc_values=bc_values,  # Issue #574
            source_term=source_term,
            source_callable=source_callable,
            cross_density_at_n=cross_density_at_n,  # Issue #1071
            numerical_hamiltonian=numerical_hamiltonian,
        )

        # `residual_norm` is measured at the iterate ENTERING this step, which is the standard Newton
        # structure (test F(x_k), then step) and costs nothing -- the residual was already assembled for
        # the linear solve. That iterate is the one returned whenever the loop stops here, so recording
        # its residual now keeps the report about what the caller receives (#1745: reporting the previous
        # iterate's residual described a point nobody received, up to 8.5x better than the truth).
        final_residual_norm = residual_norm

        # Issue #1745: convergence is tested on the RESIDUAL, not on the step. A small step does not
        # imply a root -- a stalled iteration produces one, and so does a large Jacobian. Measured before
        # that change, on 1-D FDM_UPWIND solves, the step criterion accepted iterates whose HJB residual
        # was 59-77x the requested tolerance at N=21 and 267-402x at N=41, worse under refinement.
        if residual_norm <= threshold:
            converged = True
            break

        # The budget is spent: this pass only measured the iterate being returned, so what the step computed
        # from it -- finite or not -- is not why the solve stops.
        if iiter == max_newton_iterations:
            break

        if has_nan_or_inf(U_n_next_newton_iterate, backend):
            stop_reason = "the Newton step produced a non-finite iterate"
            break

        # `newton_hjb_step` returns an infinite step norm when it could not compute a step -- a non-finite
        # residual or Jacobian, or a failed linear solve -- and hands the iterate back unchanged. Going on
        # would spend the whole budget re-measuring one point and count each pass as a step.
        if not np.isfinite(step_norm):
            stop_reason = "the Newton step could not be computed"
            break

        # No non-decrease guard (#1878). One stopped the loop as soon as a step failed to reduce the
        # residual. On this monotone system Newton's first step routinely RAISES the residual and the
        # iterates converge after it: on the 1-D smoke fixture at 6c0610d2, |r| went 1.1e+01, 2.4e+02,
        # 5.7e+01, ... 1.1e-11 in 12 steps at t_idx 9, with an assembled Jacobian equal to the central
        # difference of the residual (step 1e-7) to 7.5e-09. The guard read the overshoot as failure and
        # returned the iterate after it -- worse than the start -- at three of ten steps, and Picard
        # certified a fixed point 2.57 away in U from the one the same scheme reaches without it. Returning the best-seen
        # iterate instead was also tried and reverted (#1745): on the multi-population fixture it handed
        # back the input unchanged, an identity map that erased the coupling
        # test_hjb_sees_cross_density_bug_1157 detects. A solve that does not converge within its budget
        # now says so, and the coupled result does not report convergence over it.
        U_n_current_newton_iterate = U_n_next_newton_iterate
        steps += 1

    # Issue #1745: this branch was a literal `pass`. The inner Newton could fail to converge and
    # nothing said so -- `converged` is local and never returned, so no caller could see it, and
    # the outer Picard loop treated a failed HJB solve exactly like a successful one.
    if not converged:
        # A value the step read at its start state, U at t_{n+1} with the data and the density, that is non-finite
        # makes the step fail; it is named here, at the decision it enters, by the residual re-assembled there. A
        # non-finite value only at a state Newton's own iterates reach is not named, and neither is one that enters
        # only the Jacobian, which the step does not build where its start residual is non-finite: the failure goes to
        # the owner's policy below, as before (#2975; naming those is #2993).
        start_state: dict[str, Any] = {
            "backend": backend,
            "volatility_at_n": volatility_at_n,
            "use_upwind": use_upwind,
            "bc": bc,
            "domain_bounds": domain_bounds,
            "current_time": current_time,
            "cross_density_at_n": cross_density_at_n,
            "numerical_hamiltonian": numerical_hamiltonian,
            "name_a_non_finite_term": True,
        }
        U_start = backend_aware_copy(U_n_plus_1_from_hjb_step, backend)
        compute_hjb_residual(
            U_start,
            U_n_plus_1_from_hjb_step,
            M_density_at_n_plus_1,
            problem,
            t_idx_n,
            bc_values=bc_values,
            source_term=source_term,
            source_callable=source_callable,
            **start_state,
        )
        # The step count is the steps the returned iterate actually took. This printed
        # `max_newton_iterations`, so a solve the guard stopped one step from its start read "after 30
        # iterations" (#1878). What follows is the owner's: raise, or record and warn (#2644).
        report_inner_solve_failure(
            InnerSolveFailure(
                t_idx=int(t_idx_n) if t_idx_n is not None else -1,
                residual=float(final_residual_norm),
                tolerance=threshold,
                steps=steps,
                reason=stop_reason,
                measure="the measure's L2 norm of the returned iterate's residual, against the step's bound tau_n",
            ),
            policy=on_failure,
            record=failures,
            solver="HJB inner Newton",
            steps_unit="Newton steps",
        )

    # Enforce BC on solution (Issue #542)
    # BC-aware Laplacian uses ghost cells for derivatives, but boundary values must be explicitly set.
    # A periodic axis has no face to set (#3125).
    if bc is not None and 0 not in wrapped_axes(bc, problem.geometry):
        from mfgarchon.geometry.boundary.types import BCType

        # Grid spacing from the geometry that owns it, not re-derived here. The re-derivation
        # divided the domain span by the POINT count where the interval count is meant, giving
        # 1/21 against a true 1/20 at Nx=21 -- off by Nx/(Nx-1), and worse on coarse grids. It was
        # inert under no-flux (it multiplied g = 0) and live for Robin, where it enters the
        # denominator `alpha + beta/dx`. Third known site of the node-count/interval-count
        # confusion (#1889, #1896 item 8); asking the owner is what stops a fourth. (#1900)
        dx = float(problem.geometry.get_grid_spacing()[0])

        # Left boundary - Issue #638: Use _get_bc_info_1d for Robin BC support
        left_type, left_value, left_alpha, left_beta = _get_bc_info_1d(bc, "left", current_time, problem.geometry)

        if left_type == BCType.DIRICHLET:
            # Dirichlet: Set boundary value directly
            if backend is not None:
                U_n_current_newton_iterate[0] = backend.array([left_value])[0]
            else:
                U_n_current_newton_iterate[0] = left_value
        elif left_type in (BCType.NEUMANN, BCType.NO_FLUX):
            # Nothing to enforce: the residual's ghost padding already owns this condition, and
            # overwriting u[0] afterwards destroys the root Newton just found. (#1900)
            #
            # ~~u[0] = u[1] - g*dx~~ stood here, a first-order one-sided form -- so with g = 0 it
            # forced u[0] == u[1], which the residual never asked for. Measured on the repository's
            # own smoke fixture: it changed the returned array on 50 of 50 inner solves and
            # destroyed convergence on 11 of 11 that had achieved it. At t_idx=9, Newton converged
            # to a residual of 4.424e-07 against a 1e-6 tolerance, reported success, and the array
            # it returned had a residual of 4.338e-02 -- five orders worse, 4e+04 times the
            # tolerance it had just certified. `converged` is True there, so the non-convergence
            # warning is structurally blind to it.
            #
            # ~~Which of the two implementations owns the condition was measured ... O(h^2).~~
            # [RETRACTED 2026-08-12 -- SUPERSEDED-BY: #1904] That measurement showed the two
            # implementations approach the SAME LIMIT, which is a statement about their difference
            # and not about either being right. The residual does NOT own this condition: the ghost
            # is `u[-1] = u[0]`, a CELL-centred mirror on a NODE-centred grid, so the wall Laplacian
            # converges to HALF the true value -- 0.4959 / 0.4990 / 0.49997 / 0.499984 at
            # Nx = 21 / 81 / 161 / 321, against 0.9918 -> 0.99997 for the node-centred reflection
            # `u[-1] = u[1]`. The wall equation is inconsistent, and this overwrite was compensating
            # for it: deleting it destroys a first-order boundary correction and makes the answer
            # measurably worse (L2 6-24%, wall node 1.1-3.2x). Fix #1904 first.
            # [RESOLVED 2026-10-03 -- #1935] The ghost now mirrors about the wall node, `u[-1] = u[1] + 2h g`, and
            # the wall Laplacian converges to the true value at order 2.00, so the residual's wall row carries
            # the condition consistently. The overwrite stays deleted (#1902).
            #
            # Issue #1685's point survives: on the HJB side NO_FLUX *is* du/dn = 0, so it must not
            # fall through to the `else` and raise. It is a distinct condition only on the FP side.
            pass
        elif left_type == BCType.ROBIN:
            # Issue #638: Robin BC enforcement: alpha*u + beta*du/dn = g
            # At left boundary, outward normal is -x, so du/dn = (u[0] - u[1])/dx
            # alpha*u[0] + beta*(u[0] - u[1])/dx = g
            # u[0]*(alpha + beta/dx) = g + beta*u[1]/dx
            # u[0] = (g + beta*u[1]/dx) / (alpha + beta/dx)
            denom = left_alpha + left_beta / dx
            if abs(denom) > 1e-14:
                u1 = U_n_current_newton_iterate[1]
                if backend is not None:
                    u1_val = u1.item() if hasattr(u1, "item") else float(u1)
                    new_val = (left_value + left_beta * u1_val / dx) / denom
                    U_n_current_newton_iterate[0] = backend.array([new_val])[0]
                else:
                    U_n_current_newton_iterate[0] = (left_value + left_beta * u1 / dx) / denom
        else:
            raise ValueError(
                f"Unsupported BC type '{left_type}' at left boundary for enforcement. "
                f"Supported types: DIRICHLET, NEUMANN, NO_FLUX, ROBIN."
            )

        # Right boundary - Issue #638: Use _get_bc_info_1d for Robin BC support
        right_type, right_value, right_alpha, right_beta = _get_bc_info_1d(bc, "right", current_time, problem.geometry)

        if right_type == BCType.DIRICHLET:
            # Dirichlet: Set boundary value directly
            if backend is not None:
                U_n_current_newton_iterate[-1] = backend.array([right_value])[0]
            else:
                U_n_current_newton_iterate[-1] = right_value
        elif right_type in (BCType.NEUMANN, BCType.NO_FLUX):
            # Deleted for the same reason as the left wall, and measured the same way: the residual
            # owns du/dn = 0 through its ghost padding, and ~~u[-1] = u[-2] + g*dx~~ overwrote the
            # converged value with a first-order restatement of it. See the left branch. (#1900)
            pass
        elif right_type == BCType.ROBIN:
            # Issue #638: Robin BC enforcement: alpha*u + beta*du/dn = g
            # At right boundary, outward normal is +x, so du/dn = (u[-1] - u[-2])/dx
            # alpha*u[-1] + beta*(u[-1] - u[-2])/dx = g
            # u[-1]*(alpha + beta/dx) = g + beta*u[-2]/dx
            # u[-1] = (g + beta*u[-2]/dx) / (alpha + beta/dx)
            denom = right_alpha + right_beta / dx
            if abs(denom) > 1e-14:
                u_m2 = U_n_current_newton_iterate[-2]
                if backend is not None:
                    u_m2_val = u_m2.item() if hasattr(u_m2, "item") else float(u_m2)
                    new_val = (right_value + right_beta * u_m2_val / dx) / denom
                    U_n_current_newton_iterate[-1] = backend.array([new_val])[0]
                else:
                    U_n_current_newton_iterate[-1] = (right_value + right_beta * u_m2 / dx) / denom
        else:
            raise ValueError(
                f"Unsupported BC type '{right_type}' at right boundary for enforcement. "
                f"Supported types: DIRICHLET, NEUMANN, NO_FLUX, ROBIN."
            )

    return U_n_current_newton_iterate


def solve_hjb_system_backward(
    M_density_from_prev_picard: np.ndarray,  # M_k in notebook
    U_final_condition_at_T: np.ndarray,
    U_from_prev_picard: np.ndarray,  # U_k in notebook
    problem: MFGProblem,
    max_newton_iterations: int | None = None,
    newton_tolerance: float | None = None,
    backend: BaseBackend | None = None,
    volatility: float | np.ndarray | None = None,  # the SDE volatility, not the diffusion
    use_upwind: bool = True,  # Use the upwind momentum (True) or central (False)
    bc: BoundaryConditions | None = None,  # Boundary conditions (Issue #542 fix)
    domain_bounds: np.ndarray | None = None,  # Domain bounds for BC
    bc_values: dict[str, float] | None = None,  # Issue #574: Per-boundary BC values
    source_term: Callable | None = None,  # MMS verification: S(t, x_grid) -> values
    cross_density=None,  # Issue #1071: stacked (Nt+1, K*Nx) cross-density trajectory (lock-faithful)
    failures: list[InnerSolveFailure] | None = None,  # Issue #1878: collects every step that does not converge
    numerical_hamiltonian: NumericalHamiltonian = DEFAULT_NUMERICAL_HAMILTONIAN,  # Issue #2313
    on_failure: str = "raise",  # #2644: the owner's policy for a step that does not converge; "record" needs failures
    volatility_kind: str | None = None,  # #2378 part 2a: 'field' for an array; a tensor is refused in 1-D
    constraint: ConstraintProtocol | None = None,  # Issue #2036: projected onto after each step's Newton solve
) -> np.ndarray:
    """
    Solve HJB system backward in time using Newton's method.

    Args:
        M_density_from_prev_picard: Density from previous Picard iteration
        U_final_condition_at_T: Terminal condition for value function
        U_from_prev_picard: Value function from previous Picard iteration
        problem: MFG problem instance
        max_newton_iterations: Maximum Newton iterations (new parameter name)
        newton_tolerance: The inner stop's relative tolerance, rtol in `hjb_step_threshold`'s bound (#1885); None
            is ``DEFAULT_NEWTON_TOLERANCE``
        bc_values: Per-boundary Neumann BC values (Issue #574):
            {"x_min": gradient_left, "x_max": gradient_right}
            Default: None (standard BC with 0 gradient).
        constraint: A variational-inequality constraint K (Issue #591). Each step's Newton solution is
            projected onto K before the next, earlier step uses it, so the obstacle propagates backward
            through the sweep. The terminal slice is the caller's and is neither projected nor
            checked: the caller must pass one inside K. `HJBFDMSolver.solve_hjb_system` checks it
            and refuses one outside (Issue #2036).
    """
    volatility, volatility_kind = resolve_volatility_override(
        volatility, volatility_kind, problem=problem, consumer="1-D HJB-FDM (solve_hjb_system_backward)"
    )
    if volatility_kind == "tensor":
        raise NotImplementedError(
            "The 1-D HJB-FDM solve reads a scalar or per-point field volatility, and this one is a "
            "tensor (volatility_kind='tensor'); a 1-D volatility is a scalar or a field (#2378)."
        )
    _checked_step_policy(on_failure, failures, "solve_hjb_system_backward")

    # Set defaults if still None
    if max_newton_iterations is None:
        max_newton_iterations = DEFAULT_NEWTON_MAX_ITERATIONS
    newton_tolerance = checked_inner_tolerance(newton_tolerance, "newton_tolerance", "solve_hjb_system_backward")
    bc = bound_to(bc, problem.geometry)  # once per solve, so no step copies it

    Nt = problem.Nt + 1
    Nx = problem.geometry.get_grid_shape()[0]

    # The terminal row is read before any work, and refused if not finite (#2975); HJBFDMSolver's door, which calls
    # this, refuses it already, and a direct call meets the same rule. The density is judged by the step that reads it,
    # and U_from_prev_picard is not read by the 1-D step.
    refuse_a_non_finite_read(
        "solve_hjb_system_backward", "its entry", {"U_terminal": to_numpy(U_final_condition_at_T, backend)}
    )

    # Use backend.zeros() instead of xp.zeros() to ensure correct device
    if backend is not None:
        U_solution_this_picard_iter = backend.zeros((Nt, Nx))
    else:
        U_solution_this_picard_iter = np.zeros((Nt, Nx))  # U_new in notebook
    if Nt == 0:
        return U_solution_this_picard_iter

    backend_aware_assign(U_solution_this_picard_iter, (Nt - 1, slice(None)), U_final_condition_at_T, backend)

    if Nt == 1:
        return U_solution_this_picard_iter

    for n_idx_hjb in range(Nt - 2, -1, -1):  # Solves for U_solution_this_picard_iter at t_idx_n = n_idx_hjb
        U_n_plus_1_current_picard = U_solution_this_picard_iter[n_idx_hjb + 1, :]

        # Backend-aware nan/inf checking
        if has_nan_or_inf(U_n_plus_1_current_picard, backend):
            backend_aware_assign(
                U_solution_this_picard_iter, (n_idx_hjb, slice(None)), U_n_plus_1_current_picard, backend
            )
            continue

        # BUG #7 FIX: Use M at the same time index as we're solving for U
        # Previously used M[n+1], now correctly uses M[n] to match HJB equation structure
        M_n_prev_picard = M_density_from_prev_picard[n_idx_hjb, :]  # M_k[n] - FIXED from n_idx_hjb+1

        # Issue #1071: index the stacked cross-density trajectory at the SAME integer timestep as
        # the own density above (n_idx_hjb) — an honest integer row-pick (no reverse-engineered
        # round(t/dt)), consistent with M_density's own indexing. None => single-population.
        cross_density_at_n = cross_density[n_idx_hjb, :] if cross_density is not None else None

        U_n_prev_picard = U_from_prev_picard[n_idx_hjb, :]  # U_k[n] from notebook

        # Extract or evaluate diffusion using CoefficientField abstraction (Issue #1412: route
        # through the single-source factory so a None override falls back to the problem's
        # volatility as supplied). dimension=1: 1D path.
        diffusion = problem.get_diffusion_coefficient_field(override=volatility, field_name="volatility", dimension=1)
        grid = get_spatial_grid(problem)
        volatility_at_n = diffusion.evaluate_at(
            timestep_idx=n_idx_hjb, grid=grid, density=M_n_prev_picard, dt=problem.dt
        )

        # Compute current time for time-dependent BCs
        current_time = n_idx_hjb * problem.dt

        # Evaluate source term at current timestep (if provided)
        if source_term is not None:
            x_grid = problem.geometry.get_spatial_grid()  # (Nx, d) ndarray
            source_at_n = evaluate_solver_source(
                source_term, t=current_time, x=x_grid, dimension=problem.dimension
            ).ravel()
        else:
            source_at_n = None

        U_new_n = solve_hjb_timestep_newton(
            U_n_plus_1_current_picard,  # U_new[n+1]
            U_n_prev_picard,  # U_k[n] (for Jacobian)
            M_n_prev_picard,  # M_k[n] - FIXED: now uses correct time index
            problem,
            max_newton_iterations=max_newton_iterations,
            newton_tolerance=newton_tolerance,
            t_idx_n=n_idx_hjb,
            backend=backend,  # Pass backend for acceleration
            volatility_at_n=volatility_at_n,  # the volatility at t_n
            use_upwind=use_upwind,  # Pass advection scheme flag
            bc=bc,  # Pass BC for Issue #542 fix
            domain_bounds=domain_bounds,
            current_time=current_time,
            bc_values=bc_values,  # Issue #574: Per-boundary BC values
            source_term=source_at_n,
            source_callable=source_term,
            cross_density_at_n=cross_density_at_n,  # Issue #1071
            failures=failures,
            on_failure=on_failure,
            numerical_hamiltonian=numerical_hamiltonian,
        )
        if constraint is not None:
            U_new_n = constraint.project(U_new_n)
        backend_aware_assign(U_solution_this_picard_iter, (n_idx_hjb, slice(None)), U_new_n, backend)

        # Check for NaN introduction during Newton step
        if has_nan_or_inf(U_solution_this_picard_iter[n_idx_hjb, :], backend) and not has_nan_or_inf(
            U_n_plus_1_current_picard, backend
        ):
            logger.warning("U_solution became NaN after Newton step for t_idx_n=%d", n_idx_hjb)

    return U_solution_this_picard_iter
