from __future__ import annotations

import math
import numbers
from abc import abstractmethod
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sparse

from mfgarchon.alg.base_solver import BaseNumericalSolver, InnerSolveRecord, SchemeFamily
from mfgarchon.core.hamiltonian import HEvalState, _population_rows, checked_control
from mfgarchon.types.callable_protocols import CallableRefusedError, coordinate_tuple, evaluate_solver_source
from mfgarchon.types.repeated_nodes import WRITE_IT_PERIODIC, ends_compared
from mfgarchon.utils.exceptions import InnerSolveFailure, report_inner_failure
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read, run_a_naming_read
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility
from mfgarchon.utils.validation.functions import compares_the_ends_of_a_periodic_axis

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import ArrayLike

    from mfgarchon.core.mfg_problem import CouplingBinding
    from mfgarchon.geometry.boundary import BoundaryConditions, ConstraintProtocol
    from mfgarchon.types.callable_protocols import BoundCallable

from mfgarchon.geometry.boundary import pad_array_with_ghosts
from mfgarchon.geometry.boundary.applicator_fdm import a_row_reads_u_itself, dirichlet_wall_rows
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
    from mfgarchon.config import BaseConfig
    from mfgarchon.core.mfg_problem import MFGProblem, SpatialMeasure


# The Newton solvers' default step budget.
DEFAULT_NEWTON_MAX_ITERATIONS: int = 30
#: The inner stop's default relative tolerance.
DEFAULT_NEWTON_TOLERANCE: float = 1e-6
#: kappa in the inner stop's arithmetic floor (`hjb_step_threshold`).
ARITHMETIC_FLOOR_FACTOR: float = 100.0


def checked_inner_budget(budget: object, name: str, solver: str, minimum: int = 1) -> int:
    """An inner iteration's budget, a number of steps: an integer (a ``numbers.Integral`` that is not a bool) of at
    least ``minimum``, or refused by name. A solver's minimum is 1: a budget of 0 takes no step, so it would hand
    the starting value back as the step's answer, or fail every step by construction. The module-level Newton
    step's is 0, where a budget of 0 measures and reports its starting iterate.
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
    """An inner HJB solve's relative tolerance, the rtol of `hjb_step_threshold`: None takes
    ``DEFAULT_NEWTON_TOLERANCE``, and anything but a finite number greater than 0 is refused by name.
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
    """Report an HJB inner nonlinear solve that stopped without a root, by
    ``mfgarchon.utils.exceptions.report_inner_failure``.

    An HJB solver whose iteration exhausts its budget in a step hands the failure here, so the caller gets one answer in
    one channel: a ``ConvergenceError`` under "raise", or a record and one ``RuntimeWarning`` under "record". n-D
    HJB-FDM raises by itself where Newton raised, and warns by itself when it falls back. The minimisations at each node
    of HJBSemiLagrangianSolver do not come here.
    """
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
    """Refuse by name, at the entry of a module-level Newton function, a policy that is not "raise" or "record", and a
    "record" with no failures list to record into."""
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
    """``(backward, forward)`` differences of a 1D array, with the same ghost padding the gradient uses.

    Both are affine in ``U_array``, so the analytic Jacobian can extract their bands; the upwind momentum and its
    derivatives are then functions of these two arrays alone. ``periods`` is ``periodic_axes`` of the grid: a
    periodic axis wraps, and ``bc`` governs the faces of the others.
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
    The gradient of a whole 1-D array, by differences over ghost cells that hold the boundary condition.

    Args:
        U_array: Values of shape (Nx,)
        Dx: Grid spacing
        bc: Boundary conditions of a face that is not periodic. None governs no face, so the axis must be periodic.
        upwind: If True, the upwind momentum of ``numerical_hamiltonian``; otherwise the central gradient
        time: The time a time-dependent boundary value is read at
        numerical_hamiltonian: ``"engquist_osher"`` (default) or ``"rouy_tourin"``; read only when ``upwind``
        periods: ``periodic_axes`` of the grid; a periodic axis wraps

    Returns:
        du/dx at each point, of shape (Nx,)
    """
    Nx = len(U_array)
    if Nx <= 1:
        return np.zeros(Nx)

    # `Dx` is handed on because an inhomogeneous Neumann ghost holds g times a multiple of the spacing.
    u_work = pad_array_with_ghosts(U_array, bc, ghost_depth=1, time=time, spacing=Dx, periods=periods)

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
    The Laplacian of a whole 1-D array, by `laplacian_with_bc`, whose ghost cells hold the boundary condition.

    Args:
        U_array: Values of shape (Nx,)
        Dx: Grid spacing
        bc: Boundary conditions of a face that is not periodic. None governs no face, so the axis must be periodic.
        domain_bounds: Not read
        time: The time a time-dependent boundary value is read at
        periods: ``periodic_axes`` of the grid; a periodic axis wraps

    Returns:
        d²u/dx² at each point, of shape (Nx,)
    """
    Nx = len(U_array)
    if Nx <= 1:
        return np.zeros(Nx)

    return laplacian_with_bc(U_array, [Dx], bc=bc, time=time, periods=periods)


def _get_bc_info_1d(
    bc: BoundaryConditions,
    side: str,
    time: float | None = None,
    geometry: Any = None,
) -> tuple:
    """
    The boundary condition that governs one end of a 1-D grid.

    It is that of `BoundaryConditions.segment_for_face`, the segment the residual's ghost cells impose, so the write
    after the Newton solve and the residual read one condition.

    Args:
        bc: Boundary conditions object
        side: "left" or "right"
        time: The time a time-dependent value is read at
        geometry: The solver's grid, on which a region or sdf_region placement is decided

    Returns:
        ``(bc_type, value, alpha, beta)``, for a Robin condition ``alpha u + beta du/dn = value``. For any other type
        alpha and beta are 1.0 and 0.0, and mean nothing.
    """
    from mfgarchon.geometry.boundary.types import BCType, BoundaryFace, segment_robin_coefficients, segment_value

    target_face = BoundaryFace(0, "min" if side == "left" else "max")
    where = f"the 1-D HJB boundary read of face {target_face.to_string()}"
    seg = bc.segment_for_face(target_face, geometry)
    value = segment_value(seg, t=time, time_keyword="time", x=None, where=where)
    alpha, beta = segment_robin_coefficients(seg, where=where) if seg.bc_type == BCType.ROBIN else (1.0, 0.0)
    return seg.bc_type, value, alpha, beta


class BaseHJBSolver(InnerSolveRecord, BaseNumericalSolver):
    """Base class for Hamilton-Jacobi-Bellman equation solvers."""

    _scheme_family = SchemeFamily.GENERIC

    # A subclass whose `solve_hjb_system` takes **kwargs must name these two parameters. **kwargs would take either one
    # with no error, and the solve would ignore what the caller asked for. A solver that cannot honour one still names
    # it and raises NotImplementedError inside. The check runs when the class is defined.
    # Other parameters are not checked: a solver may give `M_density` another name.
    _GUARDED_PARAMETERS = ("source_term", "volatility")

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        import inspect as _inspect

        own = cls.__dict__.get("solve_hjb_system")
        if own is None:
            return
        if _inspect.isfunction(own):  # a staticmethod is handed no solver
            type.__setattr__(cls, "solve_hjb_system", compares_the_ends_of_a_periodic_axis(own))
        params = _inspect.signature(own).parameters
        if not any(p.kind is _inspect.Parameter.VAR_KEYWORD for p in params.values()):
            # Without **kwargs, a parameter the solver does not name raises TypeError where it is passed.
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

    def _inner_solve_failed(self, failure: InnerSolveFailure) -> None:
        """Report an inner solve that stopped without a root, under this solver's policy."""
        report_inner_solve_failure(
            failure,
            policy=self.on_inner_failure,
            record=getattr(self, "_inner_solve_failures", None),
            solver=type(self).__name__,
        )

    def coupling_binding(self) -> CouplingBinding | None:
        """``Model.coupling_cost`` bound on this solver's own points and weights, or None.

        None by default: the solver evaluates the solved problem's own binding, on its grid
        (`coupling_binding_for`). A solver that integrates on its own points and weights binds the cost of the
        problem it was built from there, as HJB-FEM P1 does on its dofs.

        It is read off a grid only: on a grid the solved problem's own binding is read, whatever this returns. The
        couplers built on ``BaseCouplingIterator``, ``MultiPopulationIterator`` and the standalone ``solve()`` hand
        it to ``compose_hjb_source``; off a grid, a declared cost with no binding of its own is refused there.
        """
        return None

    def terminal_binding(self) -> CouplingBinding | None:
        """``Model.terminal_coupling`` bound on this solver's own points and weights, or None.

        None by default, as `coupling_binding` is, and read where it is: off a grid, by the couplers that hand
        `coupling_binding` to ``compose_hjb_source``, which hand this to ``problem.terminal_value``.
        """
        return None

    def __init__(self, problem: MFGProblem, config: BaseConfig | None = None) -> None:
        # Without a config, an empty one.
        if config is None:
            config = type("MinimalConfig", (), {})()

        super().__init__(problem, config)
        self.hjb_method_name = "BaseHJB"

        self._validate_problem_compatibility()

    def _validate_problem_compatibility(self) -> None:
        """
        Validate that this solver is compatible with the problem.

        It asks the problem's `validate_solver_type`, and does nothing for a problem that has none.
        """
        try:
            # Get solver type identifier from subclass
            solver_type = self._get_solver_type_id()
            if solver_type is not None:
                self.problem.validate_solver_type(solver_type)
        except AttributeError:
            # The problem has no validate_solver_type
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
            "HJBGFDMSolver": "gfdm",
            "HJBNetworkSolver": "network_solver",
            "HJBDGMSolver": "dgm",
            "HJBPINNSolver": "pinn",
        }
        return type_mapping.get(class_name)

    def _hamiltonian_control_cost(self):
        """The control cost that the problem's Hamiltonian holds, a ``ControlCostBase`` with ``.lambda_``,
        ``.optimal_control(p)``, ``.dp(p)`` and ``.evaluate(p)``.

        Raises:
            ValueError: The problem carries no Hamiltonian, or one that holds no control cost. There is then no
                weight to read, and none is assumed.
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
        """The control cost's weight ``lambda``, for a Hamiltonian as the library ships it.

        The cost's ``lambda_`` stands for the control's scale only where the cost is known to be the Hamiltonian's:
        a ``SeparableHamiltonian`` or ``QuadraticMFGHamiltonian`` and a ``QuadraticControlCost`` exactly as the
        library ships them, which ``why_the_drift_is_not_the_control_costs`` decides. Any other Hamiltonian is
        refused, since its own methods may describe another one, and the cost's answer would then be returned with
        no error.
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

    def solve(self) -> np.ndarray:
        """
        Solve the HJB equation alone, against a frozen density: the uniform ``m = 1 / |Omega|`` at every time.

        That is the problem without a population only where the coupling vanishes at that density. Otherwise H is
        evaluated at it, and a terminal coupling's derivative is added to u(T) at it. For the mean field game use
        ``problem.solve()`` or a coupling iterator, which call ``solve_hjb_system()`` with the Fokker-Planck density.

        Returns:
            The value function u(t, x), of shape (Nt+1, *spatial_shape)

        Raises:
            NotImplementedError: The problem declares an HJB source (`hjb_source_fields`: ``source_term_hjb``,
                ``nonlocal_operator``, a ``coupling_cost``), which this entry has no route for; the message names the
                routes that do. A coupling cost this solver does not bind is refused for that instead.

        Example:
            >>> from mfgarchon import MFGProblem
            >>> from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
            >>> from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
            >>> from mfgarchon.core.mfg_components import MFGComponents
            >>> from mfgarchon.geometry import TensorProductGrid
            >>> from mfgarchon.geometry.boundary import no_flux_bc
            >>> grid = TensorProductGrid(
            ...     bounds=[(0.0, 1.0)], Nx_points=[101], boundary_conditions=no_flux_bc(dimension=1)
            ... )
            >>> components = MFGComponents(
            ...     hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0)),
            ...     u_terminal=lambda x: (x[0] - 0.5) ** 2,
            ...     m_initial=lambda x: 1.0,
            ... )
            >>> problem = MFGProblem(geometry=grid, components=components, T=1.0, Nt=50, volatility=0.2)
            >>> HJBFDMSolver(problem).solve().shape
            (51, 101)
        """
        Nt_points = self.problem.Nt + 1  # Nt intervals

        spatial_shape = self.problem.geometry.get_grid_shape()  # points per axis
        bounds = self.problem.geometry.get_bounds()

        volume = 1.0
        for dim in range(len(spatial_shape)):
            volume *= bounds[1][dim] - bounds[0][dim]

        full_shape = (Nt_points, *spatial_shape)
        m_uniform = np.ones(full_shape) / volume

        # u(T) at the frozen density: a terminal coupling adds its derivative there
        U_terminal = self.problem.terminal_value(
            m_uniform[-1], binding=self.terminal_binding(), reader=f"{type(self).__name__}.solve"
        )

        # The guess: the terminal value at every time
        U_prev_picard = np.tile(U_terminal, (Nt_points,) + (1,) * len(spatial_shape))

        # This entry passes no source, so a problem that declares one is refused. The test is what the composition's
        # owner would compose, not a second list of fields. The source is not composed here, since a nonlocal term would
        # read the guess and not the solution, where a coupled loop composes it again every sweep.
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
            # The names are for the message only; the test above decides, so a field the owner learns to compose is
            # refused even before it is named here.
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

        return self.solve_hjb_system(m_uniform, U_terminal, U_prev_picard)

    def validate_solution(self) -> dict[str, float]:
        """Return 0.0 under each name. Nothing is measured."""
        return {
            "hjb_residual": 0.0,
            "boundary_error": 0.0,
            "terminal_condition_error": 0.0,
        }

    def discretize(self) -> None:
        """Do nothing. A subclass may override it to set its discretization up."""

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
        Solve the HJB equation backward from ``U_terminal``, given the density at every time.

        The equation is

            -∂u/∂t + H(x, ∇u, m, t) - (σ²/2) Δu = S(t, x),    u(T, x) = U_terminal(x)

        with S the optional ``source_term``, 0 by default. A coupled solve puts there what the problem adds to the
        equation, such as a nonlocal operator, regime-switching terms or a coupling cost.

        Args:
            M_density: The density m(t, x) at the Nt + 1 time levels. Step n, from t_{n+1} to t_n, reads level n + 1
                (`density_the_hjb_step_reads`).
            U_terminal: The terminal value u(T, x)
            U_coupling_prev: The value function of the previous sweep, or a guess. Not every solver reads it.
            volatility: Overrides the problem's volatility. It is the volatility σ or Σ, not the diffusion σ²/2. None
                uses problem.volatility with the problem's kind; a float is a constant isotropic σ; an array needs
                volatility_kind; a callable σ(t, x, m) is read per point.
            volatility_kind: "field" (one σ per point) or "tensor" (a (d, k) noise matrix) for an array.
            source_term: S(t, x). Read by the names it declares, of t and x, with x a coordinate tuple; it returns one
                value per point, of shape (N,) or the grid's, or a constant. It enters the residual as
                ``F(u) = (u - u_next)/dt + H - (σ²/2) Δu - S``.

        Returns:
            The value function u(t, x) at the Nt + 1 time levels.

        Note:
            The HJB and the FP solver of one coupled solve must read the same volatility; `assert_paired_solver_sigma`
            refuses a pair shown to differ.
        """


def _volatility_at_n(problem: Any, volatility_at_n: float | np.ndarray | None) -> float | np.ndarray:
    """The volatility an HJB assembly uses at t_n: ``volatility_at_n``, or the problem's own.

    A scalar or per-point array is used as is. A callable problem volatility needs a time and a density to
    evaluate, which only the per-timestep driver has, so it is refused here rather than replaced by one number.
    """
    sigma = problem.volatility if volatility_at_n is None else volatility_at_n
    if callable(sigma):
        raise NotImplementedError(
            "The HJB assembly needs the volatility evaluated at t_n (volatility_at_n); the problem's "
            "volatility is a callable, which the per-timestep driver evaluates and passes in (#2376)."
        )
    return sigma


def compute_hjb_residual(
    U_n_current_newton_iterate: np.ndarray,  # u^n, the iterate
    U_n_plus_1_from_hjb_step: np.ndarray,  # u^{n+1}
    M_density_at_n_plus_1: np.ndarray,
    problem: MFGProblem,
    volatility_at_n: float | np.ndarray | None = None,  # SDE volatility at t_n, not the diffusion
    use_upwind: bool = True,  # the upwind momentum, else the central one
    bc: BoundaryConditions | None = None,
    domain_bounds: np.ndarray | None = None,  # not read
    current_time: float = 0.0,  # the time H and a boundary value are read at
    bc_values: dict[str, float] | None = None,  # not read
    source_term: np.ndarray | None = None,  # S at t_n, one value per node
    source_callable: Callable | None = None,  # what source_term was evaluated from, to name a non-finite part
    cross_density_at_n: np.ndarray | None = None,  # one row per population, stacked
    numerical_hamiltonian: NumericalHamiltonian = DEFAULT_NUMERICAL_HAMILTONIAN,
    name_a_non_finite_term: bool = False,  # set at a failed step's start state
    hjb_step: int | None = None,  # the step, which the naming read hands the composed source
) -> np.ndarray:
    Nx = problem.geometry.get_grid_shape()[0]
    dx = problem.geometry.get_grid_spacing()[0]
    dt = problem.dt
    bc = bound_to(bc, problem.geometry)  # no copy inside a Newton step, which hands a bound BC
    periods = wrapped_axes(bc, problem.geometry)

    sigma = _volatility_at_n(problem, volatility_at_n)

    Phi_U = np.zeros(Nx)

    if not np.all(np.isfinite(U_n_current_newton_iterate)):
        return np.full(Nx, np.nan)

    if abs(dt) < 1e-14:
        if not np.allclose(U_n_current_newton_iterate, U_n_plus_1_from_hjb_step, rtol=1e-9, atol=1e-9):
            pass
    else:
        time_deriv_term = (U_n_current_newton_iterate - U_n_plus_1_from_hjb_step) / dt
        if not np.all(np.isfinite(time_deriv_term)):
            Phi_U[:] = np.nan
            return Phi_U
        Phi_U += time_deriv_term

    if Nx > 1:
        U_xx = _compute_laplacian_1d(
            U_n_current_newton_iterate,
            dx,
            bc=bc,
            domain_bounds=domain_bounds,
            time=current_time,
            periods=periods,
        )
        if not np.all(np.isfinite(U_xx)):
            Phi_U[:] = np.nan
            return Phi_U

        Phi_U += -diffusion_from_volatility(sigma, kind="field") * U_xx

    precomputed_grad = _compute_gradient_array_1d(
        U_n_current_newton_iterate,
        dx,
        bc=bc,
        upwind=use_upwind,
        time=current_time,
        numerical_hamiltonian=numerical_hamiltonian,
        periods=periods,
    )

    H_class = problem.hamiltonian_class
    x_grid = problem.geometry.get_spatial_grid()  # (Nx, 1)
    # The population's own density is m, in a multi-population solve too. The stacked cross-density goes beside it, one
    # row per population, and only a density term that declares that slot reads it; with no stack, a term reads the own
    # row.
    m_grid = np.asarray(M_density_at_n_plus_1, dtype=float)  # (Nx,)
    cross_grid = (
        None
        if cross_density_at_n is None
        else _population_rows(cross_density_at_n, m_grid.size, "compute_hjb_residual")
    )
    p_grid = precomputed_grad.reshape(-1, 1)  # (Nx, 1)

    H_values = H_class.evaluate_H(
        HEvalState(x=x_grid, p=p_grid, m=m_grid, t=current_time, cross_density=cross_grid)
    ).ravel()

    # A row is NaN where H or the gradient is not finite
    nan_mask = np.isnan(Phi_U) | np.isnan(precomputed_grad) | ~np.isfinite(H_values)
    Phi_U[~nan_mask] += H_values[~nan_mask]
    Phi_U[nan_mask & ~np.isnan(Phi_U)] = np.nan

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
            hjb_step=hjb_step,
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
    hjb_step: int | None = None,
) -> None:
    """Name the non-finite value that made a Newton step fail, at the step's start state.

    A row the residual keeps, its Dirichlet rows imposed, that is non-finite at the start state comes from a value
    the step read there. The first such value is named, in the order the residual assembles them, each re-read as
    the residual reads it:

    - the volatility of the diffusion term, a number or one per row;
    - the terms of H that read x alone: the wall (`wall_values`), then each potential H holds
      (`_hamiltonian_terms_at`);
    - the density handed to the step, and the population rows beside it, where they entered H's value
      (`_a_handed_density_that_entered`): a density H does not read at that row is discarded there, and not named;
    - the density terms H holds (`_hamiltonian_density_terms_at`), then H's value itself, which is what an own
      ``__call__`` gives;
    - the source, by its part when it is the problem's composed source and ``hjb_step`` says which step reads it
      (`ComposedHJBSource.parts`), else as ``source_term``.

    The first value non-finite at a row the residual keeps is named at the first such row, with its (t, x, p, m). A
    part that returns one number holds at every row. A row non-finite with every read finite is left to the Newton
    step's policy. Each read is run through `run_a_naming_read`, one at a time: one that fails with a computation's
    error is not named, and the order goes on.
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
        if isinstance(source_callable, ComposedHJBSource) and hjb_step is not None:
            # Read as the step read the sum: `evaluate_solver_source` calls a closure the library composed with the
            # solver's own x and its step.
            parts = run_a_naming_read(lambda: source_callable.parts(current_time, x_grid, hjb_step=hjb_step)) or {}
            refuse({name: partial(at_bad_rows, value) for name, value in parts.items()})
        refuse({"source_term": lambda: _per_row(source_values, n)[bad]})


def _a_handed_density_that_entered(
    evaluate: Callable[[np.ndarray, np.ndarray | None], Any],
    m_rows: np.ndarray,
    cross_rows: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """The density handed to a step, and the population rows beside it (``cross_rows``, one row per population), at
    the rows where a value the step computed from them is non-finite, kept non-finite only where they entered that
    value.

    ``evaluate(m, cross)`` is the value at those rows. It is finite with both given a finite density in place of a
    non-finite one (1.0) where the handed densities are the cause; then the density is named where the value with
    only the populations' rows replaced is still non-finite, and the populations' rows where the value with only
    the density replaced is. Elsewhere the entry is 0.0: a density the value does not read at that row is
    discarded, and not named. Each evaluation is a naming read (`run_a_naming_read`): one that fails with a
    computation's error leaves the test inconclusive, so nothing is named and the caller's order goes on."""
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
    """``value`` as ``n`` rows: a term that returns one number holds at every row."""
    flat = np.asarray(value, dtype=float).ravel()
    return np.full(n, flat[0]) if flat.size == 1 else flat


def _grid_points(x_grid: np.ndarray | list[np.ndarray], n: int) -> np.ndarray:
    """The ``n`` points of a geometry's grid, one row each: as `get_spatial_grid` hands an array of points, or, from a
    geometry that hands one array per axis, the rows of their columns."""
    if isinstance(x_grid, list):
        return np.column_stack([np.ravel(axis) for axis in x_grid]).reshape(n, -1)
    return np.asarray(x_grid, dtype=float).reshape(n, -1)


def _hamiltonian_terms_at(
    problem: MFGProblem,
    current_time: float,
    rows: tuple[np.ndarray, ...],
) -> dict[str, Callable[[], object]]:
    """The terms of H's value that read x alone, at the points ``rows`` (one array per axis), each a read for the
    naming to run, through the function H's evaluation reads it with: the wall (`wall_values`), then each potential
    H holds (`_read_of_the_potential`). The wall, which is composed into H's potential, is named as itself. A read
    is run only when the naming reaches it, so one that fails does not stop the others."""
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
    reads it (`_read_of_the_density`): with the population rows the step handed (``cross_rows``), else the own row.
    H's value is the caller's to add, read as it read it. A read is run only when the naming reaches it."""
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
    """``(index, g)`` for each 1-D wall node that carries a Dirichlet condition.

    A prescribed node has no PDE row: its equation is ``u_wall - g = 0``. The residual and the Jacobian both
    replace the wall row with it, so Newton's root already holds the condition and the write of ``g`` after the
    solve changes nothing. With the PDE row solved there and ``g`` written afterwards, the array returned would not
    be the root whose residual was measured.

    The rows are those of `dirichlet_wall_rows`, which the inner stop's PDE rows also read.
    """
    wall, values = dirichlet_wall_rows(bc, (n,), time, geometry)
    return [(int(idx), float(values[idx])) for idx in np.flatnonzero(wall)]


def _extract_bands(Nx: int, apply, label: str):
    """The bands of a linear operator, found by applying it to probe vectors. ``apply(vec)`` is that operator.

    Returns ``(sub, diag, sup, extras)``: ``sub[i] = L[i, i-1]``, ``diag[i] = L[i, i]``, ``sup[i] = L[i, i+1]``,
    and ``extras`` the entries outside the three bands as ``(row, column, value)``. On a periodic axis the operator
    is cyclic tridiagonal, and its wrap entries are in ``extras``.

    The Jacobian takes its stencils from here and writes none by hand, so its rows at the walls are those of the
    operator the residual applies: the no-flux Laplacian's first row is ``[-2, 2] / dx²``, which is not the
    interior stencil cut at the wall. A second statement of a stencil beside this one could disagree with the
    residual.

    Two tiers. Comb probes, which set every third column at once, recover a banded operator in a number of
    applications that does not grow with Nx. A control vector that no probe was built from decides whether that
    held. Where it did not, one probe per column gives the exact matrix of any linear operator. At Nx = 6 the comb
    has two adjacent columns and cannot separate them, so the second tier runs there for a banded operator too.

    Raises:
        ValueError: The second tier does not reproduce the control vector either: ``apply`` is not linear, and
            ``label`` names it.
    """

    def column(cols) -> np.ndarray:
        probe = np.zeros(Nx)
        probe[cols] = 1.0
        return apply(probe)

    def pack(columns, isolated) -> tuple:
        """The bands and the ``(row, column, value)`` entries outside them, from a map of column index to its column.

        Entries outside the bands are read only from the columns in `isolated`, those probed alone. A comb's
        response is nonzero near each of its teeth, so its far rows cannot be attributed to one of them. An
        operator that has such an entry in a comb's column fails the control vector, and the second tier runs.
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

    # A vector no probe was built from.
    check = np.linspace(-1.0, 1.0, Nx) + 0.37
    want = apply(check)
    scale = max(float(np.abs(want).max()), 1.0)

    # Tier 1: comb probes. The columns at both ends get their own probes: they hold the wrap entries, whose position
    # depends on the periodic convention, (0, Nx-1) with the end point excluded and (0, Nx-2) with it included, which a
    # TensorProductGrid uses.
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

    # Tier 2: one probe per column, exact for any linear operator.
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
    """The bands of the Laplacian that `compute_hjb_residual` applies, the wall rows included, extracted from that
    operator (`_extract_bands`). On a periodic axis the wrap entries come back as ``extras``.

    At a Dirichlet wall the row is the operator's own. `_with_the_walls_rows` replaces it with the identity's in
    the matrix.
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
    """The bands of ``d(p)/dU``, linearised at ``U``, with ``p`` the momentum the residual evaluates ``H`` at.

    Every operator here is extracted from the residual's own ghost-padded differences (`_extract_bands`), the wall
    rows included.

    The central gradient is affine in ``U`` and is extracted directly. The upwind momentum is not, but it is a
    function of two affine operators, the backward and forward differences (`_one_sided_differences_1d`)::

        d(p_i)/dU = (dp/da)_i * row_i(backward) + (dp/db)_i * row_i(forward)

    with ``(dp/da, dp/db)`` from `upwind_momentum_derivatives` at this ``U``. The residual's momentum comes from
    the same owner and the same two arrays, so the branch the Jacobian takes is the one the residual took. For
    ``engquist_osher``, whose rows at a local maximum use both differences, that is the exact Jacobian. Where
    ``rouy_tourin`` is not differentiable (``a+ = -b- > 0``) the derivatives pick one branch, an element of the
    Clarke Jacobian.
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
    # A wrap entry is zero on the branch that does not reach across it: row 0's forward difference reads U[1] and not
    # the wrap column. Such an entry is dropped, since it would change nnz and not the operator.
    band_scale = max(float(np.abs(np.concatenate([sub, diag, sup])).max()), 1.0)
    extras = [(i, j, v) for (i, j), v in sorted(merged.items()) if abs(v) > 1e-12 * band_scale]

    return sub, diag, sup, extras


def compute_hjb_jacobian(
    U_n_current_newton_iterate: np.ndarray,  # u^n, the iterate
    U_k_n_from_prev_picard: np.ndarray,  # not read
    M_density_at_n_plus_1: np.ndarray,
    problem: MFGProblem,
    volatility_at_n: float | np.ndarray | None = None,  # SDE volatility at t_n, not the diffusion
    use_upwind: bool = True,  # the upwind momentum, else the central one
    bc: BoundaryConditions | None = None,
    domain_bounds: np.ndarray | None = None,  # not read
    current_time: float = 0.0,  # the time H and a boundary value are read at
    cross_density_at_n: np.ndarray | None = None,  # one row per population, stacked
    numerical_hamiltonian: NumericalHamiltonian = DEFAULT_NUMERICAL_HAMILTONIAN,
) -> sparse.csr_matrix:
    Nx = problem.geometry.get_grid_shape()[0]
    dx = problem.geometry.get_grid_spacing()[0]
    dt = problem.dt
    bc = bound_to(bc, problem.geometry)  # no copy inside a Newton step, which hands a bound BC
    periods = wrapped_axes(bc, problem.geometry)

    sigma = _volatility_at_n(problem, volatility_at_n)

    U_n_np = np.asarray(U_n_current_newton_iterate)

    J_D = np.zeros(Nx)
    J_L = np.zeros(Nx)
    J_U = np.zeros(Nx)
    J_extras: list[tuple[int, int, float]] = []  # entries outside the three bands: a periodic axis's wrap

    if not np.all(np.isfinite(U_n_np)):
        return sparse.diags([np.full(Nx, np.nan)], [0], shape=(Nx, Nx)).tocsr()

    if abs(dt) > 1e-14:
        J_D += 1.0 / dt

    if Nx > 1:
        # Row i of -D L, with D = sigma^2/2 and L the Laplacian the residual applies, its wall rows included.
        _diffusion = diffusion_from_volatility(sigma, kind="field")
        _sub, _diag, _sup, _extras = _bc_laplacian_bands(Nx, dx, bc, current_time, periods)
        J_D += -_diffusion * _diag
        J_L += -_diffusion * _sub
        J_U += -_diffusion * _sup
        # The wrap entries of a periodic axis. An entry's diffusion is its row's: d(residual_i)/dU_j = -D_i L[i, j].
        _D_row = np.broadcast_to(np.asarray(_diffusion, dtype=float), (Nx,))
        J_extras += [(i, j, -float(_D_row[i]) * v) for i, j, v in _extras]

    # The Hamiltonian's part, by the chain rule: dH_i/dU_j = (dH/dp)_i (dp_i/dU_j)
    H_class = problem.hamiltonian_class
    precomputed_grad = _compute_gradient_array_1d(
        U_n_np,
        dx,
        bc=bc,
        upwind=use_upwind,
        time=current_time,
        numerical_hamiltonian=numerical_hamiltonian,
        periods=periods,
    )

    x_grid = problem.geometry.get_spatial_grid()  # (Nx, 1)
    # The own density is m, and the stacked cross-density goes beside it, as in compute_hjb_residual.
    m_grid = np.asarray(M_density_at_n_plus_1, dtype=float)  # (Nx,)
    cross_grid = (
        None
        if cross_density_at_n is None
        else _population_rows(cross_density_at_n, m_grid.size, "compute_hjb_jacobian")
    )
    p_grid = precomputed_grad.reshape(-1, 1)  # (Nx, 1)

    dH_dp = checked_control(
        H_class.evaluate_dp(HEvalState(x=x_grid, p=p_grid, m=m_grid, t=current_time, cross_density=cross_grid)),
        p_grid,
        reader="compute_hjb_jacobian",
        source=H_class,
        m=m_grid,
        method="evaluate_dp",
    )  # (Nx, 1)
    wall, _ = dirichlet_wall_rows(bc, (Nx,), current_time, problem.geometry)
    refuse_a_non_finite_dp(dH_dp, p_grid, m_grid, wall, current_time)
    dH_dp = dH_dp.ravel()

    # dp_i/dU_j is row i of the gradient operator the residual applies, the walls' rows included
    _g_sub, _g_diag, _g_sup, _g_extras = _advection_bands(
        U_n_np, dx, bc, current_time, use_upwind, numerical_hamiltonian, periods
    )
    J_D += dH_dp * _g_diag
    J_L += dH_dp * _g_sub
    J_U += dH_dp * _g_sup
    # An entry's weight is its row's, as in the diffusion part.
    J_extras += [(i, j, float(dH_dp[i]) * v) for i, j, v in _g_extras]

    # spdiags reads column k of each diagonal at index k, so the band of offset -1 is J_L moved up by one, and that of
    # offset 1 is J_U moved down by one: row k+1 of J_L holds d(residual_{k+1})/dU_k.

    J_L_for_spdiags = np.roll(J_L, -1) if Nx > 1 else J_L
    J_U_for_spdiags = np.roll(J_U, 1) if Nx > 1 else J_U

    diagonals_data = [J_L_for_spdiags, J_D, J_U_for_spdiags] if Nx > 1 else [J_D]
    offsets = [-1, 0, 1] if Nx > 1 else [0]

    try:
        Jac = sparse.spdiags(diagonals_data, offsets, Nx, Nx, format="csr")
    except ValueError:
        fallback_diag = np.ones(Nx) * (1.0 / dt if abs(dt) > 1e-14 else 1.0)
        Jac = sparse.diags([fallback_diag], [0], shape=(Nx, Nx)).tocsr()

    # The wrap entries do not fit the three diagonals. They are added outside the try, whose handler is for the bands'
    # shapes: a ValueError raised here must reach the caller, not replace the Jacobian with I/dt.
    if J_extras:
        Jac = Jac.tolil()
        for _i, _j, _v in J_extras:
            Jac[_i, _j] += _v
        Jac = Jac.tocsr()

    return _with_the_walls_rows(Jac, wall)


def _with_the_walls_rows(matrix: Any, wall: np.ndarray) -> sparse.csr_matrix:
    """``matrix`` with the identity's row at each node ``wall`` marks, whose equation is u - g = 0. What the matrix held
    there is dropped, a NaN included."""
    entries = sparse.coo_matrix(matrix, dtype=float)
    walls = np.flatnonzero(wall)
    kept = ~np.ravel(wall)[entries.row]
    rows = np.concatenate([entries.row[kept], walls])
    columns = np.concatenate([entries.col[kept], walls])
    return sparse.csr_matrix(
        (np.concatenate([entries.data[kept], np.ones(walls.size)]), (rows, columns)), shape=entries.shape
    )


def refuse_a_non_finite_dp(
    H_p: np.ndarray,
    p: np.ndarray,
    m: np.ndarray,
    dropped: np.ndarray,
    time: float,
    reader: str = "HJBFDMSolver's Newton step",
) -> None:
    """Refuse by name a ``dp`` that is NaN or infinite at a finite ``p``, where the matrix of ``reader`` reads it.

    ``H_p`` and ``p`` are (N, d). ``dropped`` marks the nodes whose rows the matrix does not take from ``dp``: the
    Dirichlet walls in HJB-FDM's Newton step, every boundary node in its linearised operator, none in the weak form,
    whose mass matrix hands each node's ``dp`` to its neighbours. HJB-FDM's step asks only where its residual is finite:
    where it is not, the step's own failure stands, and names what the residual read. The weak form's asks at its first
    correction, where ``p`` is 0."""
    bad = np.flatnonzero(~np.isfinite(H_p).all(axis=1) & np.isfinite(p).all(axis=1) & ~np.ravel(dropped))
    if bad.size:
        refuse_a_non_finite_read(
            reader,
            f"t={time:g}, p={p[bad[0]].tolist()}, m={m[bad[0]]:g}, the first of {bad.size} node(s). Return its value at "
            f"that p, or, where dp is a HamiltonianBase subclass's own, leave it out and the library differences H",
            {"the Hamiltonian's dp": H_p[bad[0]]},
        )


def projected_onto(constraint: ConstraintProtocol, u: np.ndarray, where: str) -> np.ndarray:
    """``u`` projected onto ``constraint``'s set, as HJB-FDM reads the constraint.

    A projection that is NaN or infinite at a node where ``u`` is finite read a non-finite obstacle there, and is
    refused by name. An obstacle that binds nowhere, -inf below or inf above, moves nothing and is not refused. A
    projection with two values at a node that a periodic axis repeats, where ``u`` has one, is refused too (#2336)."""
    # A copy, since a projection may write into the array it is given, and `u` is read again below and by the caller.
    projected = np.asarray(constraint.project(u.copy()), dtype=float)
    entered = np.where(np.isfinite(u), projected, 0.0)
    if not np.all(np.isfinite(entered)):
        node = tuple(int(i) for i in np.argwhere(~np.isfinite(entered))[0])
        refuse_a_non_finite_read(
            "HJBFDMSolver's projection onto the constraint",
            f"{where}, first at node {node}",
            {f"the obstacle of {type(constraint).__name__}": entered},
        )
    compared = ends_compared()
    if compared is not None:
        nodes = compared.nodes
        rows, given = np.reshape(projected, (nodes.count, -1)), np.reshape(u, (nodes.count, -1))
        apart = nodes.apart(rows, compared.size_of_u) & ~nodes.apart(given, compared.size_of_u)
        if apart.any():
            raise ValueError(
                f"{type(constraint).__name__} projects one value onto two values at one point ({where}): "
                f"{nodes.two_values(rows, apart)}. {WRITE_IT_PERIODIC}"
            )
    return projected


def matrix_of_a_callable(
    jacobian: BoundCallable,
    u: np.ndarray,
    m: np.ndarray,
    wall: np.ndarray,
    residual: Callable[[np.ndarray], np.ndarray],
    time: float,
) -> sparse.csr_matrix:
    """The Newton matrix that the caller's ``jacobian`` returns at the iterate ``u``, with the walls' rows the step's
    own.

    ``jacobian`` reads ``u`` and ``m`` as copies on the grid's shape. It returns a real (N, N) matrix, sparse or
    dense, its nodes in C order, and anything else is refused. A NaN or infinite entry in a row the step keeps is
    refused by name where ``residual``, the step's, is finite at ``u``; where it is not, the step's own failure
    stands.
    """
    n = np.size(u)
    given = jacobian(t=time, u=np.array(u, dtype=float), m=np.array(m, dtype=float))
    is_matrix = sparse.issparse(given) or isinstance(given, np.ndarray)
    if not is_matrix or given.shape != (n, n) or given.dtype.kind not in "biuf":
        returned = type(given).__name__ + (f" of shape {given.shape}, dtype {given.dtype}" if is_matrix else "")
        raise CallableRefusedError(
            f"HJBFDMSolver: jacobian {getattr(jacobian.fn, '__qualname__', jacobian.fn)!r} returned {returned}. It returns "
            f"a real matrix of shape ({n}, {n}), scipy.sparse or ndarray: one row per equation and one column per node, "
            f"in C order."
        )
    J = _with_the_walls_rows(given, wall)
    if not np.all(np.isfinite(J.data)) and np.all(np.isfinite(residual(u))):
        entries = J.tocoo()
        first = np.flatnonzero(~np.isfinite(entries.data))[0]
        refuse_a_non_finite_read(
            "HJBFDMSolver's Newton step",
            f"t={time:g}, row {entries.row[first]}, column {entries.col[first]}",
            {"an entry of the matrix that jacobian returned": entries.data[first]},
        )
    return J


def hjb_residual_norm(residual: np.ndarray, measure: SpatialMeasure) -> float:
    """The size of an HJB residual: the L2 norm of the problem's measure, over every row.

    The inner stops of HJB-FDM, HJB-GFDM and the weak forms compare it with `hjb_step_threshold`, and the line searches
    and step caps on those paths read the same measure, so a merit decreases the quantity the stop reads. The measure
    weighs a wall node with its half cell, and it needs no spacing.
    """
    return float(measure.l2_norm(residual))


def hjb_step_threshold(
    rtol: float,
    measure: SpatialMeasure,
    u_next: np.ndarray,
    residual_at_u_next: np.ndarray,
    pde_rows: np.ndarray | None,
    problem: MFGProblem,
) -> float:
    """The bound tau_n of the inner HJB stop on the step from U^{n+1} to U^n:

        tau_n = rtol (osc U^{n+1} + dt osc_P F_n(U^{n+1})) / T + kappa eps (||U^{n+1}|| + dt ||F_n(U^{n+1})||) /
        dt.

    ``residual_at_u_next`` is the step's residual F_n at U^{n+1}, and ``pde_rows`` the rows P that hold the PDE,
    the complement of those the path's boundary writer replaces (None for every row). The norm is ``measure``'s
    `l2_norm`, and ``osc`` its `l2_deviation`, ``osc_P`` in the measure restricted to P. dt and T are the problem's.

    The first term scales with U and no constant added to U changes it; the second is the arithmetic's floor, F's
    terms including U^n / dt, with eps double precision's and kappa `ARITHMETIC_FLOOR_FACTOR`. A step that solves
    for U less a constant hands U^{n+1} less it, so that the floor is its own arithmetic's (`level_of_a_step`).
    What the bound certifies is stated in CONVENTIONS, § *The measure*, *What a tolerance bounds*.
    """
    dt, horizon = float(problem.dt), float(problem.T)
    u = np.asarray(u_next, dtype=float)
    f = np.asarray(residual_at_u_next, dtype=float)
    relative = rtol * (measure.l2_deviation(u) + dt * measure.l2_deviation(f, rows=pde_rows)) / horizon
    floor = ARITHMETIC_FLOOR_FACTOR * np.finfo(float).eps * (measure.l2_norm(u) + dt * measure.l2_norm(f)) / dt
    return float(relative + floor)


def solved_to_rounding(
    rtol: float,
    measure: SpatialMeasure,
    residual: np.ndarray,
    residual_norm: float,
    matrix: sparse.csr_matrix,
    u: np.ndarray,
    u_next: np.ndarray,
    problem: MFGProblem,
) -> bool:
    """Whether ``u`` solves the step from U^{n+1}, ``u_next``, although `hjb_step_threshold` refuses it. With F the
    ``residual`` F_n(u), ||F|| its `hjb_residual_norm`, and J, ``matrix``, the derivative of F_n at u, both must hold:

        |F| <= kappa eps (|J| (|u| + |U^{n+1}|) + |J u - F|)  on every row,  and  ||F|| <= rtol osc(u) / T.

    The bound reads U^{n+1} and not u, so from a constant U^{n+1} to a wall's value it can be below the rounding of
    u's diffusion, which no iterate gets under (#3259). The first condition says that F is that rounding, with kappa
    `ARITHMETIC_FLOOR_FACTOR`: each row against the sizes of what it is computed from. The second is the bound's
    relative term, read on u.

    Neither is enough alone. Under a constant in u large enough, the first takes U^{n+1} for the answer. The second reads
    all rows in one norm, so it can pass a wall that does not hold, whose row has another unit, and it passes every row
    beside a value that is large in one place. Where rounding is above the second too, as where u has come to rest on a
    constant, the step stays reported.

    Read with the library's own matrix only. A caller's need not be F_n's derivative, and a large one would loosen the
    first condition.
    """
    if residual_norm > rtol * measure.l2_deviation(u) / float(problem.T):
        return False
    size, f, v = abs(matrix), np.ravel(residual), np.ravel(u)
    terms = size @ (np.abs(v) + np.abs(np.ravel(u_next))) + np.abs(matrix @ v - f)
    # The smallest normal number: far from a wall u can be so small that eps times it is 0
    return bool(np.all(np.abs(f) <= ARITHMETIC_FLOOR_FACTOR * np.finfo(float).eps * terms + np.finfo(float).tiny))


def walls_hold(
    rtol: float,
    threshold: float,
    measure: SpatialMeasure,
    u: np.ndarray,
    wall: np.ndarray,
    values: np.ndarray,
    problem: MFGProblem,
) -> tuple[bool, str]:
    """Whether ``u`` has the value g, ``values``, on each Dirichlet row, ``wall``; and where it has not, by how much, for
    a failure's report. With tau_n the ``threshold`` of `hjb_step_threshold`, and kappa `ARITHMETIC_FLOOR_FACTOR`:

        |u - g| <= (T tau_n + rtol osc(u)) / ||1|| + kappa eps |g|  on each of these rows.

    tau_n bounds a rate and grows like 1 / T, while a wall's row is a value, so over a short horizon an iterate can be
    within tau_n whose exit is wrong. T tau_n / ||1|| is the same tolerance as a value at a point: tau_n and osc are L2
    norms over the domain, and ||1|| is the norm of the constant 1. It is T and not dt, since a wall's value is set anew at
    each step, while the error of a PDE row adds up over the steps. Where U^{n+1} and the running cost are constant tau_n is
    rounding alone, which a damped fixed point takes long to reach on a wall, and the second term is for that. The third is
    the rounding of u - g.
    """
    if not np.any(wall):
        return True, ""
    g = values[wall]
    off = np.abs(u[wall] - g)
    rounding = ARITHMETIC_FLOOR_FACTOR * np.finfo(float).eps * np.abs(g)
    norm = float(problem.T) * threshold + rtol * measure.l2_deviation(u)
    missed = off > norm / measure.l2_norm(np.ones_like(u)) + rounding
    if not missed.any():  # or u is not finite, and then its residual is not either and decides
        return True, ""
    return False, f", with the last iterate {off[missed].max():.3e} off the value at a Dirichlet wall"


def level_of_a_step(
    residual: Callable[[np.ndarray], np.ndarray], u_next: np.ndarray, reads_u: ArrayLike, dt: float
) -> float:
    """The constant c that a Newton step takes out of u: it solves for U^n - c from U^{n+1} - c, and adds c to the answer.

    F_n reads u through its differences, apart from the time difference, so this is the same step. In doubles it is a
    better one: u is rounded at the size of its values, and the diffusion multiplies that rounding by up to 4 d D / h^2.
    The fixed point needs none: at its default relaxation it contracts only where 4 d D / h^2 is below about 1 / dt, and
    there the stop's floor, 100 eps ||u|| / dt, is above that rounding.

    c = c0 - dt mean(F_n(c0)) at the constant field c0, the mean of U^{n+1}: where no flux enters through the walls, c0
    less dt times the mean of H(x, 0, m) - S.
    c0 alone would leave in the unknown what the step adds to every node, dt times the running cost. F_n is read at a
    constant field because at U^{n+1} it holds H at that field's own gradient, which a steep one makes large.
    With no-flux or periodic walls and a monotone step, the comparison principle gives
    |U^n - c| <= osc(U^{n+1}) + dt osc(H(x, 0, m) - S), which no constant in U^{n+1} or in the running cost enters. A
    Neumann wall's flux adds a term that stays bounded as h goes to 0. The answer does not rest on that bound, since c is
    added back and the step's own stop decides.

    c is 0 where a row of F_n reads u itself, as a Dirichlet or a Robin wall's does: ``reads_u`` says so, for the step or
    row by row.
    """
    if np.any(reads_u):
        return 0.0
    c0 = float(np.mean(u_next))
    at_c0 = residual(np.full_like(u_next, c0, dtype=float))
    with np.errstate(over="ignore", invalid="ignore"):  # finite entries can overflow in their sum
        c = c0 - dt * float(np.mean(at_c0))
    return c if np.isfinite(c) else 0.0


def newton_hjb_step(
    U_n_current_newton_iterate: np.ndarray,  # u^n, the iterate
    U_n_plus_1_from_hjb_step: np.ndarray,  # u^{n+1}
    U_k_n_from_prev_picard: np.ndarray,  # not read
    M_density_at_n_plus_1: np.ndarray,
    problem: MFGProblem,
    volatility_at_n: float | np.ndarray | None = None,  # SDE volatility at t_n, not the diffusion
    use_upwind: bool = True,  # the upwind momentum, else the central one
    bc: BoundaryConditions | None = None,
    domain_bounds: np.ndarray | None = None,  # not read
    current_time: float = 0.0,  # the time H and a boundary value are read at
    bc_values: dict[str, float] | None = None,  # not read
    source_term: np.ndarray | None = None,  # S at t_n, one value per node
    source_callable: Callable | None = None,  # what source_term was evaluated from, to name a non-finite part
    cross_density_at_n: np.ndarray | None = None,  # one row per population, stacked
    numerical_hamiltonian: NumericalHamiltonian = DEFAULT_NUMERICAL_HAMILTONIAN,
    matrix_at: Callable[[np.ndarray], sparse.csr_matrix]
    | None = None,  # the matrix, in place of compute_hjb_jacobian's
    threshold: float = -np.inf,  # an iterate whose residual norm is within it is handed back, with a step norm of 0
    rtol: float = 0.0,  # the tolerance `solved_to_rounding` reads
) -> tuple[np.ndarray, float, float]:
    measure = problem.spatial_measure()

    if not np.all(np.isfinite(U_n_current_newton_iterate)):
        return U_n_current_newton_iterate, np.inf, np.inf

    residual_F_U = compute_hjb_residual(
        U_n_current_newton_iterate,
        U_n_plus_1_from_hjb_step,
        M_density_at_n_plus_1,
        problem,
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
    # The residual at the iterate handed in says whether it is a root. The norm of the step says only how far the
    # iterate moves.
    residual_norm = hjb_residual_norm(residual_F_U, measure)

    if not np.all(np.isfinite(residual_F_U)):
        return U_n_current_newton_iterate, np.inf, np.inf
    if residual_norm <= threshold:
        return U_n_current_newton_iterate, 0.0, residual_norm

    if matrix_at is not None:
        jacobian_J_U = matrix_at(U_n_current_newton_iterate)
    else:
        jacobian_J_U = compute_hjb_jacobian(
            U_n_current_newton_iterate,
            U_k_n_from_prev_picard,
            M_density_at_n_plus_1,
            problem,
            volatility_at_n,
            use_upwind,
            bc=bc,
            domain_bounds=domain_bounds,
            current_time=current_time,
            cross_density_at_n=cross_density_at_n,
            numerical_hamiltonian=numerical_hamiltonian,
        )
    if np.any(np.isnan(jacobian_J_U.data)) or np.any(np.isinf(jacobian_J_U.data)):
        return U_n_current_newton_iterate, np.inf, residual_norm
    if matrix_at is None and solved_to_rounding(
        rtol,
        measure,
        residual_F_U,
        residual_norm,
        jacobian_J_U,
        U_n_current_newton_iterate,
        U_n_plus_1_from_hjb_step,
        problem,
    ):
        return U_n_current_newton_iterate, 0.0, residual_norm

    delta_U = np.zeros_like(U_n_current_newton_iterate)
    l2_error_of_step = np.inf
    try:
        Nx = problem.geometry.get_grid_shape()[0]
        if not jacobian_J_U.nnz > 0 and Nx > 0:
            pass
        else:
            delta_U = sparse.linalg.spsolve(jacobian_J_U, -residual_F_U)

        if np.any(np.isnan(delta_U)) or np.any(np.isinf(delta_U)):
            delta_U = np.zeros_like(U_n_current_newton_iterate)
        else:
            l2_error_of_step = float(measure.l2_norm(delta_U))

    except (ValueError, RuntimeError) as e:
        # The solve can fail on a singular matrix or a shape mismatch. The step is then zero and its norm stays
        # infinite, which the caller reads as no step.
        logger.warning(
            "Newton iteration linear solve failed: %s. "
            "Using zero update (delta_U = 0) for this step. "
            "This may indicate numerical instability.",
            e,
        )

    max_delta_u_norm = 1e2
    current_delta_u_norm = float(measure.l2_norm(delta_U))
    if not np.isfinite(current_delta_u_norm):
        # A finite step whose norm overflows. Clipping would scale it to zero and report a step of norm zero, and the
        # caller would measure the same iterate until its budget ran out.
        return U_n_current_newton_iterate, np.inf, residual_norm
    if current_delta_u_norm > max_delta_u_norm and current_delta_u_norm > 1e-9:
        delta_U = delta_U * (max_delta_u_norm / current_delta_u_norm)
        l2_error_of_step = float(measure.l2_norm(delta_U))

    U_n_next_newton_iterate = U_n_current_newton_iterate + delta_U

    return U_n_next_newton_iterate, l2_error_of_step, residual_norm


def solve_hjb_timestep_newton(
    U_n_plus_1_from_hjb_step: np.ndarray,  # u^{n+1}
    U_k_n_from_prev_picard: np.ndarray,  # not read
    M_density_at_n_plus_1: np.ndarray,
    problem: MFGProblem,
    max_newton_iterations: int | None = None,
    newton_tolerance: float | None = None,
    t_idx_n: int | None = None,  # the step's index n, for a failure's report
    volatility_at_n: float | np.ndarray | None = None,  # SDE volatility at t_n, not the diffusion
    use_upwind: bool = True,  # the upwind momentum, else the central one
    bc: BoundaryConditions | None = None,
    domain_bounds: np.ndarray | None = None,  # not read
    current_time: float = 0.0,  # the time H and a boundary value are read at
    bc_values: dict[str, float] | None = None,  # not read
    source_term: np.ndarray | None = None,  # S at t_n, one value per node
    source_callable: Callable | None = None,  # what source_term was evaluated from, to name a non-finite part
    cross_density_at_n: np.ndarray | None = None,  # one row per population, stacked
    failures: list[InnerSolveFailure] | None = None,  # collects this step if it does not converge
    numerical_hamiltonian: NumericalHamiltonian = DEFAULT_NUMERICAL_HAMILTONIAN,
    on_failure: str = "raise",  # or "record", which needs failures
    jacobian: BoundCallable | None = None,  # the caller's Newton matrix, bound to JACOBIAN_SLOTS
) -> np.ndarray:
    """
    Solve one backward step of the 1-D HJB equation, from u^{n+1} to u^n, by Newton's method.

    Args:
        U_n_plus_1_from_hjb_step: u^{n+1}, which is also Newton's start
        U_k_n_from_prev_picard: Not read
        M_density_at_n_plus_1: The density the step reads
        problem: The MFG problem
        max_newton_iterations: The step budget, ``DEFAULT_NEWTON_MAX_ITERATIONS`` for None. 0 measures and reports the
            start.
        newton_tolerance: The inner stop's relative tolerance, rtol in `hjb_step_threshold`'s bound; None is
            ``DEFAULT_NEWTON_TOLERANCE``
        t_idx_n: The step's index n, for a failure's report
        bc_values: Not read
        jacobian: The step's matrix, read at each iterate (`matrix_of_a_callable`); None assembles it

    A start that is not finite is handed back as it is.
    """
    _checked_step_policy(on_failure, failures, "solve_hjb_timestep_newton")
    if max_newton_iterations is None:
        max_newton_iterations = DEFAULT_NEWTON_MAX_ITERATIONS
    # A budget of 0 is accepted here, and measures the start; a solver's budget is at least 1.
    max_newton_iterations = checked_inner_budget(
        max_newton_iterations, "max_newton_iterations", "solve_hjb_timestep_newton", minimum=0
    )
    newton_tolerance = checked_inner_tolerance(newton_tolerance, "newton_tolerance", "solve_hjb_timestep_newton")
    if t_idx_n is None:
        t_idx_n = 0
    bc = bound_to(bc, problem.geometry)  # bound here, so that no residual or Jacobian below binds it again

    # Newton starts at u^{n+1}
    U_n_plus_1_from_hjb_step = np.asarray(U_n_plus_1_from_hjb_step)
    U_n_current_newton_iterate = U_n_plus_1_from_hjb_step.copy()

    if not np.all(np.isfinite(U_n_current_newton_iterate)):
        return U_n_current_newton_iterate

    # The stop's bound reads the residual at the start, and the rows its Dirichlet walls do not replace.
    U_next = np.asarray(U_n_plus_1_from_hjb_step, dtype=float)

    def residual_at(u: np.ndarray) -> np.ndarray:
        return compute_hjb_residual(
            u,
            U_next,
            M_density_at_n_plus_1,
            problem,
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

    residual_at_start = residual_at(U_next)
    wall, _ = dirichlet_wall_rows(bc, U_next.shape, current_time, problem.geometry)
    level = level_of_a_step(residual_at, U_next, a_row_reads_u_itself(bc, wall), float(problem.dt))
    U_n_plus_1_from_hjb_step = U_next - level
    U_n_current_newton_iterate = U_n_plus_1_from_hjb_step.copy()

    def matrix_at(shifted: np.ndarray) -> sparse.csr_matrix:
        return matrix_of_a_callable(jacobian, shifted + level, M_density_at_n_plus_1, wall, residual_at, current_time)

    threshold = hjb_step_threshold(
        newton_tolerance,
        problem.spatial_measure(),
        U_n_plus_1_from_hjb_step,
        residual_at_start,
        ~wall,
        problem,
    )

    final_residual_norm = np.inf
    converged = False
    stop_reason = "iteration budget exhausted"
    steps = 0

    # One pass more than the step budget: the last pass only measures the iterate being returned, so a solve that spends
    # its budget reports that iterate's residual rather than its predecessor's. A caller's matrix is not wanted there.
    for iiter in range(max_newton_iterations + 1):
        U_n_next_newton_iterate, step_norm, residual_norm = newton_hjb_step(
            U_n_current_newton_iterate,
            U_n_plus_1_from_hjb_step,
            U_k_n_from_prev_picard,
            M_density_at_n_plus_1,
            problem,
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
            matrix_at=None if jacobian is None else matrix_at,
            threshold=threshold if jacobian is None or iiter < max_newton_iterations else np.inf,
            rtol=newton_tolerance,
        )

        # `residual_norm` is measured at the iterate that enters this pass. That iterate is the one returned whenever
        # the loop stops here, so the report is about what the caller receives.
        final_residual_norm = residual_norm

        # Convergence is read off the residual and not off the step: a stalled iteration or a large Jacobian gives a
        # small step far from a root. With the library's matrix, `newton_hjb_step` also hands the iterate itself back,
        # with a step of 0, where it is solved to rounding.
        handed_back = U_n_next_newton_iterate is U_n_current_newton_iterate and step_norm == 0.0
        if residual_norm <= threshold or (jacobian is None and handed_back):
            converged = True
            break

        # The budget is spent: this pass only measured the iterate being returned, so what the step computed from it,
        # finite or not, is not why the solve stops.
        if iiter == max_newton_iterations:
            break

        if not np.all(np.isfinite(U_n_next_newton_iterate)):
            stop_reason = "the Newton step produced a non-finite iterate"
            break

        # An infinite step norm says that no step could be computed: a non-finite residual or Jacobian, or a failed
        # linear solve. The iterate came back unchanged, so going on would measure one point until the budget ran out.
        if not np.isfinite(step_norm):
            stop_reason = "the Newton step could not be computed"
            break

        # A step that raises the residual does not stop the loop. On the monotone system of the upwind momentum Newton's
        # first step often raises it, and the iterates converge after that. Nor is the best iterate seen handed back in
        # place of the last: that can be the start itself, a step that read neither the density nor the source.
        U_n_current_newton_iterate = U_n_next_newton_iterate
        steps += 1

    if not converged:
        # A value the step read at its start state, U at t_{n+1} with the data and the density, that is non-finite makes
        # the step fail. The residual is assembled once more there to name it. A residual that is non-finite only at a
        # later iterate is not named, and the failure goes to the owner's policy below (#2993). A non-finite value that
        # enters only the matrix, dp or jacobian=, is named where the matrix is built.
        start_state: dict[str, Any] = {
            "volatility_at_n": volatility_at_n,
            "use_upwind": use_upwind,
            "bc": bc,
            "domain_bounds": domain_bounds,
            "current_time": current_time,
            "cross_density_at_n": cross_density_at_n,
            "numerical_hamiltonian": numerical_hamiltonian,
            "name_a_non_finite_term": True,
            "hjb_step": t_idx_n,
        }
        compute_hjb_residual(
            U_n_plus_1_from_hjb_step,
            U_n_plus_1_from_hjb_step,
            M_density_at_n_plus_1,
            problem,
            bc_values=bc_values,
            source_term=source_term,
            source_callable=source_callable,
            **start_state,
        )
        # The steps the returned iterate took, which can be fewer than the budget.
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

    # Newton's root holds the walls' conditions already, by its Dirichlet rows and its ghost cells. What follows writes
    # the wall values of a Dirichlet and of a Robin condition. A periodic axis has no face.
    if bc is not None and 0 not in wrapped_axes(bc, problem.geometry):
        from mfgarchon.geometry.boundary.types import BCType

        dx = float(problem.geometry.get_grid_spacing()[0])

        # Left wall
        left_type, left_value, left_alpha, left_beta = _get_bc_info_1d(bc, "left", current_time, problem.geometry)

        if left_type == BCType.DIRICHLET:
            # The value the wall's row already gave
            U_n_current_newton_iterate[0] = left_value
        elif left_type in (BCType.NEUMANN, BCType.NO_FLUX):
            # Nothing to write: the residual's ghost row is u[-1] = u[1] + 2 h g, and a value written here would not be
            # the root Newton found. On the HJB side a no-flux wall is du/dn = 0.
            pass
        elif left_type == BCType.ROBIN:
            # du/dn = (u[0] - u[1])/dx, so u[0] = (g + beta u[1]/dx) / (alpha + beta/dx). This is first order, where the
            # ghost row is second order, and the array returned is not Newton's root (#2508).
            denom = left_alpha + left_beta / dx
            if abs(denom) > 1e-14:
                u1 = U_n_current_newton_iterate[1]
                U_n_current_newton_iterate[0] = (left_value + left_beta * u1 / dx) / denom
        else:
            raise ValueError(
                f"Unsupported BC type '{left_type}' at left boundary for enforcement. "
                f"Supported types: DIRICHLET, NEUMANN, NO_FLUX, ROBIN."
            )

        # Right wall
        right_type, right_value, right_alpha, right_beta = _get_bc_info_1d(bc, "right", current_time, problem.geometry)

        if right_type == BCType.DIRICHLET:
            # The value the wall's row already gave
            U_n_current_newton_iterate[-1] = right_value
        elif right_type in (BCType.NEUMANN, BCType.NO_FLUX):
            # Nothing to write, as at the left wall.
            pass
        elif right_type == BCType.ROBIN:
            # As at the left wall, with du/dn = (u[-1] - u[-2])/dx (#2508).
            denom = right_alpha + right_beta / dx
            if abs(denom) > 1e-14:
                u_m2 = U_n_current_newton_iterate[-2]
                U_n_current_newton_iterate[-1] = (right_value + right_beta * u_m2 / dx) / denom
        else:
            raise ValueError(
                f"Unsupported BC type '{right_type}' at right boundary for enforcement. "
                f"Supported types: DIRICHLET, NEUMANN, NO_FLUX, ROBIN."
            )

    return U_n_current_newton_iterate + level


def density_the_hjb_step_reads(M: Any, n: int) -> Any:
    """The density HJB step ``n`` reads: ``M[n + 1]``, the level the FP step from ``t_n`` to ``t_{n+1}`` solves for.

    Step ``n`` computes ``u^n`` from ``u^{n+1}``, for ``n = Nt - 1`` down to 0, and ``M`` holds the levels 0 to ``Nt``
    along its first axis. Every density the coefficients of step ``n`` read is this one, in the HJB step and in the FP
    velocity ``-H_p(grad u^n, m)``: the Hamiltonian's and the coupling's, ``cross_density``, the density a volatility
    reads and the composed source's, at every stage of a multi-stage step. With one level in both halves, the level of
    the density the FP step weighs with, a monotone coupling gives the discrete pair one solution
    (`docs/user/CONVENTIONS.md` § *The density the HJB step reads*). An HJB solver written outside the library and
    paired with the library's FP solvers calls this function too.

    A step whose level ``M`` does not hold is refused by name.
    """
    levels = len(M)
    if not 0 <= n < levels - 1:
        raise ValueError(
            f"density_the_hjb_step_reads: HJB step {n} reads the density at level {n + 1}, and the array handed holds "
            f"the levels 0 to {levels - 1}. A solve over Nt intervals has the steps 0 to Nt - 1 and a density of "
            f"Nt + 1 levels."
        )
    return M[n + 1]


def solve_hjb_system_backward(
    M_density_from_prev_picard: np.ndarray,
    U_final_condition_at_T: np.ndarray,
    U_from_prev_picard: np.ndarray,  # not read by the step
    problem: MFGProblem,
    max_newton_iterations: int | None = None,
    newton_tolerance: float | None = None,
    volatility: float | np.ndarray | None = None,  # the SDE volatility, not the diffusion
    use_upwind: bool = True,  # the upwind momentum, else the central one
    bc: BoundaryConditions | None = None,
    domain_bounds: np.ndarray | None = None,  # not read
    bc_values: dict[str, float] | None = None,  # not read
    source_term: Callable | None = None,  # S(t, x)
    cross_density=None,  # (Nt+1, K*Nx), the populations' densities stacked
    failures: list[InnerSolveFailure] | None = None,  # collects every step that does not converge
    numerical_hamiltonian: NumericalHamiltonian = DEFAULT_NUMERICAL_HAMILTONIAN,
    on_failure: str = "raise",  # or "record", which needs failures
    volatility_kind: str | None = None,  # 'field' for an array; a tensor is refused in 1-D
    constraint: ConstraintProtocol | None = None,  # each step's solution is projected onto it
    jacobian: BoundCallable | None = None,  # the caller's Newton matrix, bound to JACOBIAN_SLOTS
) -> np.ndarray:
    """
    Solve the 1-D HJB equation backward in time, one Newton solve per step (`solve_hjb_timestep_newton`).

    Args:
        M_density_from_prev_picard: The density at the Nt + 1 time levels; step n reads `density_the_hjb_step_reads`
        U_final_condition_at_T: The terminal value u(T, x)
        U_from_prev_picard: Not read by the step; an array with a row per step
        problem: The MFG problem
        max_newton_iterations: Each step's budget, ``DEFAULT_NEWTON_MAX_ITERATIONS`` for None
        newton_tolerance: The inner stop's relative tolerance, rtol in `hjb_step_threshold`'s bound; None is
            ``DEFAULT_NEWTON_TOLERANCE``
        bc_values: Not read
        constraint: The set K of a variational inequality. Each step's Newton solution is projected onto K before the
            next, earlier step uses it, so the obstacle propagates backward through the sweep. The terminal row is the
            caller's and is neither projected nor checked here: the caller passes one inside K.
            `HJBFDMSolver.solve_hjb_system` refuses one outside it.
        jacobian: `HJBFDMSolver`'s ``jacobian``, handed to each step.

    A step whose u^{n+1} is not finite is not solved: its row is u^{n+1}.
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

    if max_newton_iterations is None:
        max_newton_iterations = DEFAULT_NEWTON_MAX_ITERATIONS
    newton_tolerance = checked_inner_tolerance(newton_tolerance, "newton_tolerance", "solve_hjb_system_backward")
    bc = bound_to(bc, problem.geometry)  # once per solve, so that no step binds it

    Nt = problem.Nt + 1
    Nx = problem.geometry.get_grid_shape()[0]

    # The terminal row is refused here if it is not finite, before any work. The density is judged by the step that
    # reads it, and the 1-D step does not read U_from_prev_picard.
    refuse_a_non_finite_read(
        "solve_hjb_system_backward", "its entry", {"U_terminal": np.asarray(U_final_condition_at_T)}
    )

    U_solution_this_picard_iter = np.zeros((Nt, Nx))
    U_solution_this_picard_iter[Nt - 1, :] = U_final_condition_at_T

    for n_idx_hjb in range(Nt - 2, -1, -1):
        U_n_plus_1_current_picard = U_solution_this_picard_iter[n_idx_hjb + 1, :]

        if not np.all(np.isfinite(U_n_plus_1_current_picard)):
            U_solution_this_picard_iter[n_idx_hjb, :] = U_n_plus_1_current_picard
            continue

        M_n_prev_picard = density_the_hjb_step_reads(M_density_from_prev_picard, n_idx_hjb)
        cross_density_at_n = density_the_hjb_step_reads(cross_density, n_idx_hjb) if cross_density is not None else None

        U_n_prev_picard = U_from_prev_picard[n_idx_hjb, :]

        # With no override this is the problem's volatility as it was given
        diffusion = problem.get_diffusion_coefficient_field(override=volatility, field_name="volatility", dimension=1)
        grid = get_spatial_grid(problem)
        volatility_at_n = diffusion.evaluate_at(
            timestep_idx=n_idx_hjb, grid=grid, density=M_n_prev_picard, dt=problem.dt
        )

        current_time = n_idx_hjb * problem.dt

        if source_term is not None:
            x_grid = problem.geometry.get_spatial_grid()  # (Nx, 1)
            source_at_n = evaluate_solver_source(
                source_term, t=current_time, x=x_grid, dimension=problem.dimension, hjb_step=n_idx_hjb
            ).ravel()
        else:
            source_at_n = None

        U_new_n = solve_hjb_timestep_newton(
            U_n_plus_1_current_picard,
            U_n_prev_picard,
            M_n_prev_picard,
            problem,
            max_newton_iterations=max_newton_iterations,
            newton_tolerance=newton_tolerance,
            t_idx_n=n_idx_hjb,
            volatility_at_n=volatility_at_n,
            use_upwind=use_upwind,
            bc=bc,
            domain_bounds=domain_bounds,
            current_time=current_time,
            bc_values=bc_values,
            source_term=source_at_n,
            source_callable=source_term,
            cross_density_at_n=cross_density_at_n,
            failures=failures,
            on_failure=on_failure,
            numerical_hamiltonian=numerical_hamiltonian,
            jacobian=jacobian,
        )
        if constraint is not None:
            U_new_n = projected_onto(constraint, U_new_n, f"t={current_time:g}")
        U_solution_this_picard_iter[n_idx_hjb, :] = U_new_n

        if not np.all(np.isfinite(U_solution_this_picard_iter[n_idx_hjb, :])):
            logger.warning("U_solution became NaN after Newton step for t_idx_n=%d", n_idx_hjb)

    return U_solution_this_picard_iter
