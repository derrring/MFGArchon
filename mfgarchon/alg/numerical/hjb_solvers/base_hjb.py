from __future__ import annotations

import math
import numbers
from abc import abstractmethod
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sparse

from mfgarchon.alg.base_solver import BaseNumericalSolver, InnerSolveRecord, SchemeFamily
from mfgarchon.core.hamiltonian import HEvalState
from mfgarchon.core.model import read_discount_rate
from mfgarchon.core.route_inputs import refuse_a_solver_that_drops_the_discount
from mfgarchon.types.callable_protocols import (
    DISCOUNT_RATE_SLOTS,
    CallableRefusedError,
    _remembered,
    coordinate_tuple,
)
from mfgarchon.types.repeated_nodes import WRITE_IT_PERIODIC, ends_compared
from mfgarchon.utils.exceptions import InnerSolveFailure, report_inner_failure
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read, run_a_naming_read
from mfgarchon.utils.numerical.linear_solve import real_array
from mfgarchon.utils.validation.components import read_a_condition_at_network_nodes
from mfgarchon.utils.validation.functions import compares_the_ends_of_a_periodic_axis

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import ArrayLike

    from mfgarchon.core.mfg_problem import CouplingBinding
    from mfgarchon.geometry.boundary import ConstraintProtocol
    from mfgarchon.types.callable_protocols import BoundCallable

if TYPE_CHECKING:
    from mfgarchon.config import BaseConfig
    from mfgarchon.core.mfg_problem import MFGProblem, SpatialMeasure


# The default budget of an inner iteration, a number of steps.
DEFAULT_NEWTON_MAX_ITERATIONS: int = 30
#: The inner stop's default relative tolerance.
DEFAULT_NEWTON_TOLERANCE: float = 1e-6
#: kappa in the inner stop's arithmetic floor (`hjb_step_threshold`).
ARITHMETIC_FLOOR_FACTOR: float = 100.0


def checked_inner_budget(budget: object, name: str, solver: str) -> int:
    """An inner iteration's budget, a number of steps: an integer (a ``numbers.Integral`` that is not a bool) of at
    least 1, or refused by name. A budget of 0 takes no step, so it would hand the starting value back as the step's
    answer, or fail every step by construction.
    """
    if isinstance(budget, (bool, np.bool_)) or not isinstance(budget, numbers.Integral):
        raise TypeError(
            f"{solver}: {name} is {budget!r}; an inner iteration's budget is a number of steps, and an integer is "
            "required (#2644)."
        )
    if budget < 1:
        raise ValueError(f"{solver}: {name} is {budget!r}; an inner iteration needs a budget of at least 1 (#2644).")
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
) -> None:
    """Report an HJB inner nonlinear solve that stopped without a root, by
    ``mfgarchon.utils.exceptions.report_inner_failure``.

    An HJB solver whose iteration exhausts its budget in a step hands the failure here, so the caller gets one answer in
    one channel: a ``ConvergenceError`` under "raise", or a record and one ``RuntimeWarning`` under "record".
    `solve_a_step` raises by itself where the inner solver raised. The minimisations at each node of HJBSemiLagrangianSolver do
    not come here.
    """
    message = (
        f"{solver} did not converge at t_idx={failure.t_idx}: {failure.reason} after {failure.steps} step(s), "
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
        policy=policy,
        record=record,
        on_raise=" To keep the iterate, set on_inner_failure='record' and read inner_solve_failures().",
        on_record=" A coupled solve reads inner_solve_failures() and does not report convergence over it (#1878).",
        stacklevel=3,
    )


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
        refuse_a_solver_that_drops_the_discount(problem, self)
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
                routes that do. A coupling cost this solver does not bind is refused for that instead. Or the problem's
                domain is an implicit one, and u_terminal a function, which was read at random points.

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
        self._refuse_data_at_random_points(
            "u_terminal",
            "solve_hjb_system(M_density, U_terminal, U_coupling_prev), with u_terminal evaluated at the solver's points",
        )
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

            -∂u/∂t + ρu + H(x, ∇u, m, t) - (σ²/2) Δu = S(t, x),    u(T, x) = U_terminal(x)

        with ρ the problem's discount rate, 0 unless it has one, and S the optional ``source_term``, 0 by default. A
        coupled solve puts in S what the problem adds to the equation, such as a nonlocal operator, regime-switching terms
        or a coupling cost.

        A solver that solves with ρ names one more parameter, ``discount_rate=None``, as HJB-FDM does, and a problem with
        a discount refuses one that does not (`refuse_a_solver_that_drops_the_discount`).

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
    solver: str = "HJBFDMSolver's step",
    volatility: Any = None,
    hjb_step: int | None = None,
) -> None:
    """Name the non-finite value that made a time step fail, at the step's start state.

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
    part that returns one number holds at every row. A row non-finite with every read finite is left to the solver's
    policy for a failed step. Each read is run through `run_a_naming_read`, one at a time: one that fails with a
    computation's error is not named, and the order goes on.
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


def _with_the_walls_rows(
    matrix: Any, wall: np.ndarray, slopes: np.ndarray | None = None, derivative: sparse.csr_matrix | None = None
) -> sparse.csr_matrix:
    """``matrix`` with the identity's row at each node ``wall`` marks, whose equation is u - g = 0, and ``derivative``'s at
    each that ``slopes`` marks. What the matrix held there is dropped, a NaN included."""
    entries = sparse.coo_matrix(matrix, dtype=float)
    walls = np.flatnonzero(wall)
    kept = ~np.ravel(wall)[entries.row]
    rows, columns, values = [walls], [walls], [np.ones(walls.size)]
    if slopes is not None and slopes.any():
        of_slopes = sparse.coo_matrix(derivative)
        kept &= ~slopes[entries.row]
        there = slopes[of_slopes.row]
        rows, columns = [*rows, of_slopes.row[there]], [*columns, of_slopes.col[there]]
        values = [*values, of_slopes.data[there]]
    return sparse.csr_matrix(
        (
            np.concatenate([entries.data[kept], *values]),
            (np.concatenate([entries.row[kept], *rows]), np.concatenate([entries.col[kept], *columns])),
        ),
        shape=entries.shape,
    )


def refuse_a_non_finite_dp(
    H_p: np.ndarray,
    p: np.ndarray,
    m: np.ndarray,
    dropped: np.ndarray,
    time: float,
    reader: str = "HJBFDMSolver's step",
) -> None:
    """Refuse by name a ``dp`` that is NaN or infinite at a finite ``p``, where the matrix of ``reader`` reads it.

    ``H_p`` and ``p`` are (N, d). ``dropped`` marks the nodes whose rows the matrix does not take from ``dp``: the
    Dirichlet walls in HJB-FDM's step, every boundary node in its linearised operator, none in the weak form,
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
    with_the_walls_rows: Callable[[Any], sparse.csr_matrix],
    residual: Callable[[np.ndarray], np.ndarray],
    time: float,
) -> sparse.csr_matrix:
    """The Newton matrix that the caller's ``jacobian`` returns at the iterate ``u``, with the walls' rows the step's
    own, which ``with_the_walls_rows`` puts there.

    ``jacobian`` reads ``u`` and ``m`` as copies, on a grid in its shape and on a cloud (N,). It returns a real (N, N) matrix, sparse or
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
            f"InnerNewton: jacobian {getattr(jacobian.fn, '__qualname__', jacobian.fn)!r} returned {returned}. It returns "
            f"a real matrix of shape ({n}, {n}), scipy.sparse or ndarray: one row per equation and one column per node, "
            f"in C order."
        )
    J = with_the_walls_rows(given)
    if not np.all(np.isfinite(J.data)) and np.all(np.isfinite(residual(u))):
        entries = J.tocoo()
        first = np.flatnonzero(~np.isfinite(entries.data))[0]
        refuse_a_non_finite_read(
            "InnerNewton",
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
    matrix: Callable[[], sparse.csr_matrix],
    u: np.ndarray,
    u_next: np.ndarray,
    problem: MFGProblem,
) -> bool:
    """Whether ``u`` solves the step from U^{n+1}, ``u_next``, although `hjb_step_threshold` refuses it. With F the
    ``residual`` F_n(u), ||F|| its `hjb_residual_norm`, and J, what ``matrix()`` builds, the derivative of F_n at u, both
    must hold:

        |F| <= kappa eps (|J| (|u| + |U^{n+1}|) + |J u - F|)  on every row,  and  ||F|| <= rtol osc(u) / T.

    The bound reads U^{n+1} and not u, so from a constant U^{n+1} to a wall's value it can be below the rounding of
    u's diffusion, which no iterate gets under (#3259). The first condition says that F is that rounding, with kappa
    `ARITHMETIC_FLOOR_FACTOR`: each row against the sizes of what it is computed from. The second is the bound's
    relative term, read on u.

    Neither is enough alone. Under a constant in u large enough, the first takes U^{n+1} for the answer. The second reads
    all rows in one norm, so it can pass a wall that does not hold, whose row has another unit, and it passes every row
    beside a value that is large in one place. Where rounding is above the second too, as where u has come to rest on a
    constant, the step stays reported.

    The matrix is the one the solver builds, and not one that an inner solver was given, which need not be F_n's
    derivative. It is as exact as the derivatives of the numerical Hamiltonian: ones that are far too large loosen the
    first condition, and the second still holds. It is built only where the second does, so an iteration that reads no
    matrix does not pay for one at every iterate.
    """
    if not residual_norm <= rtol * measure.l2_deviation(u) / float(problem.T):  # a NaN included
        return False
    J = matrix()
    size, f, v = abs(J), np.ravel(residual), np.ravel(u)
    terms = size @ (np.abs(v) + np.abs(np.ravel(u_next))) + np.abs(J @ v - f)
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
    """The constant c that a step takes out of u: it solves for U^n - c from U^{n+1} - c, and adds c to the answer.

    F_n reads u through its differences, apart from the time difference, so this is the same step. In doubles it is a
    better one: u is rounded at the size of its values, and the diffusion multiplies that rounding by up to 4 d D / h^2.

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


def discount_rate_at(
    problem: MFGProblem, rate: float | Callable | None, points: ArrayLike, solver: str
) -> Callable[[float], np.ndarray] | None:
    """The discount ``rate``, or the problem's where it is None, as a function of the time alone: its values at the N
    ``points``, (N, d), or at a network's N nodes, where a function reads the node as ``x``. None where there is no
    discount. ``solver`` names the reader."""
    rate = read_discount_rate(problem.discount_rate if rate is None else rate)
    if rate is None:
        return None
    points = np.asarray(points)
    shape = (len(points),)
    if not callable(rate):
        rates = np.full(shape, rate)
        return lambda t: rates
    read = _remembered(rate, DISCOUNT_RATE_SLOTS, "discount_rate")
    x = None if problem.is_network else coordinate_tuple(points, problem.dimension)

    def at(t: float) -> np.ndarray:
        rates = read_a_condition_at_network_nodes(read, problem.geometry, t)
        if rates is None:
            value = np.asarray(read(t=t, x=x))
            value = real_array(value, shape if value.ndim else (), f"{solver}: discount_rate returned")
            rates = np.broadcast_to(value, shape)
        refuse_a_non_finite_read(solver, f"t={t:g}", {"discount_rate": rates})
        return rates

    return at


def discount_factors(
    problem: MFGProblem, rate: float | Callable | None, points: ArrayLike, solver: str
) -> np.ndarray | None:
    """What each step multiplies u^{n+1} by under the discount that `discount_rate_at` reads: an array of shape (Nt, N)
    whose row n is ``1 - dt rho``, with rho at t_n. None where there is no discount.

    So the step is ``(u^n - u^{n+1}) / dt + rho u^{n+1} + H(u^n) - ... = S``. With rho on u^{n+1}, and not on the
    unknown, the step has the matrix of a step without a discount, whose transpose moves the density, and the two
    solvers make one discrete game (docs/user/CONVENTIONS.md, *The discount*). ``exp(-dt rho)`` would be that too, and
    is never negative, but a stationary u would then solve the equation at another rate. So a factor that is not
    positive is refused before the first step.
    """
    rate_at = discount_rate_at(problem, rate, points, solver)
    if rate_at is None:
        return None
    rates = np.array([rate_at(n * problem.dt) for n in range(problem.Nt)])
    largest = float(rates.max())
    if largest * problem.T >= problem.Nt:
        raise ValueError(
            f"{solver}: the largest discount_rate read is {largest}, and dt is {problem.dt:g}. A step multiplies the next "
            "level's u by 1 - dt * discount_rate, which has to be positive: a condition on the step, not a bound on the "
            f"rate. It needs an Nt above discount_rate * T = {largest * problem.T}."
        )
    return 1.0 - problem.dt * rates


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
