"""
Newton's method on the coupled system, after a Picard warm-up.

The unknown is the pair (U, M) and the residual

    F(U, M) = (HJB_solve(M) - U, FP_solve(U) - M),

which `MFGResidual` computes. A step solves J dx = -F and takes x + s dx, with s from a backtracking line search, or
s = 1 with ``line_search=False``.

References:
    - Achdou & Capuzzo-Dolcetta (2010): Mean field games: Numerical methods
    - Nocedal & Wright (2006): Numerical Optimization
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from mfgarchon.alg.numerical.meshless_galerkin.pairing import refuse_a_pair_a_coupled_solve_does_not_accept
from mfgarchon.config.core import validate_budget
from mfgarchon.config.damping import DampingPolicy, damping_argument
from mfgarchon.utils.convergence.convergence_metrics import space_time_l2
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.numerical.nonlinear_solvers import NewtonSolver, SolverInfo

from .base_mfg import (
    BaseCouplingIterator,
    assert_paired_solver_geometry,
    assert_paired_solver_sigma,
    refuse_a_capped_exit_in_a_coupled_solve,
)
from .coupled_driver import CoupledDriver, FixedPointStep, ResidualMap
from .coupled_result import SweepRecord, coupled_result
from .damping_run import DampingRun
from .fixed_point_utils import (
    BUDGET_SPENT,
    read_inner_solve_failures_of,
    verdict_reads_inner_failures,
)
from .mfg_residual import MFGResidual

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mfgarchon.alg.numerical.fp_solvers.base_fp import BaseFPSolver
    from mfgarchon.alg.numerical.hjb_solvers.base_hjb import BaseHJBSolver
    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.utils.solver_result import SolverResult

    from .iteration_state import IterationState

logger = get_logger(__name__)


class NewtonMFGSolver(BaseCouplingIterator):
    """
    Newton's method on F(U, M) = 0, with F of the module docstring.

    Experimental: docs/user/numerical_methods.md has its known limits.

    **Cost.** The Jacobian is a central difference over every unknown, so one Newton step solves the HJB and the FP
    equation twice for each of the 2 (Nt+1) N entries of (U, M). That is a method for small 1-D problems; elsewhere
    use `FixedPointIterator`.

    **Newton's method is local.** The line search does not take it out of a basin, so after too short a warm-up it can
    converge to another fixed point of the discrete map than the one sought.

    **Sources.** ``source_term_hjb``, ``coupling_cost``, ``nonlocal_operator`` and ``source_term_fp`` are evaluated
    inside F at its arguments, so the Jacobian contains their derivatives. An obstacle is no source: a soft wall is
    the problem's ``state_penalty``, and v >= Psi is ``HJBFDMSolver(constraint=)``, which projects the solution of each
    time step and does not solve the variational inequality (#2046).

    Args:
        problem: The problem
        hjb_solver: The HJB solver
        fp_solver: The FP solver
        picard_warmup: Picard sweeps before Newton. Give a stiff coupling more, until the change of a sweep is past
            its transient peak. Every warm-up sweep's change is judged, and the first that meets the criteria ends the
            solve, converged unless a step of its HJB or FP solve failed.
        damping: The warm-up's damping, a `DampingPolicy`; None is ``DampingPolicy.constant(0.5)``. The Newton phase
            is not damped; its line search sets the step.
        newton_max_iterations: The largest number of Newton iterations
        line_search: Whether a step is shortened until it decreases the norm of F
        use_jax_autodiff: True or 'auto' tries JAX for the Jacobian. It cannot trace the library's HJB and FP solvers:
            the solve warns and goes on with finite differences. Without JAX installed, 'auto' takes finite differences
            and True raises ImportError.
        volatility: The SDE volatility for both solvers, instead of the problem's
        volatility_kind: 'field' or 'tensor' for an array override
        drift_field: The drift for the FP solver, instead of the one that U gives; see `FixedPointIterator` for how an
            FP solver reads it

    Example:
        >>> solver = NewtonMFGSolver(problem, hjb_solver, fp_solver)
        >>> result = solver.solve(max_iterations=30)  # result.U, result.M, result.metadata
        >>> print(f"Converged: {result.converged}, iterations: {result.iterations}")
    """

    def __init__(
        self,
        problem: MFGProblem,
        hjb_solver: BaseHJBSolver,
        fp_solver: BaseFPSolver,
        *,
        picard_warmup: int = 3,
        damping: DampingPolicy | None = None,
        newton_max_iterations: int = 20,
        line_search: bool = True,
        use_jax_autodiff: bool | str = False,
        volatility: float | NDArray | Any | None = None,
        volatility_kind: str | None = None,
        drift_field: NDArray | Any | None = None,
    ):
        """Keep the pair and the settings, and build the residual."""
        super().__init__(problem)

        self.hjb_solver = hjb_solver
        self.fp_solver = fp_solver
        assert_paired_solver_sigma(hjb_solver, fp_solver, "NewtonMFGSolver", problem=problem, override=volatility)
        assert_paired_solver_geometry(hjb_solver, fp_solver, "NewtonMFGSolver", problem=problem)
        refuse_a_pair_a_coupled_solve_does_not_accept(hjb_solver, fp_solver, "NewtonMFGSolver")

        self.picard_warmup = picard_warmup
        given = damping_argument(damping, "NewtonMFGSolver")
        self.damping = DampingPolicy.constant(0.5) if given is None else given

        self.newton_max_iterations = newton_max_iterations
        self.line_search = line_search
        self.use_jax_autodiff = use_jax_autodiff

        self.volatility = volatility
        self.volatility_kind = volatility_kind
        self.drift_field = drift_field

        self.mfg_residual = MFGResidual(
            problem,
            hjb_solver,
            fp_solver,
            volatility=volatility,
            volatility_kind=volatility_kind,
            drift_field=drift_field,
        )

        self.U: NDArray | None = None
        self.M: NDArray | None = None

        self.newton_residuals: list[float] = []
        # The change of the map's output against its input at each sweep: the warm-up's sweeps, then each iterate the
        # Newton phase's verdict judges, a diverged one as NaN.
        self._record = SweepRecord(1)
        self._driver: CoupledDriver | None = None
        # The warm-up sweeps the last solve ran: the Newton phase's iterations count from there
        self._warmup_sweeps = 0

        # The warm-up's sweep map reads the solvers' signatures through the base class
        self._init_solver_signatures(self.hjb_solver, self.fp_solver, drift_field)

    @verdict_reads_inner_failures(
        lambda self: [self.hjb_solver],
        fp_solvers_of=lambda self: [self.fp_solver],
        check=False,
        failures_of=lambda self: self._verdict_failures(),
    )
    def solve(
        self,
        max_iterations: int | None = None,
        tolerance: float = 1e-5,
        verbose: bool = True,
        absolute_tolerance: float | None = None,
        *,
        iteration_callback: Callable[[int, NDArray, NDArray, float, float], bool | None] | None = None,
        track_measure_field: bool = False,
        track_rate_history: bool = False,
    ) -> SolverResult:
        """
        Run the warm-up and then the Newton phase.

        Args:
            max_iterations: The sweeps the solve may run, the warm-up's and the Newton phase's together; None is 30,
                and 0 runs none. ``newton_max_iterations`` bounds the Newton phase within it.
            tolerance: The outer coupling tolerance (docs/user/CONVENTIONS.md § 9): it bounds the Picard residual
                Phi(x) - x relative to the map's output, in the problem's own measure, through `sweep_change` and
                `check_convergence_criteria`. It is checked at every warm-up sweep, on that sweep's change, which ends
                the solve when it meets the criteria, after the warm-up, and at each iterate Newton evaluates before
                stepping; the iterate returned when Newton's budget runs out is not judged, so it reports not
                converged.
            absolute_tolerance: A bound on the absolute change as well, as for the other coupling iterators.
            verbose: Show the progress display
            iteration_callback: ``callback(iteration, U, M, error_U, error_M)``. It is called after warm-up sweep k,
                with ``iteration=k`` and the iterate the sweep's update left or, where the sweep met the criterion,
                the pair it judged; and after the Newton phase's verdict on each iterate, before its step, with the
                evaluation's index; an evaluation, update or verdict that ends the solve before the call makes none.
                The post-warm-up check, index W after W warm-up sweeps, makes no call: the Newton phase's first call,
                at W + 1, receives the iterate the check judged. A return of False stops the solve, True or None
                continues
            track_measure_field: Store each warm-up iterate as a measure-field snapshot in
                SolverResult.metadata["measure_field"]
            track_rate_history: Record each warm-up update's M damping factor in
                SolverResult.metadata["learning_rate_history"]

        Returns:
            SolverResult: U, M, the absolute change per sweep, a diverged one as NaN, and the convergence information
                in its metadata (convergence_reason, newton residuals, ...). The iteration count is
                `SolverResult.iterations` alone: the warm-up's sweeps and the iterates the Newton phase judged.
        """
        # A capped exit is offered for a standalone FP solve only, as on every coupled route
        refuse_a_capped_exit_in_a_coupled_solve([self.fp_solver], "NewtonMFGSolver.solve")
        budget = 30 if max_iterations is None else max_iterations
        self._warmup_sweeps = 0
        self.newton_residuals = []
        self._verdict_inner_failures: dict[str, tuple | None] | None = None
        last_reason = [""]

        def on_verdict(converged: bool, reason: str) -> None:
            # The last verdict's reason and the inner steps it read, for the final reason and the result
            last_reason[0] = reason
            self._verdict_inner_failures = driver.inner_failures

        # The warm start, or the owner's cold start: u(T) at m(0) in every row of U, and m(0) with the FP's prescribed
        # values in M.
        state = self.mfg_residual.state
        U, M = state.start()
        residual_map = ResidualMap(self.mfg_residual, "NewtonMFGSolver")

        # Two phases of the one driver loop: a warm-up of FixedPoint's sweep map and damping, then `NewtonRun.step` on
        # the residual of the Jacobi map. The budget counts both, and every evaluation whose change a verdict reads goes
        # through the driver's one pipeline.
        with CoupledDriver(
            "Newton",
            state,
            self.mfg_residual.hjb_solver,
            self.mfg_residual.fp_solver,
            reader="NewtonMFGSolver",
            budget=budget,
            tolerance=tolerance,
            absolute_tolerance=absolute_tolerance,
            damping=self.damping,
            iteration_callback=iteration_callback,
            verbose=verbose,
            track_measure_field=track_measure_field,
            track_rates=track_rate_history,
        ) as driver:
            self._record = driver.record
            self._driver = driver
            driver.snapshot(U, M)
            # The Newton phase's bound, refused before any sweep runs, by the rule the budget is
            newton_bound = validate_budget(self.newton_max_iterations, type(self).__name__, "newton_max_iterations")

            # The warm-up. A met criterion ends the solve at the pair that sweep judged, whether or not its verdict is
            # refused over failed inner steps.
            warmup = min(self.picard_warmup, driver.budget)
            if warmup > 0:
                step = FixedPointStep(self, state, DampingRun(self.damping), site="NewtonMFGSolver")
                outcome = driver.run_fixed_point(step, U, M, warmup, reason_prefix="Picard warm-up: ")
                U, M = outcome.U, outcome.M
                self._warmup_sweeps = outcome.sweeps
                if outcome.stop is not None:
                    # A stopped warm-up publishes what the pipeline published, and the warm-up count says how far it got
                    self.U, self.M = U, M
                    self._solution_computed = True
                    if outcome.stop == "diverged":
                        self.picard_warmup = outcome.sweeps
                    return self._create_result(driver.converged, driver.reason)

            # The Newton phase gets what the warm-up left of the budget, bounded by newton_max_iterations
            remaining = min(driver.remaining, newton_bound)
            if remaining <= 0:
                self.U, self.M = U, M
                self._solution_computed = True
                # The bound that ran out names the stop: the solve's budget, or newton_max_iterations within it
                reason = BUDGET_SPENT if driver.remaining <= 0 else "Newton max iterations"
                return self._create_result(False, reason)

            # The post-warm-up check: the outer verdict on the Picard residual at the warm-up's iterate, an evaluation
            # of the map like any other, so it goes through the pipeline. It is recorded only if it ends the solve;
            # otherwise the Newton phase's first verdict judges this same iterate and records it.
            check_index = driver.sweeps
            evaluation = driver.evaluate(check_index, residual_map, U, M)
            if evaluation.stop is not None:
                return self._stop_on_a_diverged_map(*evaluation.published, check_index, driver)
            _met, converged_after_warmup, reason = driver._verdict(evaluation.metrics)
            on_verdict(converged_after_warmup, reason)
            if converged_after_warmup:
                driver.record_sweep(evaluation.metrics)
                driver.sweeps += 1
                self.U = U
                self.M = M
                self._solution_computed = True
                return self._create_result(converged=True, reason="Converged during Picard warm-up")

            # The Newton phase. Its stop is the outer verdict, so Newton's own norm tolerance is not consulted and keeps
            # its default. Its norm, which the line search and the residual history read, is the packed residual's
            # space-time L2 under the measure the verdict reads.
            dt, l2 = residual_map.time_step, residual_map.measure.l2_norm

            def packed_l2(F: NDArray) -> float:
                F_U, F_M = self.mfg_residual.unpack_state(F)
                return math.hypot(space_time_l2(F_U, dt, l2=l2), space_time_l2(F_M, dt, l2=l2))

            newton_solver = NewtonSolver(
                max_iterations=remaining,
                sparse=True,
                line_search=self.line_search,
                use_jax_autodiff=self.use_jax_autodiff,
                norm=packed_l2,
            )
            self.mfg_residual.reset_evaluation_count()
            newton = newton_solver.run(self.mfg_residual.residual_function, self.mfg_residual.pack_state(U, M))
            outcome = driver.run_newton(
                newton,
                remaining,
                residual_map,
                check_index + 1,
                self.mfg_residual.state.pack,
                self.mfg_residual.unpack_state,
                on_verdict,
            )
            if outcome.stop == "diverged":
                return self._stop_on_a_diverged_map(outcome.U, outcome.M, outcome.detail["sweep"], driver)

        self.U, self.M = outcome.U, outcome.M
        self.newton_residuals = newton.residual_history
        self._solution_computed = True
        if outcome.stop == "callback":
            return self._create_result(driver.converged, driver.reason)

        # A last verdict refused over failed inner steps says so, not only how Newton stopped. A named stop
        # (line_search_failed, step_not_finite, diverged) returns the iterate that verdict judged; when the budget runs
        # out, Newton evaluates F at its last iterate without a verdict, so the verdict read the iterate before it.
        newton_info = outcome.newton_info
        refused = (
            last_reason[0] if last_reason[0].startswith(("inner_hjb_not_converged", "inner_fp_not_converged")) else ""
        )
        stop = newton_info.extra.get("reason")
        if newton_info.converged:
            reason = "Newton converged"
        elif stop:
            reason = f"Newton stopped: {stop}" + (
                f"; its last verdict, on the iterate returned: {refused}" if refused else ""
            )
        else:
            # The solve's budget spent reads as on every route; newton_max_iterations spent within it, as the phase's
            # own bound
            reason = (BUDGET_SPENT if driver.remaining <= 0 else "Newton max iterations") + (
                f"; its last verdict, on the iterate before the one returned: {refused}" if refused else ""
            )
        return self._create_result(converged=newton_info.converged, reason=reason, newton_info=newton_info)

    def _iteration_state(self) -> IterationState:
        return self.mfg_residual.state

    def _stop_on_a_diverged_map(self, U: NDArray, M: NDArray, sweep: int, driver: CoupledDriver) -> SolverResult:
        """Publish what the driver published and stop, with the reason it gave: the HJB guard's or the FP-output rule's
        pair at evaluation ``sweep``, whose change counts as NaN, or the iterate the post-update rule judged after
        the step from evaluation ``sweep``. The Newton iterations reported are ``sweep`` less the warm-up's sweeps.
        Whether the published density is measured is the driver's one decision."""
        self.U, self.M = U, M
        self.newton_residuals = []
        self._solution_computed = True
        return self._create_result(False, driver.reason, newton_iterations=sweep - self._warmup_sweeps)

    def _verdict_failures(self) -> dict[str, tuple | None]:
        """The inner HJB and FP steps the last verdict read, or the latest solves' where no verdict ran; None for a solver
        that does not track them: what the result's ``inner_hjb_failures`` and ``inner_fp_failures`` hold."""
        if self._verdict_inner_failures is not None:
            return self._verdict_inner_failures
        both = {"hjb": self.mfg_residual.hjb_solver, "fp": self.mfg_residual.fp_solver}
        return {name: read_inner_solve_failures_of([solver]) for name, solver in both.items()}

    def _create_result(
        self,
        converged: bool,
        reason: str,
        newton_info: SolverInfo | None = None,
        newton_iterations: int | None = None,
        picard_iterations: int | None = None,
    ) -> SolverResult:
        """The one result type, through the owner every coupled route reads, with Newton's own counters in its metadata.
        ``newton_iterations`` overrides the count read from ``newton_residuals``, for a stop that has no residual
        history, and ``picard_iterations`` the count of warm-up sweeps the solve ran. Its histories hold every sweep
        recorded, so a warm-up that diverged at sweep i reports i + 1 iterations, the last NaN."""
        info: dict[str, Any] = {
            "picard_iterations": self._warmup_sweeps if picard_iterations is None else picard_iterations,
            "newton_iterations": len(self.newton_residuals) if newton_iterations is None else newton_iterations,
            "newton_residuals": self.newton_residuals,
            "residual_evaluations": self.mfg_residual.residual_evaluations,
        }

        if newton_info is not None:
            info["final_residual"] = newton_info.residual
            info["jacobian_evaluations"] = newton_info.extra.get("jacobian_evals", 0)
        # The driver's records any route may take
        driver = self._driver
        if driver is not None and driver.measure_field is not None:
            info["measure_field"] = driver.measure_field
        if driver is not None and driver.rates is not None:
            info["learning_rate_history"] = driver.rates

        return coupled_result(
            U=self.U,
            M=self.M,
            record=self._record,
            converged=converged,
            reason=reason,
            solver_name="NewtonMFGSolver",
            damping=self.damping,
            problems=[self.problem],
            fp_solvers=[self.fp_solver],
            fp_output_available=driver is not None and driver.fp_output_available,
            metadata=info,
        )

    def get_results(self) -> tuple[NDArray, NDArray]:
        """The last solve's U and M. Refused before the first solve."""
        if self.U is None or self.M is None:
            raise RuntimeError("Solver has not been run yet. Call solve() first.")
        return self.U, self.M
