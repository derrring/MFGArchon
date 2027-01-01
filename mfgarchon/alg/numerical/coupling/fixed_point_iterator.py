"""
Picard iteration for the coupled HJB-FP system.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.alg.numerical.coupling.fixed_point_utils import SOLVE_CALLER_STACKLEVEL, verdict_reads_inner_failures
from mfgarchon.alg.numerical.meshless_galerkin.pairing import refuse_a_pair_a_coupled_solve_does_not_accept
from mfgarchon.config.core import setting_given_once
from mfgarchon.config.damping import DampingPolicy, damping_argument
from mfgarchon.utils.mfg_logging import get_logger

from .base_mfg import (
    BaseCouplingIterator,
    assert_paired_solver_geometry,
    assert_paired_solver_sigma,
    refuse_a_capped_exit_in_a_coupled_solve,
    resolve_backend,
)
from .coupled_driver import CoupledDriver, FixedPointStep
from .coupled_result import SweepRecord, coupled_result
from .damping_run import DampingRun
from .iteration_state import IterationState
from .stops import checked_stop

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mfgarchon.alg.numerical.fp_solvers.base_fp import BaseFPSolver
    from mfgarchon.alg.numerical.hjb_solvers.base_hjb import BaseHJBSolver
    from mfgarchon.backends.base_backend import BaseBackend
    from mfgarchon.config import MFGSolverConfig
    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.utils.solver_result import SolverResult

    from .stops import CoupledSweep

# callback(iteration, U, M, error_U, error_M): False stops the solve, True or None continues
IterationCallback = Callable[[int, np.ndarray, np.ndarray, float, float], bool | None]


class FixedPointIterator(BaseCouplingIterator):
    """
    Picard iteration: a sweep solves the HJB equation at the current density, then the FP equation at the resulting
    control, and the damping makes the next iterate from the old one and the sweep's.

    Args:
        problem: The problem, on a `CartesianGrid` or an unstructured mesh
        hjb_solver: The HJB solver
        fp_solver: The FP solver
        config: Settings that each solve reads beside its own arguments
        damping: How U and M are damped, a `DampingPolicy`; None is ``DampingPolicy.aitken(0.5)``, Aitken relaxation.
            There is no proof that it converges for a nonlinear map, and a solve that does not converge says
            ``converged=False``. A solve's config that sets ``PicardConfig.damping`` decides it instead; a damping
            given both here and in that config is refused at the solve.
        backend: A backend's name, or a backend object, or None: what a cold start allocates the iterate with. One
            whose arrays the loop cannot write into, as jax and torch, is refused there (#1922)
        volatility: The SDE volatility Σ, not the diffusion, for both solvers:
            - None: the problem's, with the problem's kind (default)
            - float: a constant
            - ndarray: with ``volatility_kind``, 'field' (one value per point, spatial or (Nt+1, *grid)) or 'tensor'
              (a (d, k) noise matrix, constant or per point)
            - Callable: Sigma(t, x, m), read per point unless ``volatility_kind='tensor'``
        volatility_kind: 'field' or 'tensor' for an array override
        drift_field: The drift for the FP solver, instead of the one that U gives:
            - None: the one that U gives (default)
            - ndarray: the drift's values, for an FP solver that reads ``drift_field`` as a velocity, as `FPFDMSolver`
              does. `FPParticleSolver` takes a function only, and a solver without the parameter takes no drift: each
              refuses what it cannot take
            - Callable: α(t, x, m) -> ndarray
    """

    def __init__(
        self,
        problem: MFGProblem,
        hjb_solver: BaseHJBSolver,
        fp_solver: BaseFPSolver,
        config: MFGSolverConfig | None = None,
        damping: DampingPolicy | None = None,
        backend: str | BaseBackend | None = None,
        volatility: float | np.ndarray | Any | None = None,
        drift_field: np.ndarray | Any | None = None,
        volatility_kind: str | None = None,
    ):
        """
        The class docstring describes the arguments.
        """
        super().__init__(problem)
        # Resolved here to refuse a bad value early, and again when a cold start allocates, since the attribute is
        # public.
        self.backend = resolve_backend(backend, "FixedPointIterator")
        self.hjb_solver = hjb_solver
        self.fp_solver = fp_solver
        self.config = config

        self.volatility = volatility
        self.volatility_kind = volatility_kind
        self.drift_field = drift_field

        # The two halves are an adjoint pair, so they share one volatility and one geometry. An override needs no check
        # of its own: it is forwarded to both halves, or the solve is refused.
        assert_paired_solver_sigma(hjb_solver, fp_solver, "FixedPointIterator", problem=problem, override=volatility)
        assert_paired_solver_geometry(hjb_solver, fp_solver, "FixedPointIterator", problem=problem)
        refuse_a_pair_a_coupled_solve_does_not_accept(hjb_solver, fp_solver, "FixedPointIterator")

        # The constructor's damping, or None for this route's default; a solve's config may set it instead.
        self.damping = damping_argument(damping, "FixedPointIterator")

        self.U: np.ndarray | None = None
        self.M: np.ndarray | None = None

        self.l2distu_abs: np.ndarray | None = None
        self.l2distm_abs: np.ndarray | None = None
        self.l2distu_rel: np.ndarray | None = None
        self.l2distm_rel: np.ndarray | None = None
        self.iterations_run = 0
        self._record: SweepRecord | None = None

        self._init_solver_signatures(self.hjb_solver, self.fp_solver, drift_field)

        # The iterate's owner, built on first use: the geometry it sizes the state from is checked there.
        self._state: IterationState | None = None

    def _iteration_state(self) -> IterationState:
        if self._state is None:
            self._state = IterationState(
                self.problem,
                self.hjb_solver,
                self.fp_solver,
                reader=type(self).__name__,
                terminal_binding=self._hjb_terminal_binding,
                unstructured_mesh=True,
            )
        return self._state

    @verdict_reads_inner_failures(lambda self: [self.hjb_solver], fp_solvers_of=lambda self: [self.fp_solver])
    def solve(
        self,
        config: MFGSolverConfig | None = None,
        max_iterations: int | None = None,
        tolerance: float | None = None,
        *,
        iteration_callback: IterationCallback | None = None,
        track_measure_field: bool = False,
        track_rate_history: bool = False,
        absolute_tolerance: float | None = None,
        stop: Callable[[CoupledSweep], bool] | None = None,
        verbose: bool | None = None,
    ) -> SolverResult:
        """
        Solve the coupled system.

        Args:
            config: Read beside the config held since construction. Each setting comes from its one statement: an
                explicit argument, or a ``picard`` field set in either config, the same object counted once. A setting
                given twice is refused by name, equal or not
            max_iterations: The sweeps the solve may run; unstated, 100, and 0 runs none
            tolerance: Bound on the relative L2 change of one sweep, unstated 1e-6 (CONVENTIONS.md § 9)
            iteration_callback: ``(iteration, U, M, error_U, error_M) -> bool | None``, called after each sweep. False
                stops the solve; True or None continues
            track_measure_field: True keeps each iterate, U and the density at T, in ``metadata["measure_field"]`` of
                the result
            track_rate_history: True keeps each update's damping factor of M in ``metadata["learning_rate_history"]``
            absolute_tolerance: If given, the absolute L2 change must also fall below it
            stop: A function that says at each sweep whether to stop, in place of the tolerances: it is handed a
                `CoupledSweep` and returns True or False. ``Exploitability(1e-3)`` is one
            verbose: Show progress; unstated, the terminal decides (``should_show_progress``). A config's
                ``picard.verbose``, set, states it instead

        Returns:
            The `SolverResult`. ``converged`` is True when the last sweep met the tolerances, or ``stop``, and neither its
            HJB solve nor its FP solve recorded a time step that failed to converge. A solver that keeps no such record, as
            HJB-SL, does not show whether one did (`InnerSolveRecord.inner_solve_failures`)

        Example:
            >>> def monitor(i, U, M, err_U, err_M):
            ...     print(f"Iteration {i}: err_U={err_U:.2e}, err_M={err_M:.2e}")
            ...     if i % 10 == 0:
            ...         np.savez(f"checkpoint_{i}.npz", U=U, M=M)
            ...     return True
            >>> result = solver.solve(iteration_callback=monitor)
        """
        refuse_a_capped_exit_in_a_coupled_solve([self.fp_solver], "FixedPointIterator.solve")
        from mfgarchon.utils.progress import should_show_progress

        # Each setting from its one statement: an explicit argument, or a field set in the config held since
        # construction or in the one passed here, the same object counted once; else this route's default
        sections = (
            ("the constructor's config.picard", None if self.config is None else self.config.picard),
            ("solve(config=).picard", None if config is None else config.picard),
        )

        def setting(name: str, given: Any, default: Any, given_as: str | None = None) -> Any:
            return setting_given_once(
                "FixedPointIterator.solve",
                name,
                default,
                given=given,
                given_as=given_as or f"solve({name}=)",
                sections=sections,
            )

        final_max_iterations = setting("max_iterations", max_iterations, 100)
        final_tolerance = setting("tolerance", tolerance, None)
        final_absolute_tolerance = setting("absolute_tolerance", absolute_tolerance, None)
        stop = checked_stop(
            stop, "FixedPointIterator.solve", tolerance=final_tolerance, absolute_tolerance=final_absolute_tolerance
        )
        if stop is None and final_tolerance is None:
            final_tolerance = 1e-6
        verbose = setting("verbose", verbose, should_show_progress(None))
        policy = setting("damping", self.damping, DampingPolicy.aitken(0.5), "the constructor's damping=")

        # Picard cannot converge below the inner solve's error. Both bounds are relative: newton_tolerance bounds the
        # error each inner step adds to u against u's oscillation, the Picard tolerance a sweep's change against its
        # size. Where the inner one is looser, the change can level off at the inner error and the solve run out of
        # sweeps.
        _newton_tol = getattr(self.hjb_solver, "newton_tolerance", None)
        if (
            isinstance(_newton_tol, (int, float))
            and isinstance(final_tolerance, (int, float))
            and _newton_tol > final_tolerance
        ):
            import warnings as _warnings

            _warnings.warn(
                f"HJB newton_tolerance ({_newton_tol:.1e}) is looser than the Picard "
                f"tolerance ({final_tolerance:.1e}); the outer Picard residual cannot drop "
                f"below the inner Newton floor and may report 'max iterations reached' "
                f"without converging. Set newton_tolerance <= picard tolerance.",
                UserWarning,
                stacklevel=SOLVE_CALLER_STACKLEVEL,
            )

        # The iterate's layout, its cold or warm start, and m(0), from its one owner: the grid's shape, or the pair's
        # DOF count on an unstructured mesh, checked against the geometry there.
        state = self._iteration_state()
        # The allocation refuses a backend that cannot carry a solve, and reads self.backend here.
        self.U, self.M = state.start(self.backend)

        run = DampingRun(policy)

        # The Gauss-Seidel sweep, then the damping
        with CoupledDriver(
            "MFG Picard",
            state,
            self.hjb_solver,
            self.fp_solver,
            reader=type(self).__name__,
            budget=final_max_iterations,
            tolerance=final_tolerance,
            absolute_tolerance=final_absolute_tolerance,
            stop=stop,
            damping=policy,
            iteration_callback=iteration_callback,
            verbose=verbose,
            track_measure_field=track_measure_field,
            track_rates=track_rate_history,
        ) as driver:
            self._record = driver.record
            driver.snapshot(self.U, self.M)
            step = FixedPointStep(self, state, run, site="FixedPointIterator")
            outcome = driver.run_fixed_point(step, self.U, self.M, driver.budget)
        self.U, self.M = outcome.U, outcome.M
        self.iterations_run = driver.sweeps
        self.l2distu_abs = driver.histories["l2distu_abs"]
        self.l2distm_abs = driver.histories["l2distm_abs"]
        self.l2distu_rel = driver.histories["l2distu_rel"]
        self.l2distm_rel = driver.histories["l2distm_rel"]
        measure_field = driver.measure_field

        # FixedPoint's own metadata; the fields every route has are the result owner's
        metadata: dict[str, Any] = {}

        if policy.U.schedule != "constant" or policy.M.schedule != "constant":
            metadata["damping_schedule"] = {"schedule_U": policy.U.schedule, "schedule_M": policy.M.schedule}

        if measure_field is not None:
            metadata["measure_field"] = measure_field
        if driver.rates is not None:
            metadata["learning_rate_history"] = driver.rates

        from mfgarchon.utils.validation.runtime import validate_solver_output

        output_validation = validate_solver_output(
            self.U,
            self.M,
            check_finite=True,
            # A solver that keeps a negative reports the same thing itself, and this check's advice, to make the density
            # non-negative, is the user's to take or not.
            check_density_positive=not getattr(self.fp_solver, "reports_negative_density", False),
        )
        if not output_validation.is_valid:
            metadata["output_validation"] = {
                "is_valid": False,
                "issues": [str(issue) for issue in output_validation.issues],
            }
            logger.warning(
                "Solver output validation failed: %s",
                "; ".join(str(i) for i in output_validation.issues),
            )

        return coupled_result(
            U=self.U,
            M=self.M,
            record=driver.record,
            converged=driver.converged,
            reason=driver.reason,
            solver_name=self.name,
            damping=policy,
            problems=[self.problem],
            fp_solvers=[self.fp_solver],
            fp_output_available=driver.fp_output_available,
            metadata=metadata,
        )

    @property
    def name(self) -> str:
        """Solver name for diagnostics."""
        return "FixedPointIterator"

    def get_convergence_data(self) -> dict[str, np.ndarray]:
        """The last solve's change per sweep, from the record its result reads; empty before a solve."""
        return {
            key: np.array([]) if self._record is None else self._record.history(key)
            for key in ("l2distu_abs", "l2distm_abs", "l2distu_rel", "l2distm_rel")
        }

    def get_results(self) -> tuple[np.ndarray, np.ndarray]:
        """
        ``(U, M)`` of the last solve. `RuntimeError` before one.
        """
        if self.U is None or self.M is None:
            raise RuntimeError("No solution computed. Call solve() first.")
        return self.U, self.M
