"""
Fictitious play for the coupled HJB-FP system.

A sweep solves the HJB equation at the current density and the FP equation at the resulting control, L(m). Then

    m_{k+1} = (1 - alpha_k) m_k + alpha_k L(m_k),    alpha_k = 1/(k + 1),

so that m_k is the mean of L(m_0), ..., L(m_{k-1}), and U is the best response taken whole. The mean also averages out
the sampling noise of a particle FP solver.

For a potential mean field game the convergence of this average is a theorem about the continuous system (Cardaliaguet
& Hadikhanloo). `FixedPointIterator` damps by another rule and has no such theorem.

References:
    Cardaliaguet, P., & Hadikhanloo, S. (2017). Learning in mean field games: The fictitious play. ESAIM: Control,
    Optimisation and Calculus of Variations, 23(2), 569-591.

    Perrin, S., et al. (2020). Fictitious play for mean field games: Continuous time analysis and applications.
    NeurIPS 2020.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.alg.numerical.coupling.fixed_point_utils import verdict_reads_inner_failures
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
    from collections.abc import Callable

    from mfgarchon.alg.numerical.fp_solvers.base_fp import BaseFPSolver
    from mfgarchon.alg.numerical.hjb_solvers.base_hjb import BaseHJBSolver
    from mfgarchon.backends.base_backend import BaseBackend
    from mfgarchon.config import MFGSolverConfig
    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.utils.solver_result import SolverResult

    from .stops import CoupledSweep


class FictitiousPlayIterator(BaseCouplingIterator):
    """
    Fictitious play: Picard sweeps whose density is averaged at the rate 1/(k + 1). The module docstring has the
    iteration.

    Experimental: docs/user/numerical_methods.md has its known limits.

    Args:
        problem: The problem, on a `CartesianGrid`
        hjb_solver: The HJB solver
        fp_solver: The FP solver
        config: Settings that each solve reads beside its own arguments
        damping: U's and M's damping, a `DampingPolicy`. None is ``DampingPolicy.fictitious_play()``: M averaged with
            alpha_k = 1/(k+1) and U the best response taken whole. ``fictitious_play(alpha0, schedule, floor=,
            damp_value_function=)`` sets the first rate, the schedule ("harmonic", "sqrt", "polynomial" or a
            callable), a floor, and whether U is averaged too. The convergence results are for the 1/(n+1) average
            without a floor (Cardaliaguet & Hadikhanloo 2017, (2.2) with Theorem 2.1 for the second-order system,
            (3.3) with Theorem 3.1 for the first-order one): once the schedule falls below a positive floor, the
            damping is constant, and the iteration can stall above the tolerance. A solve's config that sets
            ``PicardConfig.damping`` decides it instead; a damping given both here and in that config is refused at
            the solve.
        backend: A backend's name, or a backend object, or None: what a cold start allocates the iterate with. One
            whose arrays the loop cannot write into, as jax and torch, is refused there (#1922)
        volatility: The SDE volatility for both solvers, instead of the problem's
        volatility_kind: 'field' or 'tensor' for an array override
        drift_field: The drift for the FP solver, instead of the one that U gives; see `FixedPointIterator` for how an
            FP solver reads it

    Example:
        >>> from mfgarchon.alg.numerical.coupling import FictitiousPlayIterator
        >>>
        >>> solver = FictitiousPlayIterator(
        ...     problem=problem,
        ...     hjb_solver=hjb_solver,
        ...     fp_solver=fp_solver,
        ... )
        >>> result = solver.solve(max_iterations=100, tolerance=1e-4)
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
        super().__init__(problem)
        # Resolved here to refuse a bad value early, and again when a cold start allocates, since the attribute is
        # public.
        self.backend = resolve_backend(backend, "FictitiousPlayIterator")
        self.hjb_solver = hjb_solver
        self.fp_solver = fp_solver
        assert_paired_solver_sigma(
            hjb_solver, fp_solver, "FictitiousPlayIterator", problem=problem, override=volatility
        )
        assert_paired_solver_geometry(hjb_solver, fp_solver, "FictitiousPlayIterator", problem=problem)
        refuse_a_pair_a_coupled_solve_does_not_accept(hjb_solver, fp_solver, "FictitiousPlayIterator")
        self.config = config

        # The constructor's damping, or None for fictitious play's own; a solve's config may set it instead.
        self.damping = damping_argument(damping, "FictitiousPlayIterator")

        self.volatility = volatility
        self.volatility_kind = volatility_kind
        self.drift_field = drift_field

        self.U: np.ndarray | None = None
        self.M: np.ndarray | None = None

        self.l2distu_abs: np.ndarray | None = None
        self.l2distm_abs: np.ndarray | None = None
        self.l2distu_rel: np.ndarray | None = None
        self.l2distm_rel: np.ndarray | None = None
        self.learning_rate_history: list[float] = []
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
            )
        return self._state

    @verdict_reads_inner_failures(lambda self: [self.hjb_solver], fp_solvers_of=lambda self: [self.fp_solver])
    def solve(
        self,
        config: MFGSolverConfig | None = None,
        max_iterations: int | None = None,
        tolerance: float | None = None,
        *,
        iteration_callback: Callable[[int, np.ndarray, np.ndarray, float, float], bool | None] | None = None,
        track_measure_field: bool = False,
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
            absolute_tolerance: If given, the absolute L2 change must also fall below it
            stop: A function that says at each sweep whether to stop, in place of the tolerances: it is handed a
                `CoupledSweep` and returns True or False. ``Exploitability(1e-3)`` is one
            verbose: Show progress; unstated, True. A config's ``picard.verbose``, set, states it instead

        Returns:
            The `SolverResult`. ``converged`` is True when the last sweep met the tolerances, or ``stop``, and neither its
            HJB solve nor its FP solve recorded a time step that failed to converge. A solver that keeps no such record, as
            HJB-SL, does not show whether one did (`InnerSolveRecord.inner_solve_failures`)
        """
        refuse_a_capped_exit_in_a_coupled_solve([self.fp_solver], "FictitiousPlayIterator.solve")
        # Each setting from its one statement: an explicit argument, or a field set in the config held since
        # construction or in the one passed here, the same object counted once; else this route's default
        sections = (
            ("the constructor's config.picard", None if self.config is None else self.config.picard),
            ("solve(config=).picard", None if config is None else config.picard),
        )

        def setting(name: str, given: Any, default: Any, given_as: str | None = None) -> Any:
            return setting_given_once(
                "FictitiousPlayIterator.solve",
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
            stop, "FictitiousPlayIterator.solve", tolerance=final_tolerance, absolute_tolerance=final_absolute_tolerance
        )
        if stop is None and final_tolerance is None:
            final_tolerance = 1e-6
        verbose = setting("verbose", verbose, True)
        policy = setting("damping", self.damping, DampingPolicy.fictitious_play(), "the constructor's damping=")

        # The iterate's layout, its cold or warm start, and m(0), from its one owner, which refuses a geometry other
        # than a CartesianGrid for this route.
        state = self._iteration_state()
        # The allocation refuses a backend that cannot carry a solve, and reads self.backend here.
        self.U, self.M = state.start(self.backend)
        run = DampingRun(policy)

        # The sweep map is FixedPoint's; fictitious play is its damping. The verdict reads the map's residual and not
        # the averaged step, which shrinks under a decaying alpha whether or not the density is near a fixed point.
        with CoupledDriver(
            "Fictitious Play",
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
            track_rates=True,
        ) as driver:
            self._record = driver.record
            driver.snapshot(self.U, self.M)
            step = FixedPointStep(self, state, run, site="FictitiousPlayIterator")
            outcome = driver.run_fixed_point(step, self.U, self.M, driver.budget)
        self.U, self.M = outcome.U, outcome.M
        self.iterations_run = driver.sweeps
        self.l2distu_abs = driver.histories["l2distu_abs"]
        self.l2distm_abs = driver.histories["l2distm_abs"]
        self.l2distu_rel = driver.histories["l2distu_rel"]
        self.l2distm_rel = driver.histories["l2distm_rel"]
        self.learning_rate_history = driver.rates
        metadata: dict[str, Any] = {"learning_rate_history": self.learning_rate_history}
        if driver.measure_field is not None:
            metadata["measure_field"] = driver.measure_field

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
        return "FictitiousPlayIterator"

    def get_convergence_data(self) -> dict[str, np.ndarray | list[float]]:
        """The last solve's change per sweep, from the record its result reads, and its learning rates; empty before a
        solve."""
        histories = {
            key: np.array([]) if self._record is None else self._record.history(key)
            for key in ("l2distu_abs", "l2distm_abs", "l2distu_rel", "l2distm_rel")
        }
        return {**histories, "learning_rate_history": self.learning_rate_history}

    def get_results(self) -> tuple[np.ndarray, np.ndarray]:
        """
        ``(U, M)`` of the last solve. `RuntimeError` before one.
        """
        if self.U is None or self.M is None:
            raise RuntimeError("No solution computed. Call solve() first.")
        return self.U, self.M
