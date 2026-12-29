"""
Block Jacobi and block Gauss-Seidel sweeps for the coupled HJB-FP system.

With U = HJB(M) and M = FP(U) at the equilibrium, a Gauss-Seidel sweep computes

    U^{k+1} = HJB(M^k),    M^{k+1} = FP(U^{k+1}),

and a Jacobi sweep, whose two solves do not wait for each other,

    U^{k+1} = HJB(M^k),    M^{k+1} = FP(U^k).

Without damping a Jacobi iteration is two Gauss-Seidel iterations that take turns, so it needs twice the sweeps. The
library runs its two solves one after the other.

References:
    - Achdou & Capuzzo-Dolcetta (2010): Mean field games: Numerical methods
    - Saad (2003): Iterative Methods for Sparse Linear Systems
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import scipy.sparse as sparse

from mfgarchon.alg.numerical.coupling.fixed_point_utils import verdict_reads_inner_failures
from mfgarchon.alg.numerical.hjb_solvers.base_hjb import density_the_hjb_step_reads
from mfgarchon.alg.numerical.meshless_galerkin.pairing import refuse_a_pair_a_coupled_solve_does_not_accept
from mfgarchon.config.damping import DampingPolicy, damping_argument
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.non_finite_read import NonFiniteReadError
from mfgarchon.utils.pde_coefficients import resolve_volatility_override

from .base_mfg import (
    BaseCouplingIterator,
    assert_paired_solver_geometry,
    assert_paired_solver_sigma,
    call_handed,
    refuse_a_capped_exit_in_a_coupled_solve,
)
from .coupled_driver import CoupledDriver, FixedPointStep
from .coupled_result import coupled_result
from .damping_run import DampingRun
from .iteration_state import IterationState
from .source_composition import fp_source_is_active

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mfgarchon.alg.numerical.fp_solvers.base_fp import BaseFPSolver
    from mfgarchon.alg.numerical.hjb_solvers.base_hjb import BaseHJBSolver
    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.utils.solver_result import SolverResult

logger = get_logger(__name__)


class BlockMethod(Enum):
    """The order of the two solves in a sweep."""

    JACOBI = "jacobi"
    GAUSS_SEIDEL = "gauss_seidel"


class BlockIterator(BaseCouplingIterator):
    """
    Jacobi or Gauss-Seidel sweeps with damping, and the option of the strict adjoint for the FP step.

    Experimental. Undamped, which is its default, the sweeps can fail to converge where
    ``problem.solve()`` does.

    Args:
        problem: The problem, on a `CartesianGrid` or an unstructured mesh
        hjb_solver: The HJB solver
        fp_solver: The FP solver
        method: 'jacobi' or 'gauss_seidel'
        damping: U's and M's damping, a `DampingPolicy`. None is ``DampingPolicy.constant(1.0)``, no damping, here,
            and ``DampingPolicy.constant(0.5)`` in the two subclasses
        volatility: The SDE volatility for both solvers, instead of the problem's
        volatility_kind: 'field' or 'tensor' for an array override
        drift_field: The drift for the FP solver, instead of the one that U gives; see `FixedPointIterator` for how an
            FP solver reads it. ``adjoint_mode="jacobian_transpose"`` does not read it: that step keeps the drift of U
        adjoint_mode: What the FP step advects with
            - "off": the FP solver's own operator (default)
            - "jacobian_transpose": the transpose of the HJB's operator, linearised at U and at the density the HJB
              step read. It needs an HJB solver that builds that operator, `HJBFDMSolver`, and an FP solver that takes
              it, `FPFDMSolver`. The linearised operator is zero in the wall rows, so this step advects no mass out of
              a wall node. It carries no FP source and no tensor volatility
        adjoint_verify: Compare, at each step, the FP solver's own operator with that transpose over the interior
            nodes, and report it in the result's metadata. For debugging: it builds dense matrices. It needs
            ``adjoint_mode="jacobian_transpose"``

    Example:
        >>> solver = BlockIterator(problem, hjb_solver, fp_solver, method='gauss_seidel')
        >>> result = solver.solve(max_iterations=50, tolerance=1e-5)
    """

    def __init__(
        self,
        problem: MFGProblem,
        hjb_solver: BaseHJBSolver,
        fp_solver: BaseFPSolver,
        *,
        method: str | BlockMethod = BlockMethod.GAUSS_SEIDEL,
        damping: DampingPolicy | None = None,
        volatility: float | NDArray | Any | None = None,
        volatility_kind: str | None = None,
        drift_field: NDArray | Any | None = None,
        adjoint_mode: str = "off",
        adjoint_verify: bool = False,
    ):
        """The class docstring describes the arguments."""
        super().__init__(problem)

        self.hjb_solver = hjb_solver
        self.fp_solver = fp_solver
        assert_paired_solver_sigma(hjb_solver, fp_solver, "BlockIterator", problem=problem, override=volatility)
        assert_paired_solver_geometry(hjb_solver, fp_solver, "BlockIterator", problem=problem)
        refuse_a_pair_a_coupled_solve_does_not_accept(hjb_solver, fp_solver, "BlockIterator")

        if isinstance(method, str):
            method = BlockMethod(method.lower())
        self.method = method

        given = damping_argument(damping, type(self).__name__)
        self.damping = DampingPolicy.constant(1.0) if given is None else given

        self.volatility = volatility
        self.volatility_kind = volatility_kind
        self.drift_field = drift_field

        _valid_adjoint_modes = ("off", "jacobian_transpose")
        if adjoint_mode not in _valid_adjoint_modes:
            raise ValueError(f"adjoint_mode must be one of {_valid_adjoint_modes}, got '{adjoint_mode}'")

        # `adjoint_verify` promises a check, so a configuration where it cannot run is refused. In `off` mode no adjoint
        # operator is built, so there is nothing about the run to verify.
        if adjoint_verify and adjoint_mode == "off":
            raise ValueError(
                "adjoint_verify=True requires adjoint_mode != 'off' (#2338): in 'off' mode the FP step is the FP "
                "solver's own solve and no adjoint operator is built, so the comparison would say nothing about "
                "THIS run -- the two discretisations are what they are either way, and that static question is "
                "pinned by the suite's own adjointness test. Pass adjoint_mode='jacobian_transpose' to check the "
                "coupling this iterator actually uses."
            )
        self.adjoint_mode = adjoint_mode
        self.adjoint_verify = adjoint_verify
        self._adjoint_mismatch_count = 0

        if adjoint_mode != "off":
            self._validate_strict_adjoint_capability()

        self.U: NDArray | None = None
        self.M: NDArray | None = None

        self.iterations_run = 0

        self._init_solver_signatures(self.hjb_solver, self.fp_solver)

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

    def _validate_strict_adjoint_capability(self) -> None:
        """Refuse, at construction, a pair that ``"jacobian_transpose"`` cannot run.

        The mode needs the HJB's linearised operator (`LinearizedOperatorCapable`) and the FP's adjoint step
        (`AdjointCapableFPSolver`). `_hjb_linearised_operator` asks for the first again at each step, with the same
        refusal.
        """
        from mfgarchon.alg.numerical.adjoint.protocols import AdjointCapableFPSolver, LinearizedOperatorCapable

        if not isinstance(self.hjb_solver, LinearizedOperatorCapable):
            raise NotImplementedError(self._no_linearised_operator(self.hjb_solver))
        if not isinstance(self.fp_solver, AdjointCapableFPSolver):
            raise NotImplementedError(
                f"adjoint_mode={self.adjoint_mode!r} needs the FP's adjoint step, and {type(self.fp_solver).__name__} "
                "has none: it does not satisfy `AdjointCapableFPSolver` (no `solve_fp_step_adjoint_mode`). Use "
                "FPFDMSolver, or adjoint_mode='off'."
            )

    def _no_linearised_operator(self, hjb_solver: object) -> str:
        """The refusal of an HJB solver with no linearised operator, at construction and at each step alike."""
        return (
            f"adjoint_mode={self.adjoint_mode!r} needs the linearised HJB operator, and "
            f"{type(hjb_solver).__name__} builds none (#707, #2338): it does not satisfy "
            f"`LinearizedOperatorCapable`. Use HJBFDMSolver, or adjoint_mode='off'."
        )

    def _solve_fp_strict_adjoint(self, M_initial: NDArray, U: NDArray, M_handed: NDArray) -> NDArray:
        """
        The FP solve with the transposed HJB operator.

        Args:
            M_initial: The density at t=0
            U: The value function at every time level, shape (Nt+1, *spatial_shape)
            M_handed: The density that this sweep's HJB solve was handed. Step k transposes the HJB operator
                linearised at the density HJB step k read from it (`density_the_hjb_step_reads`), so the transpose is
                that of the operator the HJB step solved with.

        Returns:
            The density at every time level, shape (Nt+1, *spatial_shape)

        Raises:
            NotImplementedError: For a problem with an FP source, and for a tensor volatility. This path steps its own
                operator and never calls ``fp_solver.solve_fp_system``, so it has no term for the source; without it
                the two halves would solve different equations.
        """
        if fp_source_is_active(self.problem):
            raise NotImplementedError(
                f"{type(self).__name__}.adjoint_mode={self.adjoint_mode!r} cannot carry an FP "
                f"source term, but the problem defines source_term_fp. The strict-adjoint path "
                f"assembles and steps its own FP operator instead of calling "
                f"{type(self.fp_solver).__name__}.solve_fp_system, so the source has no route in "
                f"(Issues #1424, #2207). Set adjoint_mode='off' to use the ordinary FP solve, which "
                f"does carry it, or remove source_term_fp from the problem."
            )

        num_time_steps = U.shape[0]
        spatial_shape = U.shape[1:]

        M_solution = np.zeros((num_time_steps, *spatial_shape))
        M_solution[0] = M_initial

        sigma, sigma_kind = resolve_volatility_override(
            self.volatility,
            self.volatility_kind,
            problem=self.problem,
            consumer=f"{type(self).__name__} strict-adjoint FP step",
        )
        if sigma_kind == "tensor":
            # `solve_fp_step_adjoint_mode` reads an array per point, and would take a noise matrix for a field.
            raise NotImplementedError(
                f"{type(self).__name__}: the strict-adjoint FP step reads a scalar or per-point field "
                "volatility, and this one is a tensor (volatility_kind='tensor'). Use adjoint_mode='off'."
            )

        for k in range(num_time_steps - 1):
            U_k = U[k]
            M_current = M_solution[k]
            m_of_step = density_the_hjb_step_reads(M_handed, k)

            # J is dH/dp composed with the discrete gradient, for any H; the FP step advects with its transpose.
            A_jac = self._hjb_linearised_operator(U_k, m_of_step, k * self.problem.dt)
            A_fp = A_jac.T.tocsr()

            # The check is against the FP solver's own operator: A_fp above is the transpose by construction.
            if self.adjoint_verify:
                self._verify_adjoint_at_step(U_k, m_of_step, k)

            M_next = call_handed(
                self.fp_solver.solve_fp_step_adjoint_mode,
                M_current,
                A_fp,
                volatility=sigma,
                time=k * self.problem.dt,
                volatility_kind=sigma_kind,
            )
            M_solution[k + 1] = M_next

        return M_solution

    def _hjb_linearised_operator(self, U_k: NDArray, M_current: NDArray, time: float) -> sparse.spmatrix:
        """The HJB's linearised operator at one time level, or a refusal that names a solver which builds none."""
        from mfgarchon.alg.numerical.adjoint.protocols import LinearizedOperatorCapable

        hjb_solver = self.hjb_solver
        if not isinstance(hjb_solver, LinearizedOperatorCapable):
            raise NotImplementedError(self._no_linearised_operator(hjb_solver))
        return call_handed(hjb_solver.build_linearized_operator, U_k, M_current, time=time)

    def _interior_flat_indices(self) -> NDArray:
        """Flat indices of the nodes that are on no boundary face, from the adjoint module's own face enumeration."""
        from mfgarchon.alg.numerical.adjoint.diagnostics import _get_boundary_indices

        grid_shape = tuple(self.problem.geometry.get_grid_shape())
        dimension = len(grid_shape)
        boundary = {idx for face in _get_boundary_indices(grid_shape, dimension).values() for idx in face}
        return np.array([k for k in range(int(np.prod(grid_shape))) if k not in boundary], dtype=int)

    def _windowed_to_interior(self, matrix: sparse.spmatrix | NDArray) -> NDArray:
        """A dense copy in which every entry outside the interior x interior window is 0.

        The per-step check takes that window as a submatrix. `diagnose_adjoint_error` finds the boundary faces from
        the geometry, so it needs the full shape. Both operands are windowed, so the entries left out agree: they
        are not verified, and neither check says anything about them (`_verify_adjoint_at_step`).
        """
        sparse_matrix = cast("sparse.spmatrix", matrix) if sparse.issparse(matrix) else None
        dense = np.asarray(sparse_matrix.toarray() if sparse_matrix is not None else matrix, dtype=float)
        interior = self._interior_flat_indices()
        windowed = np.zeros_like(dense)
        window = np.ix_(interior, interior)
        windowed[window] = dense[window]
        return windowed

    def _fp_advection_operator(self, U_k: NDArray) -> sparse.spmatrix:
        """The FP solver's own advection operator, or a refusal that names a solver which cannot supply one."""
        build = getattr(self.fp_solver, "build_advection_operator", None)
        if not callable(build):
            raise NotImplementedError(
                f"adjoint_verify=True, but {type(self.fp_solver).__name__} exposes no `build_advection_operator` "
                f"to compare the HJB linearisation against (#2338), so nothing would be verified. Pass "
                f"adjoint_verify=False, or use a solver that assembles a matrix operator (FPFDMSolver)."
            )
        try:
            return call_handed(build, U_k)
        except NotImplementedError as exc:
            # The FP solver refuses for the coefficient, the scheme or the geometry, and its message says which.
            raise NotImplementedError(f"adjoint_verify=True could not build the FP operator (#2338): {exc}") from exc

    def _verify_adjoint_at_step(self, U_k: NDArray, M_current: NDArray, step: int) -> None:
        """Check that the FP solver's own operator is the transpose of the HJB linearisation, at one step.

        The default pair has this property over the interior. A numerical Hamiltonian whose linearisation at a
        local maximum uses one of the two one-sided differences, as Rouy-Tourin's does, does not: the FP upwinds
        both faces there.

        **Window.** The interior rows and columns, chosen by the geometry. The entries outside it are not verified,
        since only one side has any there:
        - in a wall row, `build_advection_operator` has none, because the FP solver's boundary handlers write that
          row;
        - in an interior row at a wall column, the transpose has none, because `build_linearized_operator` zeroes its
          wall rows.

        A window of the rows that are not zero would also leave out the interior rows where the Jacobian's row
        vanishes, which is where the two can disagree.

        **Cost.** Each step builds dense N x N matrices.
        """
        from mfgarchon.alg.numerical.adjoint import check_operator_adjoint

        time = step * self.problem.dt
        A_fp_own = self._fp_advection_operator(U_k)
        # Built here and not taken from the caller: an operator handed in by the side under test would make the check
        # compare it with itself.
        A_jac = self._hjb_linearised_operator(U_k, M_current, time)
        interior = self._interior_flat_indices()
        if interior.size == 0:
            raise ValueError(
                f"adjoint_verify=True on a {tuple(self.problem.geometry.get_grid_shape())} grid, which has no "
                f"interior node, so the check would compare an empty window and pass vacuously (#2338)."
            )
        window = np.ix_(interior, interior)
        jacobian = A_jac.toarray() if sparse.issparse(A_jac) else np.asarray(A_jac)
        fp_own = A_fp_own.toarray() if sparse.issparse(A_fp_own) else np.asarray(A_fp_own)
        is_adjoint, error = check_operator_adjoint(jacobian[window], fp_own[window], rtol=1e-10)
        self._adjoint_rows_compared = int(interior.size)
        self._adjoint_max_rel_error = max(getattr(self, "_adjoint_max_rel_error", 0.0), float(error))
        if not is_adjoint:
            self._adjoint_mismatch_count += 1
            if self._adjoint_mismatch_count <= 5:
                logger.warning(
                    "Adjoint mismatch at step %d: the FP operator is not the transpose of the HJB linearisation "
                    "over the %d interior rows (relative error %.2e). #2313 is one cause: a numerical Hamiltonian "
                    "whose linearisation is not the FP upwinding at a local maximum.",
                    step,
                    interior.size,
                    error,
                )

    def _generate_adjoint_report(self):
        """
        The diagnosis of the last solve's adjoint relation, at its first time step from the end; None before a solve
        or when the diagnosis fails. A refusal and a non-finite read are raised.
        """
        from mfgarchon.alg.numerical.adjoint import diagnose_adjoint_error

        if self.U is None or len(self.U) < 2:
            return None

        step = len(self.U) - 2
        U_for_diagnosis = self.U[step]
        if self.M is None:
            return None
        M_for_diagnosis = density_the_hjb_step_reads(self.M, step)

        try:
            time = step * self.problem.dt
            A_fp_own = self._fp_advection_operator(U_for_diagnosis)
            A_jac = self._hjb_linearised_operator(U_for_diagnosis, M_for_diagnosis, time)
            geometry = getattr(self.problem, "geometry", None)
            # As in the per-step check: the Jacobian and the FP operator as they are, since the report takes the
            # transpose.
            return diagnose_adjoint_error(
                self._windowed_to_interior(A_jac), self._windowed_to_interior(A_fp_own), geometry=geometry
            )

        except (NotImplementedError, NonFiniteReadError):
            # A refusal and a non-finite read are errors of the solve, not of the report.
            raise
        except Exception as e:
            logger.warning(f"Failed to generate adjoint report: {e}")
            return None

    @verdict_reads_inner_failures(lambda self: [self.hjb_solver], fp_solvers_of=lambda self: [self.fp_solver])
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
        Solve the coupled system.

        Args:
            max_iterations: The sweeps the solve may run; None is 100, and 0 runs none
            tolerance: Bound on the relative L2 change of one sweep (docs/user/CONVENTIONS.md § 9)
            verbose: Show the progress display
            absolute_tolerance: If given, the absolute L2 change must also fall below it
            iteration_callback: ``(iteration, U, M, error_U, error_M) -> bool | None``, called after each sweep. False
                stops the solve; True or None continues
            track_measure_field: True keeps each iterate, U and the density at T, in ``metadata["measure_field"]`` of
                the result
            track_rate_history: True keeps each update's damping factor of M in ``metadata["learning_rate_history"]``

        Returns:
            The `SolverResult`. ``converged`` is True when the last sweep met the tolerances and neither its HJB solve
            nor its FP solve recorded a time step that failed to converge. A solver that keeps no such record, as HJB-SL,
            does not show whether one did (`InnerSolveRecord.inner_solve_failures`)
        """
        refuse_a_capped_exit_in_a_coupled_solve([self.fp_solver], "BlockIterator.solve")

        # The iterate's layout, its cold or warm start, and m(0), from its one owner
        state = self._iteration_state()
        self.U, self.M = state.start()
        run = DampingRun(self.damping)

        if self.adjoint_verify:
            self._adjoint_mismatch_count = 0
            self._adjoint_rows_compared = 0
            self._adjoint_max_rel_error = 0.0

        # Jacobi feeds the FP the U that the sweep started from, Gauss-Seidel the one its HJB solve returned.
        jacobi = self.method == BlockMethod.JACOBI
        method_name = "Block Jacobi" if jacobi else "Block Gauss-Seidel"
        fp_solve = self._solve_fp_strict_adjoint if self.adjoint_mode != "off" else None
        with CoupledDriver(
            method_name,
            state,
            self.hjb_solver,
            self.fp_solver,
            reader=type(self).__name__,
            budget=100 if max_iterations is None else max_iterations,
            tolerance=tolerance,
            absolute_tolerance=absolute_tolerance,
            iteration_callback=iteration_callback,
            verbose=verbose,
            track_measure_field=track_measure_field,
            track_rates=track_rate_history,
        ) as driver:
            driver.snapshot(self.U, self.M)
            step = FixedPointStep(
                self,
                state,
                run,
                order="jacobi" if jacobi else "gauss_seidel",
                site=f"BlockIterator[{method_name}]",
                fp_solve=fp_solve,
            )
            outcome = driver.run_fixed_point(step, self.U, self.M, driver.budget)
        self.U, self.M = outcome.U, outcome.M
        self.iterations_run = driver.sweeps
        self._solution_computed = True

        # The method's own metadata; the fields every route has are the result owner's
        metadata: dict[str, Any] = {"method": self.method.value, "adjoint_mode": self.adjoint_mode}
        if driver.measure_field is not None:
            metadata["measure_field"] = driver.measure_field
        if driver.rates is not None:
            metadata["learning_rate_history"] = driver.rates

        if self.adjoint_verify:
            metadata["adjoint_verify"] = True
            metadata["adjoint_mismatch_count"] = self._adjoint_mismatch_count
            # What was compared, so that a check that passed can be told from one that never ran
            metadata["adjoint_rows_compared"] = getattr(self, "_adjoint_rows_compared", 0)
            metadata["adjoint_max_rel_error"] = getattr(self, "_adjoint_max_rel_error", 0.0)

            adjoint_report = self._generate_adjoint_report()
            if adjoint_report is not None:
                metadata["adjoint_report"] = adjoint_report

            if self._adjoint_mismatch_count == 0:
                logger.info("Adjoint verification passed")
            else:
                logger.warning(f"Adjoint verification: {self._adjoint_mismatch_count} mismatches")

        return coupled_result(
            U=self.U,
            M=self.M,
            record=driver.record,
            converged=driver.converged,
            reason=driver.reason,
            solver_name=self.name,
            damping=self.damping,
            problems=[self.problem],
            fp_solvers=[self.fp_solver],
            fp_output_available=driver.fp_output_available,
            metadata=metadata,
        )

    @property
    def name(self) -> str:
        """Solver name for diagnostics."""
        return f"BlockIterator({self.method.value})"

    def get_results(self) -> tuple[NDArray, NDArray]:
        """Get computed solution arrays."""
        if self.U is None or self.M is None:
            raise RuntimeError("Solver has not been run yet. Call solve() first.")
        return self.U, self.M


class BlockJacobiIterator(BlockIterator):
    """
    `BlockIterator` with Jacobi sweeps, damped by ``DampingPolicy.constant(0.5)`` unless told otherwise.

    Experimental: docs/user/numerical_methods.md has its known limits.

    Example:
        >>> solver = BlockJacobiIterator(problem, hjb_solver, fp_solver)
        >>> result = solver.solve(max_iterations=100)
    """

    def __init__(
        self,
        problem: MFGProblem,
        hjb_solver: BaseHJBSolver,
        fp_solver: BaseFPSolver,
        *,
        damping: DampingPolicy | None = None,
        **kwargs: Any,
    ):
        super().__init__(
            problem,
            hjb_solver,
            fp_solver,
            method=BlockMethod.JACOBI,
            damping=damping if damping is not None else DampingPolicy.constant(0.5),
            **kwargs,
        )


class BlockGaussSeidelIterator(BlockIterator):
    """
    `BlockIterator` with Gauss-Seidel sweeps, damped by ``DampingPolicy.constant(0.5)`` unless told otherwise.

    Experimental: docs/user/numerical_methods.md has its known limits.

    Example:
        >>> solver = BlockGaussSeidelIterator(problem, hjb_solver, fp_solver)
        >>> result = solver.solve(max_iterations=50)
    """

    def __init__(
        self,
        problem: MFGProblem,
        hjb_solver: BaseHJBSolver,
        fp_solver: BaseFPSolver,
        *,
        damping: DampingPolicy | None = None,
        **kwargs: Any,
    ):
        super().__init__(
            problem,
            hjb_solver,
            fp_solver,
            method=BlockMethod.GAUSS_SEIDEL,
            damping=damping if damping is not None else DampingPolicy.constant(0.5),
            **kwargs,
        )
