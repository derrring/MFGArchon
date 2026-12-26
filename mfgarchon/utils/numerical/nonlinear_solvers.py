"""
Fundamental Nonlinear System Solvers.

This module provides generic, reusable solvers for nonlinear systems that
appear throughout MFG algorithms. These are the building blocks for value
iteration, policy iteration, and Newton-based methods.

Control Theory Context:
    - FixedPointSolver: Value iteration
    - NewtonSolver: Newton-Raphson dynamic programming
    - PolicyIterationSolver: Howard's policy iteration algorithm

All solvers are dimension-agnostic and preserve array shapes.

References:
    - Bertsekas (2012): Dynamic Programming and Optimal Control
    - Nocedal & Wright (2006): Numerical Optimization
"""

from __future__ import annotations

import time
import warnings
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Callable

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import spsolve

from mfgarchon.utils.mfg_logging import get_logger

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = get_logger(__name__)
# JAX autodiff utilities: importable without JAX, which HAS_JAX reports
from mfgarchon.utils.acceleration import HAS_JAX  # noqa: E402
from mfgarchon.utils.acceleration.jax_utils import compute_jacobian  # noqa: E402

_JAX_AVAILABLE = HAS_JAX


class SolverInfo:
    """
    Container for solver convergence information.

    Attributes:
        converged: Whether solver converged within tolerance
        iterations: Number of iterations performed
        residual: Final residual norm
        residual_history: Residual at each iteration
        solver_time: Total time in seconds (if tracked)
        extra: Additional solver-specific information
    """

    def __init__(
        self,
        converged: bool,
        iterations: int,
        residual: float,
        residual_history: list[float],
        solver_time: float = 0.0,
        **extra: Any,
    ):
        self.converged = converged
        self.iterations = iterations
        self.residual = residual
        self.residual_history = residual_history
        self.solver_time = solver_time
        self.extra = extra

    def __repr__(self) -> str:
        status = "converged" if self.converged else "not converged"
        return f"SolverInfo({status}, iterations={self.iterations}, residual={self.residual:.2e})"


class NonlinearSolver(ABC):
    """
    Abstract base class for nonlinear system solvers.

    All solvers follow the same interface:
        x_solution, info = solver.solve(F_or_G, x0)

    where F_or_G is either:
        - F: x → residual (for Newton: solve F(x) = 0)
        - G: x → next_x (for fixed-point: solve x = G(x))

    Shape preservation: Output x has same shape as input x0.
    """

    @abstractmethod
    def solve(
        self,
        func: Callable[[NDArray], NDArray],
        x0: NDArray,
        **kwargs: Any,
    ) -> tuple[NDArray, SolverInfo]:
        """
        Solve nonlinear system.

        Args:
            func: Function defining the system
            x0: Initial guess (any shape)
            **kwargs: Solver-specific options

        Returns:
            x: Solution (same shape as x0)
            info: Convergence information
        """


def _solve_bound(tolerance: float | None, own: float | None, solver: str) -> float:
    """The bound one solve's norm test reads: the one it is handed, else the solver's own; a solver built with
    ``tolerance=None`` and handed none is refused (#1885)."""
    if tolerance is not None:
        return tolerance
    if own is None:
        raise ValueError(f"{solver} was built with tolerance=None, so each solve is handed its bound as tolerance=")
    return own


class FixedPointSolver(NonlinearSolver):
    """
    Damped fixed-point iteration solver.

    Solves: x = G(x) via iteration
        x^{k+1} = (1-ω)x^k + ω·G(x^k)

    where ω ∈ (0,1] is the damping factor:
        - ω = 1.0: Full update (no damping)
        - ω < 1.0: Damped update (more stable, slower)

    Control theory: This is value iteration with relaxation.

    Example:
        >>> G = lambda x: np.cos(x)  # Solve x = cos(x)
        >>> solver = FixedPointSolver(relaxation=0.8, tolerance=1e-6, norm=np.linalg.norm)
        >>> x, info = solver.solve(G, x0=0.5)
        >>> print(f"Solution: {x}, converged: {info.converged}")

    Notes:
        - Works for any array shape (scalars, vectors, matrices, tensors)
        - Damping recommended for stability (ω ≈ 0.5-0.8)
    """

    def __init__(
        self,
        relaxation: float = 1.0,
        max_iterations: int = 100,
        tolerance: float | None = 1e-6,
        norm_type: Literal["relative", "absolute"] = "relative",
        *,
        norm: Callable[[NDArray], float],
    ):
        """
        Initialize fixed-point solver.

        Args:
            relaxation: Under-relaxation factor ω ∈ (0, 1].
                ω = 1.0 applies the full update; ω < 1 averages new and old iterates.
            max_iterations: Maximum iterations
            tolerance: Convergence tolerance, or None for a solver that is handed its bound per solve
            norm_type: 'relative' or 'absolute' residual norm
            norm: The norm of ``G(x) - x``, shaped like ``x0`` (#1885). It is required: a caller whose residual lives
                on a measure, or is a scaled copy of the quantity its tolerance bounds, says so here.
        """
        if not 0 < relaxation <= 1.0:
            raise ValueError(f"relaxation must be in (0,1], got {relaxation}")
        if max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {max_iterations}")
        if tolerance is not None and tolerance <= 0:
            raise ValueError(f"tolerance must be > 0, got {tolerance}")

        self.relaxation = relaxation
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.norm_type = norm_type
        self.norm_of = norm

    def solve(  # type: ignore[override]
        self,
        G: Callable[[NDArray], NDArray],
        x0: NDArray,
        *,
        tolerance: float | None = None,
    ) -> tuple[NDArray, SolverInfo]:
        """
        Solve fixed-point problem x = G(x).

        Args:
            G: Fixed-point map G: x → x
            x0: Initial guess (any shape)
            tolerance: This solve's bound on the residual, in place of the solver's own (#1885). A solver built with
                ``tolerance=None`` refuses a solve that hands it none.

        Returns:
            x: Solution (same shape as x0)
            info: Convergence information

        Note:
            Parameter name 'G' intentionally differs from base class 'func'
            for better API clarity in fixed-point context.
        """
        import time

        bound = _solve_bound(tolerance, self.tolerance, "FixedPointSolver")
        start_time = time.time()
        # Convert to numpy array to handle scalars
        x_current = np.asarray(x0, dtype=float).copy()
        original_shape = np.asarray(x0).shape
        is_scalar = original_shape == ()

        residual_history = []

        for iteration in range(self.max_iterations):
            # Evaluate fixed-point map
            x_new = G(x_current)

            # Apply under-relaxation
            x_updated = (1 - self.relaxation) * x_current + self.relaxation * x_new

            # The residual of `x = G(x)` is ||G(x) - x||, and it does not depend on how far
            # along that direction the iterate is moved. Measuring ||x_updated - x_current||
            # instead multiplies it by `relaxation` (Issue #1684 item 6), so turning damping down
            # made anything converge. Measured on G(x) = 0.9x + 1 (fixed point 10) from x0 = 0 at
            # tolerance 1e-2: relaxation 0.001 reported CONVERGED after one iteration at
            # x = 0.001, while relaxation 0.1 reported FAILURE at x = 8.66 -- success at the
            # worse answer, on the same problem.
            diff = x_new - x_current
            residual_abs = self.norm_of(diff)

            if self.norm_type == "relative":
                residual = residual_abs / (self.norm_of(x_current) + 1e-10)
            else:  # absolute
                residual = residual_abs

            residual_history.append(float(residual))

            # Check convergence
            if residual <= bound:
                solver_time = time.time() - start_time
                result = x_updated.item() if is_scalar else x_updated
                return result, SolverInfo(
                    converged=True,
                    iterations=iteration + 1,
                    residual=residual,
                    residual_history=residual_history,
                    solver_time=solver_time,
                )

            x_current = x_updated

        # Maximum iterations reached
        solver_time = time.time() - start_time
        result = x_current.item() if is_scalar else x_current
        return result, SolverInfo(
            converged=False,
            iterations=self.max_iterations,
            residual=residual_history[-1] if residual_history else float("inf"),
            residual_history=residual_history,
            solver_time=solver_time,
        )


def _groups_that_share_no_row(pattern: sparse.spmatrix) -> NDArray:
    """A group for each column of ``pattern``, such that no row reads two columns of one group: the lowest free number,
    column by column (Curtis, Powell and Reid's grouping)."""
    reads = sparse.csr_matrix(pattern, dtype=np.int64)
    meets = (reads.T @ reads).tocsr()
    groups = np.full(reads.shape[1], -1)
    for column in range(groups.size):
        taken = set(groups[meets.indices[meets.indptr[column] : meets.indptr[column + 1]]].tolist())
        group = 0
        while group in taken:
            group += 1
        groups[column] = group
    return groups


class NewtonSolver(NonlinearSolver):
    """
    Newton's method for nonlinear systems.

    Solves: F(x) = 0 via Newton iteration
        J(x^k) δx = -F(x^k)
        x^{k+1} = x^k + α·δx

    where:
        - J = ∂F/∂x is the Jacobian
        - α is the line search parameter (optional)

    Control theory: Newton-Raphson dynamic programming.

    Features:
        - Automatic Jacobian via finite differences
        - User-provided Jacobian (faster if available)
        - Sparse matrix support for large systems
        - Optional line search for robustness

    Example:
        >>> F = lambda x: x**2 - 4  # Solve x^2 = 4
        >>> solver = NewtonSolver(tolerance=1e-8, norm=np.linalg.norm)
        >>> x, info = solver.solve(F, x0=1.0)
        >>> print(f"Solution: {x}, iterations: {info.iterations}")

    Notes:
        - Quadratic convergence near solution
        - Requires good initial guess
        - May fail for poor x0 (use line search)
    """

    def __init__(
        self,
        max_iterations: int = 30,
        tolerance: float | None = 1e-6,
        jacobian: Callable[[NDArray], NDArray | sparse.spmatrix] | None = None,
        sparse: bool = True,
        line_search: bool = True,
        divergence_tolerance: float = 1e4,
        finite_diff_epsilon: float = 1e-7,
        use_jax_autodiff: bool | Literal["auto"] = "auto",
        *,
        norm: Callable[[NDArray], float],
        jacobian_pattern: sparse.spmatrix | None = None,
    ):
        """
        Initialize Newton solver.

        Args:
            max_iterations: Maximum Newton iterations
            tolerance: Convergence tolerance on ||F(x)||, or None for a solver that is handed its bound per solve
            norm: ||F(x)||, for F shaped like x0 (#1885). The stop, the line search's merit and the reported residuals
                all read it, so the merit decreases the quantity the stop bounds. It is required: a caller whose
                residual lives on a measure says so here.
            jacobian: Optional Jacobian function J: x → ∂F/∂x
                     If None, uses autodiff (if JAX available) or finite differences
            sparse: Use sparse linear solver (for large systems)
            line_search: Backtracking line search. **On by default (Issue #1745)** -- a
                Newton that accepts a step increasing the residual can walk away from a root
                it had almost reached. Measured on a 2-D HJB solve: the residual converged to
                1.57e-03 in five iterations, then diverged geometrically to 2.42e-01 because
                the full step increased it (1.63e-03) where a half step would have quartered
                it (3.95e-04). No surveyed library -- PETSc, KINSOL, SciPy, Optimistix,
                Trilinos NOX -- ships an unchecked full step as what a caller gets by
                omission. Pass False only with a reason.
            divergence_tolerance: stop when the residual exceeds this multiple of the initial
                one. Always applied, line search or not (PETSc default, 1e4).
            finite_diff_epsilon: Step size for finite differences
            use_jax_autodiff: Whether to use JAX automatic differentiation:
                - True: Use JAX autodiff (raises error if JAX not available)
                - False: Use finite differences
                - "auto" (default): Use JAX if available, else finite differences
            jacobian_pattern: Optional sparse matrix, nonzero at (i, j) wherever F_i may read x_j. The finite differences
                then fill the columns that share no row together. On a 2-D or 3-D grid's stencil that is about ten
                pairs of evaluations of F whatever the number of nodes, for the matrix that one pair a column
                gives. An entry the pattern misses is not detected, and the matrix is then wrong.
        """
        if max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {max_iterations}")
        if tolerance is not None and tolerance <= 0:
            raise ValueError(f"tolerance must be > 0, got {tolerance}")
        if finite_diff_epsilon <= 0:
            raise ValueError(f"finite_diff_epsilon must be > 0, got {finite_diff_epsilon}")

        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.norm_of = norm
        self.jacobian_func = jacobian
        self.use_sparse = sparse
        self.line_search = line_search
        # PETSc's SNESSetDivergenceTolerance default, and always on there for the same reason.
        self.divergence_tolerance = divergence_tolerance
        self.epsilon = finite_diff_epsilon
        # `!= 0` leaves each entry once: a COO matrix may list one twice, and the fill would then add it twice
        self.jacobian_pattern = None if jacobian_pattern is None else jacobian_pattern != 0
        self._column_groups = None if jacobian_pattern is None else _groups_that_share_no_row(self.jacobian_pattern)

        # Configure JAX autodiff
        if use_jax_autodiff is True and not _JAX_AVAILABLE:
            raise ImportError("JAX is required for autodiff Jacobian but not installed")
        if use_jax_autodiff == "auto":
            self.use_jax = _JAX_AVAILABLE
        else:
            self.use_jax = bool(use_jax_autodiff) and _JAX_AVAILABLE

        # Cache for JIT-compiled Jacobian function
        self._jax_jacobian_fn: Any = None

    def solve(  # type: ignore[override]
        self,
        F: Callable[[NDArray], NDArray],
        x0: NDArray,
        jacobian: Callable[[NDArray], NDArray | sparse.spmatrix] | None = None,
        converged: Callable[[NDArray, NDArray], tuple[bool, str]] | None = None,
        *,
        tolerance: float | None = None,
    ) -> tuple[NDArray, SolverInfo]:
        """
        Solve F(x) = 0 using Newton's method.

        Args:
            F: Residual function F: x → ℝ^n (same shape as x)
            x0: Initial guess (any shape)
            jacobian: Optional Jacobian (overrides self.jacobian_func)
            converged: Optional stopping verdict ``(x, F(x)) -> (stop, reason)``, which replaces
                ``||F(x)|| <= tolerance``. Only the verdict moves: F, and so the Jacobian, are untouched.
                ``None`` keeps the norm test.
            tolerance: This solve's bound on ``||F(x)||``, in place of the solver's own (#1885). A solver built with
                ``tolerance=None`` refuses a norm test that hands it none.

        Returns:
            x: Solution (same shape as x0)
            info: Convergence information

        Note:
            Parameter names 'F' and 'jacobian' intentionally differ from
            base class 'func' for better API clarity in Newton context.
        """
        bound = _solve_bound(tolerance, self.tolerance, "NewtonSolver") if converged is None else None
        run = self.run(F, x0, jacobian)
        for iteration in range(self.max_iterations):
            F_current, residual_norm = run.evaluate()
            stop = residual_norm <= bound if converged is None else converged(run.x, F_current)[0]
            if stop:
                return run.converged(iteration, residual_norm)
            stopped = run.step(F_current, residual_norm, iteration)
            if stopped is not None:
                return stopped
        return run.exhausted()

    def run(
        self, F: Callable[[NDArray], NDArray], x0: NDArray, jacobian: Callable[[NDArray], Any] | None = None
    ) -> NewtonRun:
        """One solve's state, whose `NewtonRun.step` is the one implementation of a Newton step: `solve`'s loop is made
        of it, and so is the Newton phase of a coupled solve (#3002, stage 2a)."""
        return NewtonRun(self, F, x0, jacobian)

    def _finite_difference_jacobian(
        self,
        F: Callable[[NDArray], NDArray],
        x: NDArray,
    ) -> NDArray | sparse.spmatrix:
        """
        Compute Jacobian via central finite differences.

        J[i,j] ≈ (F(x + ε·e_j)[i] - F(x - ε·e_j)[i]) / (2ε)

        Central, not one-sided, because the residuals this solver is handed are only
        piecewise smooth, and the iterate can sit exactly on a kink (Issue #1745). An
        upwind HJB residual selects between two one-sided differences, so it is
        non-differentiable wherever they tie -- and symmetric initial data puts nodes
        exactly there rather than near there. Measured on the 2-D smoke problem at the
        stalled iterate: at the grid centre the two neighbours agree to 9e-11 (both
        -1.32946871 to eight decimals), and dF[60]/dU[59] is +13.395 approached from
        one side and -7.9998 from the other -- both read at eps 1e-5; at this solver's own
        default of 1e-7 the second side reads -7.98. A one-sided quotient reports whichever
        branch lies on the +eps side; that branch governs half a neighbourhood, and the
        step built from it is one the line search then has to cut to ~0.03. The symmetric
        quotient reports the mean of the two branch slopes. Same inner solve, same x0:
        forward reaches 1.17e-05 in 30 iterations and needs 67 to reach tolerance,
        central reaches 3.14e-09 in 5.

        The cost is two evaluations of F per column rather than one, or per group of columns with a
        ``jacobian_pattern``. On the case that motivated this the one-sided quotient bought 13.4x the iterations.
        """
        x_flat = x.flatten()
        n = len(x_flat)

        if self.jacobian_pattern is not None:
            rows, columns = self.jacobian_pattern.nonzero()
            quotients = []
            for group in range(self._column_groups.max() + 1):
                step = np.where(self._column_groups == group, self.epsilon, 0.0).reshape(x.shape)
                quotients.append((F(x + step) - F(x - step)).flatten() / (2.0 * self.epsilon))
            entries = np.stack(quotients)[self._column_groups[columns], rows]
            J = sparse.csr_matrix((entries, (rows, columns)), shape=(n, n))
            J.eliminate_zeros()
            return J if self.use_sparse else J.toarray()

        if self.use_sparse:
            # Build sparse Jacobian (assumes sparsity pattern)
            J = sparse.lil_matrix((n, n), dtype=np.float64)
        else:
            J = np.zeros((n, n), dtype=np.float64)

        for j in range(n):
            # Perturb j-th component either side
            x_plus = x_flat.copy()
            x_minus = x_flat.copy()
            x_plus[j] += self.epsilon
            x_minus[j] -= self.epsilon

            F_plus = F(x_plus.reshape(x.shape)).flatten()
            F_minus = F(x_minus.reshape(x.shape)).flatten()

            J[:, j] = (F_plus - F_minus) / (2.0 * self.epsilon)

        return J.tocsr() if self.use_sparse else J

    def _solve_linear_system(
        self,
        J: NDArray | sparse.spmatrix,
        rhs: NDArray,
        original_shape: tuple,
    ) -> NDArray:
        """Solve J·δx = rhs and reshape to original_shape."""
        if sparse.issparse(J):
            delta_x_flat = spsolve(J, rhs)
        else:
            delta_x_flat = np.linalg.solve(J, rhs)

        return delta_x_flat.reshape(original_shape)

    def _stop(
        self,
        x_current,
        is_scalar: bool,
        iteration: int,
        residual: float,
        residual_history: list[float],
        start_time: float,
        jacobian_evals: int,
        *,
        reason: str,
        detail: str,
        stacklevel: int = 3,
    ):
        """Stop with a NAMED outcome rather than exhausting the iteration budget.

        Issue #1745: "no acceptable step" and "diverged" are different from "ran out of
        iterations", and a caller that cannot tell them apart cannot act on any of them. Every
        surveyed library types these separately -- PETSc SNES_DIVERGED_LINE_SEARCH /
        SNES_DIVERGED_DTOL, KINSOL KIN_LINESEARCH_NONCONV. The reason travels in `extra` so the
        SolverInfo signature is unchanged.
        """
        warnings.warn(f"Newton stopped: {reason}. {detail}", RuntimeWarning, stacklevel=stacklevel)
        return (
            x_current.item() if is_scalar else x_current,
            SolverInfo(
                converged=False,
                # `iteration + 1`, matching the converged and budget-exhausted paths: the
                # invariant across all three is `iterations == len(residual_history)`. Passing
                # the raw 0-based index produced "failed to converge after 0 iterations", which
                # reads as though the solver never ran.
                iterations=iteration + 1,
                residual=float(residual),
                residual_history=residual_history,
                solver_time=time.time() - start_time,
                # Splatted, NOT `extra={...}`. `SolverInfo.__init__` takes `**extra`, so a
                # keyword literally named `extra` nests one level: callers found
                # `info.extra["extra"]["reason"]` while every doc said `info.extra["reason"]`.
                # It also shadowed `jacobian_evals`, so `newton_mfg_solver.py`'s
                # `extra.get("jacobian_evals", 0)` reported 0 on every stop path.
                reason=reason,
                detail=detail,
                jacobian_evals=jacobian_evals,
            ),
        )

    def _backtracking_line_search(
        self,
        F: Callable[[NDArray], NDArray],
        x: NDArray,
        delta_x: NDArray,
        F_x: NDArray,
        alpha_init: float = 1.0,
        rho: float = 0.5,
        c: float = 1e-4,
        *,
        norm_of: Callable[[NDArray], float],
    ) -> float:
        """
        Backtracking line search (Armijo rule), on ``norm_of``, the norm the solve's stop reads (#1885).

        Finds α such that: ||F(x + α·δx)|| <= (1 - c·α)·||F(x)||
        """
        alpha = alpha_init
        norm_F_x = norm_of(F_x)

        for _ in range(20):  # Max 20 backtracking steps
            x_trial = x + alpha * delta_x
            F_trial = F(x_trial)
            norm_F_trial = norm_of(F_trial)

            # Armijo sufficient decrease, in the standard form for a residual norm:
            #   ||F(x + a*d)|| <= (1 - c*a) * ||F(x)||
            # The previous form subtracted `c * alpha * ||delta_x||^2` from ||F(x)||, which
            # compares a residual norm against a STEP norm -- different units, and the term is
            # so small near a solution that it accepted essentially any decrease.
            if norm_F_trial <= (1.0 - c * alpha) * norm_F_x:
                return alpha

            alpha *= rho

        # No acceptable step. Return 0.0 rather than the last tiny alpha: a step that does not
        # reduce the residual is not worth taking, and reporting the failure is the caller's
        # only chance to act on it. PETSc types this as SNES_DIVERGED_LINE_SEARCH rather than
        # continuing; the previous code returned ~1e-6 and burned the remaining iterations.
        return 0.0


class NewtonRun:
    """One Newton solve's state: the iterate, its residual history, the Jacobian evaluations, and whether JAX is still
    used for the Jacobian (a tracing failure turns it off for the rest of the solve). Built by `NewtonSolver.run`.

    Each iteration is `evaluate`, then the caller's stop test, then `step`. ``stacklevel`` places a warning `step`
    raises at the caller of the method that calls it, as `NewtonSolver.solve`'s own warnings were placed at its caller.
    """

    def __init__(
        self,
        solver: NewtonSolver,
        F: Callable[[NDArray], NDArray],
        x0: NDArray,
        jacobian: Callable[[NDArray], Any] | None,
        stacklevel: int = 3,
    ) -> None:
        self.solver = solver
        self.F = F
        self.start_time = time.time()
        # Convert to numpy array to handle scalars
        self.x = np.asarray(x0, dtype=float).copy()
        self.original_shape = np.asarray(x0).shape
        self.is_scalar = self.original_shape == ()
        self.residual_history: list[float] = []
        # The steps that moved the iterate: until one has, the iterate is where the solve began (#1717)
        self.steps_taken = 0
        self.jacobian_evals = 0
        # Use provided jacobian or default
        self.jac_func = jacobian or solver.jacobian_func
        # Local flag for JAX usage (can be disabled if tracing fails)
        self.use_jax_autodiff = solver.use_jax
        self.stacklevel = stacklevel

    def evaluate(self) -> tuple[NDArray, float]:
        """F at the iterate, and its norm, appended to the residual history."""
        F_current = self.F(self.x)
        return F_current, self.accept(F_current)

    def accept(self, F_current: NDArray) -> float:
        """The norm of ``F_current``, F at the iterate as its caller evaluated it, appended to the residual history."""
        residual_norm = float(self.solver.norm_of(F_current))
        self.residual_history.append(residual_norm)
        return residual_norm

    def converged(self, iteration: int, residual_norm: float) -> tuple[Any, SolverInfo]:
        """The iterate, reported converged at ``iteration`` (0-based)."""
        solver_time = time.time() - self.start_time
        result = self.x.item() if self.is_scalar else self.x
        return result, SolverInfo(
            converged=True,
            iterations=iteration + 1,
            residual=residual_norm,
            residual_history=self.residual_history,
            solver_time=solver_time,
            jacobian_evals=self.jacobian_evals,
        )

    def step(self, F_current: NDArray, residual_norm: float, iteration: int) -> tuple[Any, SolverInfo] | None:
        """One Newton step from the iterate, whose residual is ``F_current``: the Jacobian, the linear solve, the line
        search and the divergence guard. Returns a named stop, or None after moving the iterate."""
        solver = self.solver
        # Compute Jacobian
        if self.jac_func is not None:
            J = self.jac_func(self.x)
            self.jacobian_evals += 1
        elif self.use_jax_autodiff:
            # Use JAX automatic differentiation (O(1) Jacobian)
            try:
                J = compute_jacobian(self.F, self.x, self.original_shape, mode="reverse")
                self.jacobian_evals += 1
            except Exception as e:
                # JAX tracing failed (e.g., function uses numpy operations)
                # Fall back to finite differences for this iteration
                # and disable JAX for remaining iterations
                self.use_jax_autodiff = False
                warnings.warn(
                    f"JAX autodiff failed: {e!r}. "
                    "Falling back to finite-difference Jacobian (O(N) complexity). "
                    "For better performance, use JAX-compatible functions (jax.numpy).",
                    RuntimeWarning,
                    stacklevel=self.stacklevel,
                )
                J = solver._finite_difference_jacobian(self.F, self.x)
                self.jacobian_evals += 1
        else:
            # Fallback: finite difference Jacobian (O(N) complexity)
            J = solver._finite_difference_jacobian(self.F, self.x)
            self.jacobian_evals += 1

        # Solve linear system: J δx = -F
        delta_x = solver._solve_linear_system(J, -F_current.flatten(), self.original_shape)

        # Line search (on by default; Issue #1745)
        if solver.line_search:
            alpha = solver._backtracking_line_search(self.F, self.x, delta_x, F_current, norm_of=solver.norm_of)
            if alpha == 0.0:
                return solver._stop(
                    self.x,
                    self.is_scalar,
                    iteration,
                    residual_norm,
                    self.residual_history,
                    self.start_time,
                    self.jacobian_evals,
                    reason="line_search_failed",
                    detail=(
                        "no step along the Newton direction reduced the residual. The "
                        "direction may be wrong (check the Jacobian) or the iterate may "
                        "be at a local minimum of ||F|| that is not a root."
                    ),
                    stacklevel=self.stacklevel + 1,
                )
        else:
            alpha = 1.0

        # Divergence guard, always on. PETSc keeps SNESSetDivergenceTolerance active
        # regardless of line search for the same reason: a run that has grown this far past
        # its starting residual is not going to recover, and the remaining iterations only
        # delay the diagnosis.
        if residual_norm > solver.divergence_tolerance * self.residual_history[0]:
            return solver._stop(
                self.x,
                self.is_scalar,
                iteration,
                residual_norm,
                self.residual_history,
                self.start_time,
                self.jacobian_evals,
                reason="diverged",
                detail=(
                    f"residual grew to {residual_norm:.3e}, more than "
                    f"{solver.divergence_tolerance:g}x the initial {self.residual_history[0]:.3e}."
                ),
                stacklevel=self.stacklevel + 1,
            )

        # Update
        self.x = self.x + alpha * delta_x
        self.steps_taken += 1
        return None

    def exhausted(self, iterations: int | None = None) -> tuple[Any, SolverInfo]:
        """The iterate once the budget is spent: F evaluated there for its residual, without a stop test."""
        solver_time = time.time() - self.start_time
        F_final = self.F(self.x)
        residual_final = self.solver.norm_of(F_final)

        result = self.x.item() if self.is_scalar else self.x
        return result, SolverInfo(
            converged=False,
            iterations=self.solver.max_iterations if iterations is None else iterations,
            residual=float(residual_final),
            residual_history=self.residual_history,
            solver_time=solver_time,
            jacobian_evals=self.jacobian_evals,
        )


class PolicyIterationSolver(NonlinearSolver):
    """
    Policy iteration (Howard's algorithm) for control problems.

    Solves optimal control problems via:
        1. Policy evaluation: Solve value function V^π for fixed policy π
        2. Policy improvement: Update π' = argmax_a Q(s, a, V^π)
        3. Repeat until π = π'

    Control theory: This is Howard's policy iteration algorithm.
    MFG context: Alternates between solving HJB for fixed control and
                 improving control based on value function.

    Algorithm:
        Given: policy_eval(π) → V, policy_improve(V) → π'
        1. Initialize π_0
        2. Loop:
            a. V_k = policy_eval(π_k)
            b. π_{k+1} = policy_improve(V_k)
            c. If π_{k+1} = π_k, stop

    Example:
        >>> def eval_policy(policy):
        ...     # Solve linear system for value given policy
        ...     return value
        >>> def improve_policy(value):
        ...     # Compute optimal policy from value
        ...     return new_policy
        >>> solver = PolicyIterationSolver(max_iterations=20)
        >>> value, policy, info = solver.solve(eval_policy, improve_policy, policy0)

    Notes:
        - Typically faster than value iteration
        - Each step solves linear (not nonlinear) system
        - Natural for control problems with discrete actions
    """

    def __init__(
        self,
        max_iterations: int = 100,
        tolerance: float = 1e-6,
    ):
        """
        Initialize policy iteration solver.

        Args:
            max_iterations: Maximum policy iteration steps
            tolerance: Convergence tolerance on policy change
        """
        if max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {max_iterations}")
        if tolerance <= 0:
            raise ValueError(f"tolerance must be > 0, got {tolerance}")

        self.max_iterations = max_iterations
        self.tolerance = tolerance

    def solve(  # type: ignore[override]
        self,
        policy_eval: Callable[[NDArray], NDArray],
        policy_improve: Callable[[NDArray], NDArray],
        policy0: NDArray,
        **kwargs: Any,
    ) -> tuple[NDArray, NDArray, SolverInfo]:
        """
        Solve optimal control via policy iteration.

        Args:
            policy_eval: Function π → V (evaluate value for policy)
            policy_improve: Function V → π' (improve policy from value)
            policy0: Initial policy guess

        Returns:
            value: Optimal value function
            policy: Optimal policy
            info: Convergence information

        Note:
            Signature intentionally differs from base class (returns 3 values
            instead of 2, has 2 callables instead of 1) for policy iteration
            API clarity.
        """
        import time

        start_time = time.time()
        policy_current = policy0.copy()
        residual_history = []

        for iteration in range(self.max_iterations):
            # Step 1: Policy evaluation
            value_current = policy_eval(policy_current)

            # Step 2: Policy improvement
            policy_new = policy_improve(value_current)

            # Check convergence: ||π_new - π_current||
            policy_diff = policy_new - policy_current
            residual = np.linalg.norm(policy_diff.flatten())
            residual_history.append(float(residual))

            if residual < self.tolerance:
                solver_time = time.time() - start_time
                return (
                    value_current,
                    policy_new,
                    SolverInfo(
                        converged=True,
                        iterations=iteration + 1,
                        residual=residual,
                        residual_history=residual_history,
                        solver_time=solver_time,
                    ),
                )

            policy_current = policy_new

        # Maximum iterations reached
        solver_time = time.time() - start_time
        value_final = policy_eval(policy_current)

        return (
            value_final,
            policy_current,
            SolverInfo(
                converged=False,
                iterations=self.max_iterations,
                residual=residual_history[-1] if residual_history else float("inf"),
                residual_history=residual_history,
                solver_time=solver_time,
            ),
        )
