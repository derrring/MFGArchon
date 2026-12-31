"""
Solvers of a nonlinear system in an array of any shape: `FixedPointSolver` for x = G(x), `NewtonSolver` for F(x) = 0.

The caller gives the norm that the stop reads: a residual that lives on a measure is not bounded by the Euclidean norm
of its entries.

References:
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
# Importable without JAX, which HAS_JAX reports
from mfgarchon.utils.acceleration import HAS_JAX  # noqa: E402
from mfgarchon.utils.acceleration.jax_utils import compute_jacobian  # noqa: E402

_JAX_AVAILABLE = HAS_JAX


class SolverInfo:
    """
    How a solve ended.

    Attributes:
        converged: Whether the stop test was met
        iterations: The length of ``residual_history``. A Newton solve that converges at the last of its B steps has B
            + 1; one that takes B steps without converging has B, and ``residual`` is then that of the iterate the
            last step reached, which the history does not hold
        residual: The last residual, in the solver's norm
        residual_history: The residual of each iteration
        solver_time: The solve's time in seconds
        extra: What the solver adds by name: ``jacobian_evals`` for Newton, and ``reason`` and ``detail`` when Newton
            stops early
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
    The interface: ``x, info = solver.solve(func, x0)``, with x of the shape of x0.

    ``func`` is the map G for `FixedPointSolver`, which solves x = G(x), and the residual F for `NewtonSolver`, which
    solves F(x) = 0.
    """

    @abstractmethod
    def solve(
        self,
        func: Callable[[NDArray], NDArray],
        x0: NDArray,
        **kwargs: Any,
    ) -> tuple[NDArray, SolverInfo]:
        """
        Solve the system that ``func`` defines, from ``x0``.

        Args:
            func: The map or the residual
            x0: The start, an array of any shape or a scalar
            **kwargs: The solver's own arguments

        Returns:
            x: The last iterate, of the shape of x0
            info: How the solve ended
        """


def _solve_bound(tolerance: float | None, own: float | None, solver: str) -> float:
    """The bound one solve's norm test reads: the one it is handed, else the solver's own; a solver built with
    ``tolerance=None`` and handed none is refused."""
    if tolerance is not None:
        return tolerance
    if own is None:
        raise ValueError(f"{solver} was built with tolerance=None, so each solve is handed its bound as tolerance=")
    return own


class FixedPointSolver(NonlinearSolver):
    """
    Damped fixed-point iteration for x = G(x):

        x^{k+1} = (1-ω) x^k + ω G(x^k),    ω in (0, 1]

    ω = 1 is the undamped iteration. A smaller ω converges for some maps on which the undamped iteration does not; it
    is slower where both converge to the same point monotonically.

    Example:
        >>> import numpy as np
        >>> solver = FixedPointSolver(relaxation=0.8, tolerance=1e-6, norm=np.linalg.norm)
        >>> x, info = solver.solve(np.cos, x0=0.5)
        >>> info.converged, round(x, 4)
        (True, 0.7391)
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
        Args:
            relaxation: The damping factor ω
            max_iterations: The largest number of iterations
            tolerance: The bound on the residual ||G(x) - x||, or None for a solver that is handed its bound at each
                solve
            norm_type: 'relative' divides the residual by ||x||; 'absolute' does not
            norm: The norm of ``G(x) - x``, an array shaped like ``x0``. It is required: a caller whose residual lives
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
        holds: Callable[[NDArray], bool] | None = None,
    ) -> tuple[NDArray, SolverInfo]:
        """
        Iterate from ``x0`` until the residual is at most the tolerance.

        Args:
            G: The map, from an array shaped like ``x0`` to another
            x0: The start, an array of any shape or a scalar
            tolerance: This solve's bound on the residual, in place of the solver's own. A solver built with
                ``tolerance=None`` refuses a solve that hands it none.
            holds: A condition on the iterate that the stop asks beside the bound, read at each one

        Returns:
            x: The last iterate, of the shape of x0
            info: How the solve ended
        """
        import time

        bound = _solve_bound(tolerance, self.tolerance, "FixedPointSolver")
        start_time = time.time()
        # An array, also for a scalar x0
        x_current = np.asarray(x0, dtype=float).copy()
        original_shape = np.asarray(x0).shape
        is_scalar = original_shape == ()

        residual_history = []

        for iteration in range(self.max_iterations):
            x_new = G(x_current)

            x_updated = (1 - self.relaxation) * x_current + self.relaxation * x_new

            # The residual of x = G(x) is ||G(x) - x||, whatever the damping. The change of the iterate, ||x_updated -
            # x_current||, is the residual times ω: bounding that would call any iterate converged once ω is small
            # enough.
            diff = x_new - x_current
            residual_abs = self.norm_of(diff)

            if self.norm_type == "relative":
                residual = residual_abs / (self.norm_of(x_current) + 1e-10)
            else:
                residual = residual_abs

            residual_history.append(float(residual))

            if (holds is None or holds(x_current)) and residual <= bound:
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

        solver_time = time.time() - start_time
        result = x_current.item() if is_scalar else x_current
        return result, SolverInfo(
            converged=False,
            iterations=self.max_iterations,
            residual=residual_history[-1] if residual_history else float("inf"),
            residual_history=residual_history,
            solver_time=solver_time,
        )


class NewtonSolver(NonlinearSolver):
    """
    Newton's method for F(x) = 0, with a backtracking line search:

        J(x^k) δx = -F(x^k),    x^{k+1} = x^k + α δx,    J = ∂F/∂x

    The Jacobian is the caller's, or JAX's where F can be traced, or a central finite difference, which evaluates F
    twice for each unknown.

    The convergence is local: quadratic from a start near a root where F is smooth and J regular. From further away
    the line search keeps ||F|| from growing, and the solve can still stop where ||F|| has a local minimum that is not
    a root.

    Example:
        >>> import numpy as np
        >>> solver = NewtonSolver(tolerance=1e-8, norm=np.linalg.norm, use_jax_autodiff=False)
        >>> x, info = solver.solve(lambda x: x**2 - 4, x0=1.0)
        >>> info.converged, round(x, 6)
        (True, 2.0)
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
    ):
        """
        Args:
            max_iterations: The largest number of steps; the iterate that the last one reaches is tested too
            tolerance: The bound on ||F(x)||, or None for a solver that is handed its bound at each solve
            norm: The norm of F, an array shaped like x0. The stop, the line search and the reported residuals all
                read it, so that the line search decreases the quantity the stop bounds; a stop test given to a solve
                as ``converged`` replaces the first. It is required: a caller whose residual lives on a measure says
                so here.
            jacobian: A function x -> ∂F/∂x. None takes JAX or finite differences, by ``use_jax_autodiff``
            sparse: Whether the finite-difference Jacobian is stored as a sparse matrix. The linear solver follows the
                matrix it is given
            line_search: Whether a step is halved until it decreases ||F||. Without it a full step can increase the
                residual and leave a root that the iterate had almost reached
            divergence_tolerance: Stop when the residual is above this multiple of the first one, with the line search
                or without. The default is PETSc's
            finite_diff_epsilon: The step of the finite differences
            use_jax_autodiff: Whether JAX computes the Jacobian:
                - True: yes; ImportError where JAX is not installed
                - False: finite differences
                - "auto" (default): JAX where it is installed

                If JAX cannot trace F, the solve warns and goes on with finite differences.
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
        self.divergence_tolerance = divergence_tolerance
        self.epsilon = finite_diff_epsilon

        if use_jax_autodiff is True and not _JAX_AVAILABLE:
            raise ImportError("JAX is required for autodiff Jacobian but not installed")
        if use_jax_autodiff == "auto":
            self.use_jax = _JAX_AVAILABLE
        else:
            self.use_jax = bool(use_jax_autodiff) and _JAX_AVAILABLE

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
        Take Newton steps from ``x0`` until the stop test is met.

        Args:
            F: The residual, from an array shaped like ``x0`` to another
            x0: The start, an array of any shape or a scalar
            jacobian: This solve's Jacobian, in place of the solver's own
            converged: A stop test ``(x, F(x)) -> (stop, reason)`` in place of ``||F(x)|| <= tolerance``. F and the
                Jacobian do not depend on it.
            tolerance: This solve's bound on ``||F(x)||``, in place of the solver's own. A solver built with
                ``tolerance=None`` refuses a norm test that hands it none.

        Returns:
            x: The last iterate, of the shape of x0
            info: How the solve ended
        """
        bound = _solve_bound(tolerance, self.tolerance, "NewtonSolver") if converged is None else None
        run = self.run(F, x0, jacobian)

        def meets(F_current: NDArray, residual_norm: float) -> bool:
            return residual_norm <= bound if converged is None else converged(run.x, F_current)[0]

        for iteration in range(self.max_iterations):
            F_current, residual_norm = run.evaluate()
            if meets(F_current, residual_norm):
                return run.converged(iteration, residual_norm)
            stopped = run.step(F_current, residual_norm, iteration)
            if stopped is not None:
                return stopped
        return run.exhausted(meets=meets)

    def run(
        self, F: Callable[[NDArray], NDArray], x0: NDArray, jacobian: Callable[[NDArray], Any] | None = None
    ) -> NewtonRun:
        """One solve's state. `NewtonRun.step` is the one implementation of a Newton step: `solve`'s loop is made of
        it, and so is the Newton phase of a coupled solve."""
        return NewtonRun(self, F, x0, jacobian)

    def _finite_difference_jacobian(
        self,
        F: Callable[[NDArray], NDArray],
        x: NDArray,
    ) -> NDArray | sparse.spmatrix:
        """
        The Jacobian by central differences:

            J[i,j] ≈ (F(x + ε·e_j)[i] - F(x - ε·e_j)[i]) / (2ε)

        Central and not one-sided, because an upwind residual is only piecewise smooth, and symmetric data puts an
        iterate exactly on a kink. A one-sided quotient there gives the slope of one branch, and the step built from
        it is one that the line search has to cut short; the central quotient gives the mean of the two slopes. It
        costs two evaluations of F per unknown.
        """
        x_flat = x.flatten()
        n = len(x_flat)

        if self.use_sparse:
            J = sparse.lil_matrix((n, n), dtype=np.float64)
        else:
            J = np.zeros((n, n), dtype=np.float64)

        for j in range(n):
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
        """Solve J·δx = rhs, and give δx the shape of the iterate."""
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
        """Stop early under a name, with a warning.

        A step that cannot be found and a residual that has diverged are not a spent budget, and a caller acts on
        them differently. ``reason`` and ``detail`` go to ``info.extra``.
        """
        warnings.warn(f"Newton stopped: {reason}. {detail}", RuntimeWarning, stacklevel=stacklevel)
        return (
            x_current.item() if is_scalar else x_current,
            SolverInfo(
                converged=False,
                # iterations == len(residual_history), as on every other way out
                iterations=iteration + 1,
                residual=float(residual),
                residual_history=residual_history,
                solver_time=time.time() - start_time,
                # By name and not as extra={...}: `SolverInfo` takes **extra, so a keyword named `extra` would nest one
                # level deeper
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
        The step length α of the first of 1, 1/2, 1/4, ... that decreases the residual enough (Armijo's rule):

            ||F(x + α·δx)|| <= (1 - c·α)·||F(x)||

        in ``norm_of``, the norm that the solve's stop reads. 0.0 when none of the first 20 does.
        """
        alpha = alpha_init
        norm_F_x = norm_of(F_x)

        for _ in range(20):
            x_trial = x + alpha * delta_x
            F_trial = F(x_trial)
            norm_F_trial = norm_of(F_trial)

            if norm_F_trial <= (1.0 - c * alpha) * norm_F_x:
                return alpha

            alpha *= rho

        # 0.0 and not the last tiny α: a step that does not reduce the residual is not taken, and the caller stops the
        # solve.
        return 0.0


class NewtonRun:
    """One Newton solve's state: the iterate, its residual history, the Jacobian evaluations, and whether JAX is still
    used for the Jacobian (a tracing failure turns it off for the rest of the solve). Built by `NewtonSolver.run`.

    Each iteration is `evaluate`, then the caller's stop test, then `step`. ``stacklevel`` places a warning that
    `step` raises at the caller of the method that calls it.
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
        # An array, also for a scalar x0
        self.x = np.asarray(x0, dtype=float).copy()
        self.original_shape = np.asarray(x0).shape
        self.is_scalar = self.original_shape == ()
        self.residual_history: list[float] = []
        # The steps that moved the iterate: until one has, the iterate is where the solve began
        self.steps_taken = 0
        self.jacobian_evals = 0
        self.jac_func = jacobian or solver.jacobian_func
        # Turned off if JAX cannot trace F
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
        if self.jac_func is not None:
            J = self.jac_func(self.x)
            self.jacobian_evals += 1
        elif self.use_jax_autodiff:
            try:
                J = compute_jacobian(self.F, self.x, self.original_shape, mode="reverse")
                self.jacobian_evals += 1
            except Exception as e:
                # JAX cannot trace F, as when F calls NumPy: finite differences now and for the rest of the solve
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
            J = solver._finite_difference_jacobian(self.F, self.x)
            self.jacobian_evals += 1

        delta_x = solver._solve_linear_system(J, -F_current.flatten(), self.original_shape)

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
            if not np.all(np.isfinite(delta_x)):
                return solver._stop(
                    self.x,
                    self.is_scalar,
                    iteration,
                    residual_norm,
                    self.residual_history,
                    self.start_time,
                    self.jacobian_evals,
                    reason="step_not_finite",
                    detail="the residual or the Jacobian is not finite at the iterate, or the Jacobian is singular.",
                    stacklevel=self.stacklevel + 1,
                )

        # With the line search or without: a residual this far above its start does not come back, and more steps only
        # delay the stop.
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

        self.x = self.x + alpha * delta_x
        self.steps_taken += 1
        return None

    def exhausted(
        self, iterations: int | None = None, *, meets: Callable[[NDArray, float], bool] | None = None
    ) -> tuple[Any, SolverInfo]:
        """The iterate once the budget of steps is spent. ``meets`` is the caller's stop test, applied to the iterate
        the last step reached; without one, that iterate is reported not converged, whatever its residual."""
        spent = self.solver.max_iterations if iterations is None else iterations
        F_final = self.F(self.x)
        residual_final = float(self.solver.norm_of(F_final))
        if meets is not None and meets(F_final, residual_final):
            self.residual_history.append(residual_final)
            return self.converged(spent, residual_final)

        solver_time = time.time() - self.start_time
        result = self.x.item() if self.is_scalar else self.x
        return result, SolverInfo(
            converged=False,
            iterations=spent,
            residual=residual_final,
            residual_history=self.residual_history,
            solver_time=solver_time,
            jacobian_evals=self.jacobian_evals,
        )
