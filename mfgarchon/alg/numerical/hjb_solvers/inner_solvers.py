"""
The nonlinear solve of one time step of an HJB equation: what the library hands it, and the solvers it ships.

An inner solver is a callable ``inner_solver(step) -> u``. It reads the step's equation F(u) = 0 from an `HJBStep`, and
returns its last iterate, solved or not. The library judges that iterate by the step's own stop, reports a step that
failed, and keeps the boundary conditions, so an inner solver decides how a step is solved and not what its answer is.
`InnerNewton`, `InnerPolicyIteration` and `InnerFixedPoint` are written against the same step as a caller's own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse.linalg import spsolve

from mfgarchon.types.callable_protocols import (
    JACOBIAN_SLOTS,
    BoundCallable,
    CallableRefusedError,
    bind_user_callable,
)
from mfgarchon.utils.exceptions import InnerSolveFailure
from mfgarchon.utils.numerical import NewtonSolver

from . import base_hjb

if TYPE_CHECKING:
    from collections.abc import Callable

    import scipy.sparse as sparse
    from numpy.typing import NDArray

    from mfgarchon.core.mfg_problem import MFGProblem, SpatialMeasure


class HJBStep:
    """
    One implicit time step of an HJB equation, F(u) = 0, as an inner solver reads it. The library builds it.

    F is ``(u - u_next) / dt + H(t, x, grad u, m) - D Lap u - S`` as the HJB solver discretizes it, and ``u - g`` at a
    Dirichlet node. Its attributes and ``residual(u)`` are on the grid's shape and read-only: copy one before writing to
    it.

    Attributes:
        guess: The iterate to start from
        u_next: u at the next time level, t + dt
        density: The density m that the step reads
        time: t, the time of the level the step solves for
        dt: The time step
        walls: True at each Dirichlet node
        level: A constant that the library took out of ``u_next`` and ``guess``, and adds to the answer. F reads u
            through its differences, so it is the same step with less rounding. A solver that needs the value function
            itself reads ``u + level``.
        convex: True where the library knows that F is the largest of the linear steps under each control, and each of
            them monotone. Newton's step is then a step of policy iteration, and full steps converge from any start. A
            Hamiltonian class of your own gives False.
    """

    def __init__(
        self,
        problem: MFGProblem,
        *,
        guess: NDArray,
        u_next: NDArray,
        density: NDArray,
        time: float,
        walls: NDArray,
        wall_values: NDArray,
        level: float,
        convex: bool,
        residual: Callable[[NDArray], NDArray],
        matrix: Callable[[NDArray], sparse.csr_matrix],
        control: Callable[[NDArray], NDArray],
        equation: Callable[[NDArray], tuple[sparse.csr_matrix, NDArray]],
        refuse_without_controls: Callable[[], None],
        measure: SpatialMeasure,
        rtol: float,
        bound: float,
    ) -> None:
        self.guess, self.u_next, self.density, self.walls = map(_read_only, (guess, u_next, density, walls))
        self.time, self.dt, self.level, self.convex = time, float(problem.dt), level, convex
        self._problem, self._measure, self._rtol, self._bound = problem, measure, rtol, bound
        self._wall_values, self._evaluate, self._assemble = wall_values, residual, matrix
        self._control, self._equation, self._refuse_without_controls = control, equation, refuse_without_controls
        # What was computed last, each beside a copy of its iterate: a solver may write into the array it passed. A reader
        # takes the pair once, since another thread of the solver's can replace it.
        self._residual_at: tuple[NDArray, NDArray] | None = None
        self._matrix_at: tuple[NDArray, sparse.csr_matrix] | None = None
        self._judged: tuple[NDArray, bool, str] | None = None
        #: The iterates that were judged
        self._iterates = 0

    def residual(self, u: NDArray) -> NDArray:
        """F(u), on the grid's shape."""
        u = self._on_the_grid(u, "residual")
        last = self._residual_at
        if last is None or not _same(last[0], u):
            last = self._residual_at = (u.copy(), _read_only(self._evaluate(u)))
        return last[1]

    def matrix(self, u: NDArray) -> sparse.csr_matrix:
        """F'(u), (N, N) with its nodes in C order. The row of a Dirichlet node is the identity's."""
        return self._own_matrix(self._on_the_grid(u, "matrix")).copy()

    def control(self, u: NDArray) -> NDArray:
        """The control that minimises at ``u``, shape (N, d, 2) with the nodes in C order: on each axis the rates, at
        least 0, at which it moves to the left and to the right neighbour. At a local maximum of u it can move to both,
        which one velocity does not say.

        A step has controls on the upwind scheme, for a `SeparableHamiltonian` of that class exactly. Their running cost is
        the control cost's `lagrangian`, which is finite beyond the control set too, in a cost of the caller's own as in
        the library's (`ControlCostBase.effective_domain`). Another step is refused by name, here and in `equation`."""
        self._refuse_without_controls()
        return self._control(self._on_the_grid(u, "control"))

    def equation(self, control: NDArray) -> tuple[sparse.csr_matrix, NDArray]:
        """``(A, b)``, with A u = b the step under ``control``, any rates of `control`'s shape that are at least 0. A is
        (N, N) and b has shape (N,). For a convex control cost F(u) is the largest A u - b over the controls that the cost
        admits, reached at ``control(u)``.

        A cost with a control set admits a control whose speed on each axis is in its `effective_domain`: sqrt(l^2 + r^2)
        for the rates l and r, or l + r under 'rouy_tourin'. That is not checked, and beyond it A u - b can exceed F(u)."""
        self._refuse_without_controls()
        rates = real_array(control, (self.guess.size, self.guess.ndim, 2), "step.equation(control) was handed")
        if not np.all(rates >= 0):
            raise CallableRefusedError(
                f"step.equation(control) was handed {np.sum(~(rates >= 0))} rate(s) below 0 or not a number. A control is "
                "two rates on each axis, to the left and to the right neighbour, and not a velocity with a sign."
            )
        return self._equation(rates)

    def norm(self, r: NDArray) -> float:
        """The norm that the stop reads, L2 in the problem's measure."""
        return base_hjb.hjb_residual_norm(r, self._measure)

    def solved(self, u: NDArray) -> bool:
        """Whether ``u`` solves the step, which is the test that the library applies to what the solver returns. The
        report of a failed step gives as its steps the iterates that were tested here, less the first. One that is
        tested twice in a row counts once."""
        return self._verdict(u)[0]

    def failure(self, u: NDArray, t_idx: int, name: str) -> InnerSolveFailure:
        """The report of a step that ``u``, what the inner solver ``name`` returned, does not solve."""
        _, why = self._verdict(u)
        return InnerSolveFailure(
            t_idx=t_idx,
            residual=self.norm(self.residual(u)),
            tolerance=self._bound,
            steps=self._iterates - 1,
            reason=f"the inner solver {name!r} did not converge{why}",
            measure="the measure's L2 norm of the step's residual",
        )

    def _verdict(self, u: NDArray) -> tuple[bool, str]:
        u = self._on_the_grid(u, "solved")
        last = self._judged
        if last is None or not _same(last[0], u):
            self._iterates += 1
            last = self._judged = (u.copy(), *self._judge(u))
        return last[1], last[2]

    def _judge(self, u: NDArray) -> tuple[bool, str]:
        """Whether ``u`` solves the step, and what the report adds where it does not: how far it is off a wall's value, or
        the error that the matrix raised."""
        F = self.residual(u)
        held, off = base_hjb.walls_hold(
            self._rtol, self._bound, self._measure, u, self.walls, self._wall_values, self._problem
        )
        norm = self.norm(F)
        if not np.isfinite(norm):
            # Where the iterate or the data overflow, so does each bound, and says nothing
            return False, off
        if not held or norm <= self._bound:
            return held, off
        try:
            return base_hjb.solved_to_rounding(
                self._rtol, self._measure, F, norm, lambda: self._own_matrix(u), u, self.u_next, self._problem
            ), off
        except (ValueError, RuntimeError, ArithmeticError) as error:
            # A computation's failure, as where the Hamiltonian's `dp` is not finite or is not to be had here. A solver that
            # reads the matrix gets it from `matrix`. One that needs none, or brings its own because of it, is judged by the
            # bound alone, and the report of a failed step names it. Any other error is one in the caller's code, and leaves.
            return False, f"{off}, and the library's matrix could not be built there ({type(error).__name__}: {error})"

    def _own_matrix(self, u: NDArray) -> sparse.csr_matrix:
        last = self._matrix_at
        if last is None or not _same(last[0], u):
            last = self._matrix_at = (u.copy(), self._assemble(u))
        return last[1]

    def _on_the_grid(self, u: Any, reader: str) -> NDArray:
        return real_array(u, self.guess.shape, f"step.{reader}(u) was handed")


def _same(a: NDArray, b: NDArray) -> bool:
    return np.array_equal(a, b, equal_nan=True)


def _read_only(values: NDArray) -> NDArray:
    view = np.asarray(values).view()
    view.flags.writeable = False
    return view


def real_array(value: Any, shape: tuple[int, ...], said: str) -> NDArray:
    """``value`` as doubles where it is a real array of ``shape``. Anything else is refused, ``said`` naming what gave
    it."""
    if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype.kind not in "iuf":
        what = type(value).__name__
        if isinstance(value, np.ndarray):
            what = f"an array of shape {value.shape}, dtype {value.dtype}"
        raise CallableRefusedError(f"{said} {what}, and a real NumPy array of shape {shape} is read there.")
    return value.astype(float, copy=False)


@dataclass(frozen=True, kw_only=True)
class InnerNewton:
    """
    Newton's method, ``inner_solver="newton"`` at its defaults.

    It takes its steps in full in 1-D, and above it where ``step.convex`` holds and it has no ``jacobian``; elsewhere a
    line search shortens them.

    Attributes:
        max_iterations: The largest number of steps. Beside a Dirichlet exit far below the terminal value a time step can
            need about one per node of an axis where the noise is small, and hundreds with the line search: raise it
            there.
        jacobian: The matrix of the step, ``jacobian(t, u, m)`` read by the names it declares, in place of the step's
            own. None (default) takes that one.
            - It returns the derivative in u of `HJBStep`'s F, the time term's ``I / dt`` included: a real (N, N)
              matrix, scipy.sparse or ndarray, one row per equation and one column per node, in C order.
            - ``u`` is the iterate with the step's level in it and ``m`` the density the step reads, copies on the
              grid's shape. ``t`` is the time of the level the step solves for.
            - The row of a Dirichlet node is the step's own, and what the callable puts there is not read.
            - It steers the iteration and does not enter the stop, which reads F: a wrong matrix costs steps, or the
              step fails. Where F has one root, as for a monotone scheme, the answer is the default's to the tolerance;
              'gradient_centered' is not monotone in general.
            - It is called with ``(t, u, m)`` and nothing else. The ``volatility=`` and ``cross_density=`` of
              `solve_hjb_system` do not reach it, and ``m`` is this population's density alone: under either, the terms
              they change are the caller's to write into the matrix.
        linear_solve: ``linear_solve(A, b, x0) -> x``, an x near x0 with A x = b, for the linear system of each step. A
            is a scipy.sparse CSR matrix, and b, x0 and x have shape (N,). None (default) is a direct solve, whose cost
            grows fast above two dimensions. A loose solve costs steps and not accuracy, since the stop reads F.
    """

    max_iterations: int = base_hjb.DEFAULT_NEWTON_MAX_ITERATIONS
    jacobian: Callable[..., NDArray | sparse.spmatrix] | None = None
    linear_solve: Callable[[sparse.csr_matrix, NDArray, NDArray], NDArray] | None = None
    _bound: BoundCallable | None = field(init=False, repr=False, compare=False, default=None)

    def __post_init__(self) -> None:
        base_hjb.checked_inner_budget(self.max_iterations, "max_iterations", "InnerNewton")
        if self.jacobian is not None:
            object.__setattr__(
                self, "_bound", bind_user_callable(self.jacobian, JACOBIAN_SLOTS, role="jacobian of InnerNewton")
            )
        _refuse_what_is_no_callable(self.linear_solve, "InnerNewton: linear_solve", "(A, b, x0) -> x")

    def __call__(self, step: HJBStep) -> NDArray:
        newton = NewtonSolver(
            max_iterations=self.max_iterations,
            tolerance=None,
            norm=step.norm,
            linear_solve=_checked_linear_solve(self.linear_solve, "InnerNewton"),
        )
        # A full step can raise the residual on the way, as where a wall's value first reaches the nodes beside it. In 1-D
        # a line search would lose steps that full ones solve, for a user's own H and on the centered scheme.
        if step.guess.ndim == 1 or (step.convex and self._bound is None):
            newton.line_search = False
            newton.divergence_tolerance = np.inf
        u, _ = newton.solve(
            step.residual,
            step.guess,
            jacobian=lambda u: self._matrix(step, u),
            converged=lambda u, F: (step.solved(u), ""),
        )
        return u

    def _matrix(self, step: HJBStep, u: NDArray) -> sparse.csr_matrix:
        if self._bound is None:
            return step.matrix(u)
        return base_hjb.matrix_of_a_callable(
            self._bound,
            u + step.level,
            step.density,
            step.walls,
            lambda with_level: step.residual(with_level - step.level),
            step.time,
        )


@dataclass(frozen=True, kw_only=True)
class InnerPolicyIteration:
    """
    Policy iteration, ``inner_solver="policy_iteration"`` at its defaults, which are Howard's method: each round solves the
    step's equation under a control, and then improves the control. `HJBStep.control` says which steps have controls.

    At its defaults its iterates are those of Newton's method in full steps, for any convex control cost.

    Attributes:
        max_iterations: The largest number of rounds
        linear_solve: ``linear_solve(A, b, x0) -> x``, an x near x0 with A x = b, for the equation of each round. A is a
            scipy.sparse CSR matrix, b, x0 and x have shape (N,), and x0 is the round before's u. None (default) is a
            direct solve. A few sweeps from x0 in its place are modified policy iteration.
        improve: ``improve(step, u, control) -> control``, the next round's control from u and the control that gave it.
            None (default) takes ``step.control(u)``, the minimising one at every node. One that changes the control at one
            node a round is single-state improvement. The first round's control is ``step.control(step.guess)``.
    """

    max_iterations: int = base_hjb.DEFAULT_NEWTON_MAX_ITERATIONS
    linear_solve: Callable[[sparse.csr_matrix, NDArray, NDArray], NDArray] | None = None
    improve: Callable[[HJBStep, NDArray, NDArray], NDArray] | None = None

    def __post_init__(self) -> None:
        base_hjb.checked_inner_budget(self.max_iterations, "max_iterations", "InnerPolicyIteration")
        _refuse_what_is_no_callable(self.linear_solve, "InnerPolicyIteration: linear_solve", "(A, b, x0) -> x")
        _refuse_what_is_no_callable(self.improve, "InnerPolicyIteration: improve", "(step, u, control) -> control")

    def __call__(self, step: HJBStep) -> NDArray:
        solve = _checked_linear_solve(self.linear_solve, "InnerPolicyIteration") or (lambda A, b, x0: spsolve(A, b))
        improve = self.improve or (lambda step, u, control: step.control(u))
        # Taken before the start is judged, so that a step without controls is refused whatever its data are
        u, control = step.guess, step.control(step.guess)
        for rounds in range(self.max_iterations):
            # Where F is not finite there is no control to take, and the step has failed
            if step.solved(u) or not np.all(np.isfinite(step.residual(u))):
                break
            if rounds:
                control = improve(step, u, control)
            u = solve(*step.equation(control), u.flatten()).reshape(u.shape)
        return u


@dataclass(frozen=True, kw_only=True)
class InnerFixedPoint:
    """
    The damped fixed point u <- u - relaxation dt F(u), ``inner_solver="fixed_point"`` at its defaults. It needs no
    matrix, and converges only where dt is small for the grid: at relaxation 1, about where 4 d D dt / dx^2 < 1.

    Attributes:
        max_iterations: The largest number of steps
        relaxation: The damping, in (0, 1]
    """

    max_iterations: int = base_hjb.DEFAULT_NEWTON_MAX_ITERATIONS
    relaxation: float = 1.0

    def __post_init__(self) -> None:
        base_hjb.checked_inner_budget(self.max_iterations, "max_iterations", "InnerFixedPoint")
        if not 0 < self.relaxation <= 1.0:
            raise ValueError(f"InnerFixedPoint: relaxation must be in (0, 1], got {self.relaxation!r}")

    def __call__(self, step: HJBStep) -> NDArray:
        # F is u - g at a Dirichlet node, with no time step in it
        factor = self.relaxation * np.where(step.walls, 1.0, step.dt)
        u = step.guess
        for _ in range(self.max_iterations):
            if step.solved(u):
                break
            u = u - factor * step.residual(u)
        return u


#: The names that ``inner_solver=`` takes, each the object at its defaults.
INNER_SOLVERS: dict[str, type] = {
    "newton": InnerNewton,
    "policy_iteration": InnerPolicyIteration,
    "fixed_point": InnerFixedPoint,
}


def _refuse_what_is_no_callable(value: Any, said: str, form: str) -> None:
    if value is not None and not callable(value):
        raise TypeError(f"{said} is {value!r}; it takes a callable {form}.")


def _checked_linear_solve(
    linear_solve: Callable[[sparse.csr_matrix, NDArray, NDArray], NDArray] | None, owner: str
) -> Callable[[sparse.csr_matrix, NDArray, NDArray], NDArray] | None:
    """``linear_solve`` with its return checked, or None for None."""
    if linear_solve is None:
        return None
    name = getattr(linear_solve, "__name__", type(linear_solve).__name__)
    return lambda A, b, x0: real_array(linear_solve(A, b, x0), b.shape, f"{owner}: linear_solve {name!r} returned")


def checked_inner_solver(inner_solver: Any, solver: str) -> Callable[[HJBStep], NDArray]:
    """The callable that ``inner_solver=`` names or is; anything else is refused by name."""
    if isinstance(inner_solver, str) and inner_solver in INNER_SOLVERS:
        return INNER_SOLVERS[inner_solver]()
    if isinstance(inner_solver, (str, type)) or not callable(inner_solver):
        refusal = ValueError if isinstance(inner_solver, str) else TypeError
        raise refusal(
            f"{solver}: inner_solver is {inner_solver!r}; it takes one of {sorted(INNER_SOLVERS)}, or a callable "
            "inner_solver(step) -> u, such as InnerNewton(max_iterations=50)."
        )
    return inner_solver


def inner_solver_name(inner_solver: Callable[[HJBStep], NDArray]) -> str:
    """What a report calls ``inner_solver``: its name in `INNER_SOLVERS`, or the function's or the class's own."""
    names = {built_in: name for name, built_in in INNER_SOLVERS.items()}
    return names.get(type(inner_solver)) or getattr(inner_solver, "__name__", type(inner_solver).__name__)
