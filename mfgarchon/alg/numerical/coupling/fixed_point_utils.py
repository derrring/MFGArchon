"""
What the coupled solvers share: the cold start, the verdict on a sweep and what can overrule it, the stops, and how
the value function reaches the FP solver.
"""

from __future__ import annotations

import functools
import time
from collections import Counter
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Concatenate, ParamSpec, TypeVar

import numpy as np

from mfgarchon.alg.base_solver import InnerSolveRecord
from mfgarchon.alg.numerical.hjb_solvers.base_hjb import density_the_hjb_step_reads
from mfgarchon.core.hamiltonian import HEvalState, _population_rows, checked_control
from mfgarchon.geometry.grids.tensor_grid import geometry_grid_axes
from mfgarchon.operators.differential.constructors import require_uniform_grid
from mfgarchon.operators.stencils.finite_difference import gradient_central_on_axis
from mfgarchon.utils.convergence.convergence_metrics import refuse_non_finite_change
from mfgarchon.utils.exceptions import InnerSolveFailure
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.mfg_logging.solve_log import SolveLog

from .base_mfg import call_handed
from .coupled_result import MassInvariant

logger = get_logger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from mfgarchon.alg.numerical.fp_solvers.base_fp import BaseFPSolver, DriftConvention
    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.utils.solver_result import SolverResult

_Solver = TypeVar("_Solver")
_Params = ParamSpec("_Params")
_Result = TypeVar("_Result", bound="SolverResult")


def cold_start_density_at_level(M_initial: np.ndarray, fp_solver: BaseFPSolver, level: int) -> np.ndarray:
    """A cold start's density at the later level ``level`` (1, ..., Nt): ``M_initial``, except at a node whose value
    the FP solver's step prescribes, which holds the step's value at that level
    (`BaseFPSolver.prescribed_density`).

    Each sweep blends the FP's density into the iterate, so a node started off its prescribed value p would keep a
    remnant prod_j (1 - theta_j) (M_initial - p) after any finite number of damped sweeps.

    Raises:
        TypeError: ``fp_solver``'s class (``__class__``, which ``isinstance`` reads) does not define
            ``prescribed_density``
    """
    if getattr(fp_solver.__class__, "prescribed_density", None) is None:
        raise TypeError(
            f"{fp_solver.__class__.__name__} does not define `prescribed_density`, which a cold start asks for the "
            "density the FP's step holds at a node: define it on the class, or forward it there to the solver it wraps "
            "(an instance attribute or `__getattr__` is not read), returning the flat indices its step holds whatever it "
            "is handed and their values; subclassing `BaseFPSolver` gives None, which is right only where its step holds "
            "no node (#2991)"
        )
    prescribed = fp_solver.prescribed_density(level)
    if prescribed is None:
        return M_initial
    nodes, values = prescribed
    held = np.array(M_initial, dtype=np.float64, copy=True)
    held.flat[nodes] = values  # C-order positions whatever the copy's layout; reshape(-1) of an F-order copy is a copy
    return held


def cold_start_iterate(M_initial: np.ndarray, fp_solver: BaseFPSolver, Nt: int) -> np.ndarray:
    """A cold start's whole density iterate, levels 0, ..., Nt stacked on a new first axis: ``M_initial`` at level 0
    and `cold_start_density_at_level` at each later level."""
    return np.stack([M_initial] + [cold_start_density_at_level(M_initial, fp_solver, n) for n in range(1, Nt + 1)])


def check_convergence_criteria(
    l2distu_rel: float,
    l2distm_rel: float,
    l2distu_abs: float,
    l2distm_abs: float,
    tol_picard: float,
    absolute_tolerance: float | None = None,
) -> tuple[bool, str]:
    """Whether a sweep's change meets the outer tolerance.

    The four changes are what ``sweep_change`` returns for the map's output against its input. A solver of several
    fields (populations, regimes, graph nodes) passes, for each of the four, the largest over its fields, each in
    its own measure (`~mfgarchon.utils.convergence.worst_sweep_change`).

    - ``tol_picard`` bounds the larger relative change, of u and of m (``docs/user/CONVENTIONS.md`` § 9): a density
      that settles while the value function diverges has not converged.
    - ``absolute_tolerance``, when given, must also bound the larger absolute change. It is ``None`` by default,
      and then no absolute change is compared.

    Raises:
        ValueError: One of the four changes is NaN or infinite; the message names it. ``max`` would drop a NaN in
            its second argument

    Returns:
        ``(converged, reason)``; ``reason`` is empty when not converged

    Example:
        >>> check_convergence_criteria(1e-7, 1e-8, 3.0, 2.0, 1e-6)
        (True, 'Converged: Rel err 1.0e-07 < tol 1.0e-06')
        >>> check_convergence_criteria(1e-7, 1e-8, 3.0, 2.0, 1e-6, absolute_tolerance=1e-6)
        (False, '')
    """
    refuse_non_finite_change(
        {"l2distu_rel": l2distu_rel, "l2distm_rel": l2distm_rel, "l2distu_abs": l2distu_abs, "l2distm_abs": l2distm_abs}
    )
    max_rel_err = max(l2distu_rel, l2distm_rel)
    max_abs_err = max(l2distu_abs, l2distm_abs)
    absolute_met = absolute_tolerance is None or max_abs_err < absolute_tolerance
    if max_rel_err < tol_picard and absolute_met:
        reason = f"Converged: Rel err {max_rel_err:.1e} < tol {tol_picard:.1e}"
        if absolute_tolerance is not None:
            reason += f", Abs err {max_abs_err:.1e} < absolute_tolerance {absolute_tolerance:.1e}"
        return True, reason
    return False, ""


def read_inner_solve_failures(solver: object) -> tuple | None:
    """What a solver says about the inner solves of its latest solve, or ``None`` if it cannot say. An object with a
    ``solve_hjb_system`` or a ``solve_fp_system`` and no ``inner_solve_failures`` is a supported solver that does not
    track them. One that has the method answers a tuple or a list of `InnerSolveFailure`, or ``None``.
    """
    method = getattr(solver, "inner_solve_failures", None)
    failures = method() if callable(method) else None
    if failures is None:
        return None
    if not isinstance(failures, (tuple, list)) or not all(isinstance(each, InnerSolveFailure) for each in failures):
        raise TypeError(
            f"{type(solver).__name__}.inner_solve_failures() returned {failures!r}. It answers a tuple or a list of "
            "mfgarchon.utils.exceptions.InnerSolveFailure, empty where every step was solved, or None if it does not "
            "track them."
        )
    return tuple(failures)


def refuse_a_shared_solver(solvers: Iterable[object], coupler: str, equation: str = "HJB") -> None:
    """Refuse one solver object that can record a failed step in several slots of a coupled solve: every HJB solver, and
    an FP solver whose step can miss its stop (``iterates_in_a_step``).

    A solver's record is of its latest solve, so an object that fills two nodes or regimes would report the last
    one's only, and the failed steps of the others would not be seen. The check is by identity, of the objects
    handed over: a solver hidden behind distinct wrappers is not seen.
    """
    slots = list(solvers)
    filled = Counter(id(solver) for solver in slots)
    for solver in slots:
        if filled[id(solver)] > 1:
            raise ValueError(
                f"{coupler}: one {equation} solver object, a {type(solver).__name__}, fills {filled[id(solver)]} of its "
                f"slots. Pass one {equation} solver per slot (#2644): a solver's record is its latest solve, so the earlier slots of a "
                "shared one could not be read."
            )


def read_inner_solve_failures_of(solvers: Iterable[object]) -> tuple | None:
    """What a coupled solve's HJB solvers, or its FP solvers, say about their latest solves, together: ``None`` when none
    of them tracks its inner solves, else every recorded step of every one that does.

    Each slot has its own solver (`refuse_a_shared_solver`), so each record is its slot's in the last sweep
    that reached it. A sweep that a diverged HJB ends early leaves the later slots with the previous sweep's
    record; that result is not converged."""
    records = [read_inner_solve_failures(solver) for solver in solvers]
    tracked = [record for record in records if record is not None]
    return None if not tracked else tuple(failure for record in tracked for failure in record)


@contextmanager
def inner_failures_recorded(solvers: Iterable[Any]) -> Iterator[None]:
    """While a coupled solve runs, a solver whose ``on_inner_failure`` is "raise" records instead, so that the
    coupled solve reads a failure at its verdict and does not stop at an exception partway. The policy is restored
    after. A solver without the attribute is left alone. The library's own records start empty, so that a route which
    runs no solve of one of them does not read an earlier solve's.
    """
    switched: list = []
    # Every write is inside the try, and only what was written is restored.
    try:
        for solver in solvers:
            if isinstance(solver, InnerSolveRecord):
                solver._inner_solve_failures = None
            if getattr(solver, "on_inner_failure", None) == "raise":
                solver.on_inner_failure = "record"
                switched.append(solver)
        yield
    finally:
        for solver in switched:
            solver.on_inner_failure = "raise"


@contextmanager
def negative_density_recorded(fp_solvers: Iterable[Any]) -> Iterator[None]:
    """While a coupled solve runs, an FP solver that keeps a negative value records it instead of warning at each
    sweep, and the coupled solve reports on the density it returns. The record starts empty, so that a solve which
    raises before any FP step does not report an earlier solve's. A solver without the attribute is left alone."""
    switched: list = []
    try:
        for solver in fp_solvers:
            if getattr(solver, "reports_negative_density", False):
                solver.last_negative_density = None
            if getattr(solver, "on_negative_density", None) == "warn":
                solver.on_negative_density = "record"
                switched.append(solver)
        yield
    finally:
        for solver in switched:
            solver.on_negative_density = "warn"


def _report_negative_density(result: SolverResult, fp_solvers: list[Any]) -> None:
    """One warning per solver, and ``fp_negative_density`` in the result's metadata, for the density that the result
    returns: the last sweep's step can differ from it by the damping. On a route with several components, component
    k's density is ``result.M[k]``, read by its own FP solver."""
    per_solver = [result.M] if result.components is None else list(result.M)
    reports: list[dict[str, Any] | None] = []
    for solver, density in zip(fp_solvers, per_solver, strict=True):
        if not getattr(solver, "reports_negative_density", False):
            reports.append(None)
            continue
        # The density the result returns, copied (`call_handed`)
        report = call_handed(solver.negative_density_of, density)
        solver.warn_negative_density(report)
        reports.append(report)
    if any(report is not None for report in reports):
        result.metadata["fp_negative_density"] = reports[0] if len(reports) == 1 else reports


#: The ``stacklevel`` of a warning a decorated ``solve`` raises for its caller: `verdict_reads_inner_failures`' wrapper
#: is one frame between the two.
SOLVE_CALLER_STACKLEVEL = 3


def verdict_reads_inner_failures(
    hjb_solvers_of: Callable[[Any], list[object]],
    *,
    fp_solvers_of: Callable[[Any], list[Any]],
    check: bool = True,
    failures_of: Callable[[Any], dict[str, tuple | None]] | None = None,
) -> Callable[
    [Callable[Concatenate[_Solver, _Params], _Result]],
    Callable[Concatenate[_Solver, _Params], _Result],
]:
    """Decorate a coupled solver's ``solve`` so that a result reported converged over a failed inner HJB or FP step of
    the last sweep is not converged.

    While the solve runs, its solvers record their inner failures (`inner_failures_recorded`); one solver object in
    several slots is refused before it (`refuse_a_shared_solver`). `NewtonMFGSolver` takes ``check=False``: its last
    solves can be a probe of the Jacobian, so it reads the records in its own verdict, where the latest solves are the
    accepted iterate's, and hands them over through ``failures_of``. ``fp_solvers_of`` gives one FP solver per density
    that the result returns, which the report of a negative density it kept reads as well.

    It also writes the result's ``inner_hjb_failures`` and ``inner_fp_failures``, the records that the verdict read, and
    ``execution_time``, that of the wrapped solve, on every coupled route. The solve runs inside its log
    (`SolveLog`), whose last record holds the verdict of the result, or the exception that ended the solve.
    """

    def decorate(
        solve: Callable[Concatenate[_Solver, _Params], _Result],
    ) -> Callable[Concatenate[_Solver, _Params], _Result]:
        @functools.wraps(solve)
        def wrapper(self: _Solver, /, *args: _Params.args, **kwargs: _Params.kwargs) -> _Result:
            with SolveLog() as log:
                solvers = hjb_solvers_of(self)
                refuse_a_shared_solver(solvers, type(self).__name__)
                fp_solvers = fp_solvers_of(self)
                iterating = [solver for solver in fp_solvers if getattr(solver, "iterates_in_a_step", False)]
                refuse_a_shared_solver(iterating, type(self).__name__, "FP")
                started = time.perf_counter()
                with inner_failures_recorded([*solvers, *fp_solvers]), negative_density_recorded(fp_solvers):
                    returned = False
                    try:
                        result = solve(self, *args, **kwargs)
                        returned = True
                    finally:
                        if not returned:
                            # There is no result to measure, so this says what this solve's last FP solve left, if one ran.
                            for solver in fp_solvers:
                                if getattr(solver, "reports_negative_density", False):
                                    report = solver.last_negative_density
                                    if report is not None:
                                        solver.warn_negative_density(report)
                result.execution_time = time.perf_counter() - started
                _report_negative_density(result, fp_solvers)
                failures: dict[str, tuple | None]
                if failures_of is None:
                    failures = {
                        name: read_inner_solve_failures_of(s) for name, s in (("hjb", solvers), ("fp", fp_solvers))
                    }
                else:
                    failures = failures_of(self)
                # The result says what the records held, converged or not.
                for name, failed in failures.items():
                    result.metadata[f"inner_{name}_failures"] = list(failed) if isinstance(failed, tuple) else None
                if check and result.converged:
                    result.converged, result.metadata["convergence_reason"] = (
                        refuse_convergence_over_failed_inner_solves(
                            True, result.metadata["convergence_reason"], failures
                        )
                    )
                log.end(converged=result.converged, reason=result.metadata["convergence_reason"])
            return result

        return wrapper

    return decorate


def refuse_convergence_over_failed_inner_solves(
    converged: bool,
    reason: str,
    inner_failures: dict[str, tuple | None],
) -> tuple[bool, str]:
    """A fixed point is not a converged solution if the HJB or FP solves of its last sweep did not converge.

    The tolerance tests whether the map stopped moving. When a step returned a value that does not solve its
    equation, the map iterated is not the discrete system's, and neither is its fixed point. ``converged`` is then
    False, and the reason names the steps.

    ``inner_failures`` is what `read_inner_solve_failures_of` gave for that sweep, under "hjb" and "fp". ``None`` is a
    solver that does not track its inner solves.
    """
    for name, failed in inner_failures.items():
        if not converged or not failed:
            continue
        # The steps can measure different quantities (InnerSolveFailure.measure), so the worst one is furthest past its
        # own tolerance, not the largest number.
        worst = max(
            failed, key=lambda failure: failure.residual / failure.tolerance if failure.tolerance > 0 else np.inf
        )
        steps = ", ".join(str(failure.t_idx) for failure in failed)
        converged, reason = (
            False,
            (
                f"inner_{name}_not_converged: the sweep met its criterion ({reason}), but {len(failed)} "
                f"{name.upper()} time step(s) of that sweep did not converge (t_idx {steps}; worst residual "
                f"{worst.residual:.3e} against {worst.tolerance:.3e}, {worst.measure}: {worst.reason}). The fixed point is "
                "not a solution of the discrete MFG system (#1878)."
            ),
        )
    return converged, reason


def preserve_initial_condition(
    M: np.ndarray,
    M_initial: np.ndarray,
) -> np.ndarray:
    """
    Write the initial density into ``M[0]``, in place, and return ``M``.

    A damped update blends that row, which is data of the problem.

    Args:
        M: The density iterate
        M_initial: The initial density
    """
    M[0, :] = M_initial
    return M


def preserve_terminal_condition(
    U: np.ndarray,
    U_terminal: np.ndarray,
) -> np.ndarray:
    """
    Write the terminal value into ``U[-1]``, in place, and return ``U``.

    A damped update blends that row, which is data of the sweep's HJB solve. With a terminal coupling it moves with
    m(T) from sweep to sweep, and the row takes this sweep's value.

    Args:
        U: The value function's iterate
        U_terminal: The terminal value that this sweep's HJB solve was given, ``problem.terminal_value`` at its m(T)
    """
    U[-1] = U_terminal
    return U


def value_function_is_finite(U: np.ndarray) -> bool:
    """Whether a value function can be read as an FP drift: every value is finite."""
    return bool(np.all(np.isfinite(U)))


def diverged_value_function(
    U_new: np.ndarray,
    U_terminal: np.ndarray,
    *,
    site: str,
    density: np.ndarray,
    iteration: int | None = None,
) -> np.ndarray | None:
    """What to publish for a non-finite value function, or ``None`` when it is finite.

    Each sweep of a coupled route asks this after its HJB solve and before another solve reads the value function, so
    that the failure is reported as the HJB's and not as another solver's bad input.

    It returns a copy of ``U_new`` with the terminal row restored: the bad values, not the last finite iterate,
    which would look like a valid result to a caller that does not read the convergence reason. The terminal row is
    data that the solve does not own, and ``U_new`` can be the solver's own array, which is not written into.

    Args:
        U_new: The value function that the HJB solve returned
        U_terminal: The terminal value that solve was given
        site: The coupled route that reports, named in the warning
        density: The density that solve was handed. The warning gives its minimum and names no cause
        iteration: The sweep's index from 0, if the route has one. Reported from 1

    Returns:
        ``None`` when ``U_new`` is finite everywhere, otherwise the array to publish before the iteration stops
    """
    if value_function_is_finite(U_new):
        return None
    where = f" at iteration {iteration + 1}" if iteration is not None else ""
    logger.warning(
        "NaN/Inf in the value function%s, reported by %s: the density this solve was handed has a minimum of %.3e. "
        "Terminating early; FP was not solved with this iterate.",
        where,
        site,
        float(np.nanmin(np.asarray(density, dtype=float))),
    )
    published = np.asarray(U_new).copy()
    return preserve_terminal_condition(published, U_terminal)


#: The reason a solve reports when its budget is spent, on every coupled route.
BUDGET_SPENT = "Maximum iterations reached"


#: The growth of the FP output's largest level mass, against the same figure in its solve's first FP output, past which
#: a coupled solve is diverging.
FP_MASS_BLOWUP_FACTOR = 1e4


class FPOutputRule:
    """Whether an FP output stops the solve: one rule on every coupled route and in every phase.

    One object serves one solve, since it holds that solve's references. ``l1s`` holds, per component, the L1 norm
    in that component's own measure, ``problem.spatial_measure().l1_norm``, the one that the verdict's changes are
    measured in. `stop` runs before the change is measured, since a non-finite change is refused there. On a stop
    the route publishes that evaluation's HJB and FP outputs, bad values kept.

    - **A non-finite FP output** stops with ``'diverged_nan'``, at any evaluation. The warning gives the minimum of
      the density that the evaluation was handed, and names no cause.
    - **The magnitude.** The figure is the largest over t of the L1 norm of ``M`` at t. That is the mass where the
      density is non-negative; a conservative scheme can keep the signed integral at its initial value while the
      density grows with alternating signs, as an FEM solve does. ``invariant`` (`MassInvariant`) says whose mass
      is conserved: under ``EACH`` there is one figure per component; under ``TOTAL`` one figure, the largest over
      t of the sum over components at t, since the components exchange mass and one can start near empty and fill
      from another. The solve's first FP output sets each figure's reference and is checked for non-finite values
      only. A later figure above ``FP_MASS_BLOWUP_FACTOR`` times its reference stops with
      ``'diverged_mass_blowup'``. The reference is not m(0)'s mass, which a source or an inflow does not keep. A
      reference of 0, or a component whose measure cannot integrate its output, leaves that figure unread for the
      solve, and a warning says so when the reference is set.
    """

    def __init__(self, l1s: Sequence[Callable[[np.ndarray], Any]], invariant: MassInvariant) -> None:
        self._l1s = list(l1s)
        self._invariant = invariant
        # Per figure, its value in the solve's first FP output; None until that output is judged
        self._references: list[float | None] | None = None

    @staticmethod
    def _level_masses(M: np.ndarray, l1: Callable[[np.ndarray], Any]) -> np.ndarray | None:
        try:
            level_masses = np.asarray(l1(M), dtype=float).reshape(-1)
        except (ValueError, NotImplementedError):
            return None
        return level_masses if level_masses.size else None

    def _figures(self, M_new: Sequence[np.ndarray]) -> list[float | None]:
        levels = [self._level_masses(M, l1) for M, l1 in zip(M_new, self._l1s, strict=True)]
        if self._invariant is MassInvariant.TOTAL:
            if any(level is None for level in levels):
                return [None]
            return [float(np.max(np.sum(levels, axis=0)))]
        return [None if level is None else float(np.max(level)) for level in levels]

    def _name(self, k: int) -> str:
        return "the components' total" if self._invariant is MassInvariant.TOTAL else f"component {k}"

    def stop(self, M_new: Sequence[np.ndarray], M_in: Sequence[np.ndarray], *, site: str, iteration: int) -> str | None:
        """The stop for one evaluation, or None. ``M_new`` holds each component's FP output and ``M_in`` the density
        each was handed; ``site`` names the route and ``iteration`` is the evaluation's index from 0, both for the
        warnings."""
        if not all(np.all(np.isfinite(m)) for m in M_new):
            logger.warning(
                "NaN/Inf in the density in iteration %d, reported by %s: the density the evaluation was handed has a "
                "minimum of %.3e. Terminating early.",
                iteration + 1,
                site,
                min(float(np.nanmin(m)) for m in M_in),
            )
            return "diverged_nan"
        figures = self._figures(M_new)
        if self._references is None:
            self._references = figures
            unread = [k for k, reference in enumerate(figures) if not reference]
            if unread:
                logger.warning(
                    "%s: the FP-output rule reads no magnitude for %s on this solve: the first FP output has no level "
                    "mass the problem's measure reads (%s). Non-finite FP output still stops the solve.",
                    site,
                    "the components' total" if self._invariant is MassInvariant.TOTAL else f"component(s) {unread}",
                    ", ".join("not integrable" if figures[k] is None else "0" for k in unread),
                )
            return None
        for k, (figure, reference) in enumerate(zip(figures, self._references, strict=True)):
            if reference and figure is not None and figure > FP_MASS_BLOWUP_FACTOR * reference:
                logger.warning(
                    "FP density blew up in iteration %d, reported by %s: the largest level mass of %s reached %.2e, "
                    "%.1e times the same figure in the solve's first FP output. Terminating early (Issue #1489).",
                    iteration + 1,
                    site,
                    self._name(k),
                    figure,
                    figure / reference,
                )
                return "diverged_mass_blowup"
        return None


def updated_iterate_stop(
    U: Sequence[np.ndarray], M: Sequence[np.ndarray], *, producer: str, site: str, iteration: int
) -> str | None:
    """``'diverged_nan'`` when an iterate that a coupled solve carries forward is not finite, else None: one rule on
    every coupled route, after every update.

    ``U`` and ``M`` hold each component's iterate as ``producer`` left it: a sweep's damping and its write-back, or
    a Newton step. `FPOutputRule` reads the solvers' outputs, and an update can make a non-finite iterate of finite
    ones, as a damping schedule that returns inf does. On a stop the route publishes this iterate, its bad values
    kept."""
    if all(np.all(np.isfinite(u)) for u in U) and all(np.all(np.isfinite(m)) for m in M):
        return None
    logger.warning(
        "NaN/Inf in the iterate %s produced in iteration %d, reported by %s. Terminating early.",
        producer,
        iteration + 1,
        site,
    )
    return "diverged_nan"


def _face_neighbours(n: int, span: int | None) -> np.ndarray:
    """The node across the face (i + 1/2) from node i, along an axis of n nodes, as FP-FDM's divergence-upwind stencil
    takes it: i + 1, modulo the periodic span (`periodic_axis_spans`), so that the face across the wrap reads node
    0 and never the node that an endpoint-inclusive axis repeats. The last node of an axis that does not wrap has
    no face, and is mapped to itself."""
    nodes = np.arange(n)
    return np.minimum(nodes + 1, n - 1) if span is None else (nodes + 1) % span


def _density_at_faces(m: np.ndarray, across: np.ndarray) -> np.ndarray:
    """A 1-D density at the faces $x_{i+1/2}$, the mean of its two nodes, along the last axis: where the 1-D velocity
    reads it, for a population's own density and for each block of a multi-population stack. ``across`` is each
    face's second node (`_face_neighbours`)."""
    return 0.5 * (m[..., : across.size] + m[..., across])


def _density_the_velocity_row_reads(M: np.ndarray, n: int) -> np.ndarray:
    """The density that row ``n`` of the velocity reads. Row ``n`` is the velocity of the FP step from ``t_n``, built
    from ``u^n``, so it reads what HJB step ``n`` reads (`density_the_hjb_step_reads`). No step starts at the last
    row, which reads the last level."""
    return M[n] if n == len(M) - 1 else density_the_hjb_step_reads(M, n)


def compute_fp_velocity_field(
    problem: MFGProblem,
    U: np.ndarray,
    M: np.ndarray,
    H_class: object,
    cross_density: np.ndarray | None = None,
    boundary_conditions: object | None = None,
) -> np.ndarray:
    """The FP advection velocity $\\alpha^*$ of a value function, at the faces where FP-FDM's divergence-upwind
    stencil reads it.

    Row ``n`` is the velocity of the FP step from ``t_n`` to ``t_{n+1}``. Its gradient comes from ``U[n]`` and its
    density, own and cross density alike, is the one that HJB step ``n`` reads, ``M[n + 1]``
    (`density_the_hjb_step_reads`), so both halves of step ``n`` read one level. The last row starts no step and
    reads the last level.

    ``H.optimal_control`` is evaluated at the cell interfaces $x_{i+1/2}$. The normal component of the gradient
    there is the stencil's own forward difference $p_{i+1/2} = (U_{j} - U_i)/\\Delta x$, with $j$ the node across
    the face (`_face_neighbours`). For a quadratic control cost the velocity therefore equals the one that the
    stencil forms from U.

    Args:
        problem: The problem, for its ``geometry``, its ``dt`` and, when no boundary condition is handed, its own
        U: The value function, shape ``(Nt+1, *spatial_shape)``
        M: The population's own density, of the same shape
        H_class: The Hamiltonian, read through ``evaluate_optimal_control``
        cross_density: A multi-population solve's stacked density trajectory, shape ``(Nt+1, K*Nx)``. In 1-D it is
            handed to the Hamiltonian beside ``m``, one row per population, at the level that row ``n`` reads and
            at the faces, for the density terms that declare it. In n-D only a stack with one value per node (K =
            1) is accepted, and it is read as ``m``. ``None`` is a single population
        boundary_conditions: The boundary condition of the FP solver that the velocity is for, when it has its own.
            Its value is not read: it says that the problem's shared condition is not that solver's, and so is not
            checked. ``None`` checks the shared one as an FP solver reads it (`fp_view_of_shared_bc`), which
            refuses a Neumann value that is not zero and a Robin condition. The velocity depends on neither: which
            axes wrap is the grid's (`periodic_axis_spans`)

    Returns:
        The velocity $\\alpha^*$.
        1-D: shape ``(U.shape[0], Nx - 1)``, at the faces $(i+1/2)$; on an axis that wraps, the last face reads
        node 0.
        n-D: shape ``(U.shape[0], ndim, *spatial_shape)``, one face array per axis: entry ``[d][i]`` is the
        velocity at the face $(i + 1/2)$ along ``d``. The last node of an axis that does not wrap has no face and
        holds 0; a node that a wrapping axis repeats holds its twin's value, whose face is the same.
        ``optimal_control`` is called once per axis and time step, on the ``(N, d)`` batch of the faces along that
        axis, each inside the domain: the normal component of p is the forward difference across the face, the
        others the mean of the two nodes' centred differences, and ``m`` the mean of the two nodes

    Raises:
        TypeError: The geometry is not a `CartesianGrid`
        ValueError: An axis of the grid is not evenly spaced (`require_uniform_grid`); U's shape has no tensor grid
            of the problem's geometry to sit on; a periodic axis's period and node spacing fit neither layout
            (`periodic_layout`); or ``evaluate_optimal_control`` does not return p's shape, ``(N, 1)`` in 1-D and
            ``(N, d)`` in n-D (`checked_control`)
        NotImplementedError: No boundary condition is handed and the problem's shared one has a Neumann value that
            is not zero or a Robin condition; the grid is periodic on some axes only; a 1-D grid wraps with its
            last node distinct from node 0, where FP-FVM would read the n face velocities at the nodes; or, in n-D,
            a row of the cross density does not hold one value per node
    """
    from mfgarchon.alg.numerical.fp_solvers.fp_fdm_time_stepping import _refuse_partial_periodic
    from mfgarchon.geometry.boundary.bc_utils import fp_view_of_shared_bc
    from mfgarchon.geometry.grids.tensor_grid import periodic_axis_spans

    geometry = problem.geometry
    grid_spacing = require_uniform_grid(geometry, "compute_fp_velocity_field").get_grid_spacing()
    dt = problem.dt
    Nt = U.shape[0]
    spatial_shape = U.shape[1:]
    ndim = len(spatial_shape)
    if boundary_conditions is None:
        # Read as an FP solver reads the shared condition, which refuses what no FP solver honours
        fp_view_of_shared_bc(problem.get_boundary_conditions(), consumer="compute_fp_velocity_field")
    # FP-FDM's stencil wraps every axis or none.
    _refuse_partial_periodic(geometry, ndim, consumer="compute_fp_velocity_field")

    axes = geometry_grid_axes(geometry)
    if axes is None or tuple(axis.size for axis in axes) != tuple(spatial_shape):
        raise ValueError(
            f"compute_fp_velocity_field: U has spatial shape {tuple(spatial_shape)}, and the problem's geometry "
            f"({type(geometry).__name__}) has no tensor grid of that shape to place it on (#2756)."
        )

    # In 1-D, an axis whose last node is distinct from node 0 has n faces, and an FP solver that takes n values in 1-D
    # (FP-FVM) reads them at the nodes, so that layout is refused. In 2-D and 3-D it is built.
    grid_shape = tuple(int(n) for n in geometry.get_grid_shape())
    spans = list(periodic_axis_spans(geometry))
    if len(grid_shape) == 1 and spans[0] == grid_shape[0]:
        raise NotImplementedError(
            "compute_fp_velocity_field: this 1-D grid wraps with its last node distinct from node 0 (the "
            f"endpoint-exclusive layout), so it has {grid_shape[0]} faces, one per node, and {grid_shape[0]} face "
            "velocities cannot be told from velocities at the nodes. Use a grid whose last node repeats node 0, as "
            "TensorProductGrid's default does, or, with a quadratic control cost, pass the value function to the FP "
            "solver (`potential_field`) (#2910)."
        )

    if ndim == 1:
        dx = grid_spacing[0]
        Nx = spatial_shape[0]
        across = _face_neighbours(Nx, spans[0])[: Nx - 1]

        x_nodes = axes[0]
        x_faces = 0.5 * (x_nodes[:-1] + x_nodes[1:])  # (Nx-1,)

        # p_{i+1/2} = (U[j] - U[i]) / dx, j the node across the face
        p_faces = (U[:, across] - U[:, : Nx - 1]) / dx  # (Nt, Nx-1)

        # The own density at the faces, m_{i+1/2} = (m[i] + m[j]) / 2, and beside it each population's, averaged alike,
        # so that at K = 1 its one row is m
        m_faces = _density_at_faces(M, across)  # (Nt, Nx-1)
        if cross_density is not None:
            stacked = np.asarray(cross_density)
            rows = np.stack([_population_rows(row, Nx, "compute_fp_velocity_field") for row in stacked])
            cross_faces = _density_at_faces(rows, across)  # (Nt, K, Nx-1)

        alpha_faces = np.zeros((Nt, Nx - 1))
        x_arr = x_faces.reshape(-1, 1)
        for n in range(Nt):
            m_n = _density_the_velocity_row_reads(m_faces, n)
            cross_n = None if cross_density is None else _density_the_velocity_row_reads(cross_faces, n)
            p_n = p_faces[n].reshape(-1, 1)
            state = HEvalState(t=n * dt, x=x_arr, p=p_n, m=m_n, cross_density=cross_n)
            alpha_faces[n] = np.ravel(
                checked_control(
                    H_class.evaluate_optimal_control(state),
                    p_n,
                    reader="compute_fp_velocity_field",
                    method="evaluate_optimal_control",
                    source=H_class,
                    m=m_n,
                )
            )

        return alpha_faces
    else:
        # `HamiltonianBase` takes a point ``(d,)`` or a batch ``(N, d)``, with ``m`` one value per point, so the faces
        # of an axis go as one flat batch, and a return of any other shape is refused.
        x_nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)  # (*shape, ndim)
        n_points = int(np.prod(spatial_shape))

        alpha_field = np.zeros((Nt, ndim, *spatial_shape))
        for n in range(Nt):
            u = U[n]
            if cross_density is not None:
                stacked = np.asarray(_density_the_velocity_row_reads(cross_density, n))
                if stacked.size != n_points:
                    # More than one population's density cannot be paired with an n-D batch here. This also refuses a
                    # Hamiltonian that would not read m, which cannot be told.
                    raise NotImplementedError(
                        f"compute_fp_velocity_field: a cross density of {stacked.size} values for {n_points} nodes "
                        f"has no per-node form for an nD optimal_control batch; only one value per node is "
                        f"accepted (#2330)."
                    )
                m_nodes = stacked.reshape(spatial_shape)
            else:
                m_nodes = _density_the_velocity_row_reads(M, n)
            centred = [
                gradient_central_on_axis(u, e, grid_spacing[e], spans[e], 2 if spatial_shape[e] >= 3 else 1)
                for e in range(ndim)
            ]
            for d in range(ndim):
                # The faces along d: from every node but the last on an axis that does not wrap, and from the span's
                # distinct nodes on one that does, so that each face is inside the domain
                faces = spatial_shape[d] - 1 if spans[d] is None else spans[d]
                own = np.arange(faces)
                across = _face_neighbours(spatial_shape[d], spans[d])[:faces]
                # The normal component is the stencil's forward difference across the face; the others are the mean of
                # the two nodes' centred differences.
                p_face = np.stack(
                    [
                        (np.take(u, across, axis=d) - np.take(u, own, axis=d)) / grid_spacing[d]
                        if e == d
                        else 0.5 * (np.take(centred[e], own, axis=d) + np.take(centred[e], across, axis=d))
                        for e in range(ndim)
                    ],
                    axis=-1,
                )
                x_face = np.take(x_nodes, own, axis=d)
                x_face[..., d] += 0.5 * grid_spacing[d]
                m_face = 0.5 * (np.take(m_nodes, own, axis=d) + np.take(m_nodes, across, axis=d))
                face_shape = x_face.shape[:-1]
                n_faces = int(np.prod(face_shape))
                p_batch = p_face.reshape(n_faces, ndim)
                m_batch = m_face.reshape(n_faces)
                alpha_n = checked_control(
                    H_class.evaluate_optimal_control(
                        HEvalState(t=n * dt, x=x_face.reshape(n_faces, ndim), p=p_batch, m=m_batch)
                    ),
                    p_batch,
                    reader="compute_fp_velocity_field",
                    method="evaluate_optimal_control",
                    source=H_class,
                    m=m_batch,
                )
                # The last node of an axis that does not wrap has no face along it and keeps 0; a node that a wrapping
                # axis repeats takes its twin's value.
                component = np.zeros(spatial_shape)
                placed: list[slice | int] = [slice(None)] * ndim
                placed[d] = slice(0, faces)
                component[tuple(placed)] = alpha_n[:, d].reshape(face_shape)
                if spans[d] is not None and faces < spatial_shape[d]:
                    repeated: list[slice | int] = [slice(None)] * ndim
                    twin: list[slice | int] = [slice(None)] * ndim
                    repeated[d] = slice(faces, spatial_shape[d])
                    twin[d] = slice(0, spatial_shape[d] - faces)
                    component[tuple(repeated)] = component[tuple(twin)]
                alpha_field[n, d] = component

        return alpha_field


def _why_an_own_control_is_not_a_velocity_here(
    problem: Any, fp_solver: Any, M: np.ndarray, takes_a_velocity: bool
) -> list[str]:
    """Why ``fp_solver``, which forms its drift from U (``_forms_its_drift_from_u``), cannot take a Hamiltonian's own
    optimal control as a velocity here, or ``[]`` where it can.

    It can where the solver's class takes a velocity, on a tensor grid, with a density trajectory of shape
    ``(Nt + 1, *grid shape)``. Whether the solve then reads the velocity is the solver's own decision: FP-FDM
    refuses, at its first solve, one that its step would drop.

    Three more conditions are enforced elsewhere. FP-FDM takes walls of four kinds, NO_FLUX, DIRICHLET, FLUX and ROBIN,
    with a problem's zero NEUMANN read as NO_FLUX, and a grid periodic on every axis; on each of them the velocity route
    equals the value-function route. It refuses a grid periodic on some axes only when it is built.
    `MultiPopulationIterator` refuses a grid that is not 1-D."""
    from mfgarchon.geometry.grids.tensor_grid import geometry_grid_axes

    name = type(fp_solver).__name__
    if not takes_a_velocity:
        return [f"{name} takes the value function only"]
    reasons = []
    geometry = problem.geometry
    dimension = problem.dimension
    shape = tuple(int(n) for n in geometry.get_grid_shape())
    if geometry_grid_axes(geometry) is None:
        reasons.append(f"the problem is not a tensor grid ({type(geometry).__name__}, {dimension}-D)")
    trajectory = (problem.Nt + 1, *shape)
    if np.shape(M) != trajectory:
        reasons.append(f"it is handed M of shape {np.shape(M)}, not a density trajectory of shape {trajectory}")
    return reasons


def _what_the_router_read(problem: Any, fp_solver: Any, M: np.ndarray, cross_density: np.ndarray | None) -> str:
    """What `_why_an_own_control_is_not_a_velocity_here` read, for the refusal to state: the grid's dimension, whether
    one population is solved, the solver's walls if it holds them, and the shape of M."""
    read = [
        f"a {problem.dimension}-D grid",
        "one population" if cross_density is None else "a MultiPopulationIterator solve",
    ]
    bc = getattr(fp_solver, "boundary_conditions", None)
    if bc is not None:
        faces = bc.box_faces(problem.dimension, problem.geometry)
        read.append(f"walls {[bc.segment_for_face(face, problem.geometry).bc_type.name for face in faces]}")
    read.append(f"M of shape {np.shape(M)}")
    return ", ".join(read)


def refuse_a_drift_the_solver_does_not_take(
    fp_solver: Any, fp_sig_params: Any, drift_convention: Any, drift_field: Any
) -> None:
    """Refuse the caller's ``drift_field`` over an FP solver whose signature does not have it, and an array over one that
    reads an array of that name as U."""
    from mfgarchon.alg.numerical.fp_solvers.base_fp import DriftConvention

    name = "this FP solver" if fp_solver is None else type(fp_solver).__name__
    if "drift_field" not in fp_sig_params:
        raise ValueError(
            f"drift_field= was given, and {name}.solve_fp_system takes none: it forms its drift from the value function. "
            "On a grid, FPFDMSolver takes its values or a function of (t, x, m), FPFVMSolver its values, and "
            "FPParticleSolver a function."
        )
    if drift_convention == DriftConvention.VALUE_FUNCTION and isinstance(drift_field, np.ndarray):
        raise ValueError(
            f"drift_field= was given as an array, which {name}.solve_fp_system would read as the value function. "
            "Give the drift as a function of (t, x, m), or use an FP solver that takes its values, such as FPFDMSolver."
        )


def resolve_fp_drift_kwargs(
    problem: object,
    fp_sig_params: set[str],
    drift_field_override: object | None,
    U: np.ndarray,
    M: np.ndarray,
    *,
    h_class: object | None = None,
    cross_density: np.ndarray | None = None,
    drift_convention: DriftConvention | None = None,
    fp_solver: object | None = None,
) -> dict:
    """How the value function enters ``solve_fp_system``: as a potential, from which the solver forms its drift, or as
    a velocity.

    - **An explicit ``drift_field``** is handed over as it is. `refuse_a_drift_the_solver_does_not_take` says
      which solver does not take it.
    - **A smooth separable H**: U as ``potential_field``. The solver forms $\\alpha = -c\\,\\nabla U$, or reads
      ``optimal_control`` itself (FVM, particle and the weak-form solvers).
    - **A smooth separable H whose drift is not its control cost's** (``drift_is_the_control_costs``), with a
      solver that forms $-c\\,\\nabla U$ (``_forms_its_drift_from_u``: FP-FDM, FP-SL): the velocity, where
      `_why_an_own_control_is_not_a_velocity_here` finds no reason against it, and a refusal that states the
      reasons elsewhere.
    - **A non-smooth or non-separable H** with a solver that takes a velocity: the velocity at the faces, by
      `compute_fp_velocity_field`.
    - **The same H** with a solver that takes only U: refused. Its FP drift is the Clarke optimal control
      $\\alpha^*$, which is not $-c\\,\\nabla U$.

    What a solver takes is what it declares, ``drift_convention``, and not which parameters its signature has:
    ``drift_field`` is a velocity on some solvers and another name for ``potential_field`` on the particle solver.
    With ``drift_convention=None`` the parameters' presence decides.

    Args:
        problem: The problem, for its ``hamiltonian_class``, ``geometry`` and ``dt``
        fp_sig_params: The parameter names of the solver's ``solve_fp_system`` (`base_mfg.solver_signature`)
        drift_field_override: The caller's drift, an array or a callable, or ``None``
        U: The value function, shape ``(Nt+1, *spatial_shape)``
        M: The density, of the same shape, read where a velocity is computed
        h_class: The Hamiltonian to use instead of ``problem.hamiltonian_class``, as `MultiPopulationIterator`
            passes each population's own
        cross_density: A multi-population solve's stacked density trajectory, shape ``(Nt+1, K*Nx)``, for
            `compute_fp_velocity_field`. ``None`` is a single population
        drift_convention: The solver's declared ``_drift_convention``. ``DriftConvention.VELOCITY``: its
            ``drift_field`` is a velocity $\\alpha^*$. ``DriftConvention.VALUE_FUNCTION``: it takes only U
        fp_solver: The solver the keywords are for. With ``None``, a Hamiltonian whose drift is not its control
            cost's keeps ``potential_field``

    Returns:
        One of ``{}``, ``{"drift_field": ...}`` and ``{"potential_field": ...}``

    Raises:
        ValueError: The solver cannot take this drift, or the caller's ``drift_field``; the message says why.
    """
    params = fp_sig_params
    drift_kwargs: dict = {}

    if drift_field_override is not None:
        refuse_a_drift_the_solver_does_not_take(fp_solver, params, drift_convention, drift_field_override)
        drift_kwargs["drift_field"] = drift_field_override
    else:
        from mfgarchon.alg.numerical.fp_solvers.base_fp import DriftConvention
        from mfgarchon.core.hamiltonian import SeparableHamiltonian
        from mfgarchon.utils.pde_coefficients import drift_is_the_control_costs, refuse_the_scalar_drift

        H_class = h_class if h_class is not None else problem.hamiltonian_class
        # A smooth separable H is the only one whose FP drift can be formed from U alone. The smoothness is the
        # Hamiltonian's own statement, not its cost's: every source this route then reads is the H's own,
        # optimal_control or -c*grad(U), which drift_is_the_control_costs gates below.
        h_is_smooth_separable = isinstance(H_class, SeparableHamiltonian) and H_class.is_smooth()
        # -c*grad(U) is the drift only where drift_is_the_control_costs holds, which matters to a solver that forms its
        # drift from U; the others read optimal_control on the potential_field route. With drift_convention=None,
        # fp_drift_coefficient refuses where the scalar is formed.
        drift_from_u = h_is_smooth_separable
        if (
            h_is_smooth_separable
            and drift_convention is not None
            and getattr(type(fp_solver), "_forms_its_drift_from_u", False)
            and not drift_is_the_control_costs(H_class)
        ):
            takes_a_velocity = drift_convention == DriftConvention.VELOCITY and "drift_field" in params
            reasons = _why_an_own_control_is_not_a_velocity_here(problem, fp_solver, M, takes_a_velocity)
            if reasons:
                name = type(fp_solver).__name__
                refuse_the_scalar_drift(
                    H_class,
                    f"{name}.solve_fp_system(potential_field=U)",
                    _what_the_router_read(problem, fp_solver, M, cross_density),
                    (
                        f"{name} takes its optimal_control as a velocity only on a tensor grid periodic on every "
                        "axis or on none, whose every face is NO_FLUX, DIRICHLET or FLUX, handed the density trajectory, one population above "
                        "1-D (#2900, #2908). "
                        f"Here {'; '.join(reasons)}."
                        if takes_a_velocity
                        else f"{'; '.join(reasons)}."
                    ),
                )
            drift_from_u = False

        # With no declared convention, the parameters' presence decides.
        if drift_convention is None:
            use_velocity = H_class is not None and "drift_field" in params and not h_is_smooth_separable
        else:
            use_velocity = (
                drift_convention == DriftConvention.VELOCITY
                and H_class is not None
                and "drift_field" in params
                and not drift_from_u
            )

        if use_velocity:
            drift_kwargs["drift_field"] = compute_fp_velocity_field(
                problem,
                U,
                M,
                H_class,
                cross_density=cross_density,
                boundary_conditions=getattr(fp_solver, "boundary_conditions", None),
            )
        elif "potential_field" in params:
            # A solver that declares it takes only U would form -c*grad(U), which is not this Hamiltonian's drift.
            # Without a declared convention that is not known, and U is handed over.
            if drift_convention is not None and not h_is_smooth_separable:
                raise ValueError(
                    "Cannot route the value function as FP drift: this FP solver takes "
                    "`potential_field=U` (DriftConvention.VALUE_FUNCTION) and forms its drift as "
                    "alpha = -c*grad(U) internally, but the problem's Hamiltonian is non-smooth / "
                    "non-separable, whose optimal control alpha* is the (set-valued) Clarke control, "
                    "not -c*grad(U). U cannot represent this drift, so passing it would silently solve "
                    "the wrong problem. Use a VELOCITY-channel FP solver that accepts a precomputed "
                    "alpha* (e.g. FPFVMSolver / FPFDMSolver) with an explicit "
                    "`drift_field=alpha*`, or use a smooth separable Hamiltonian. Issue #1489 (S1); "
                    "see also #1420."
                )
            drift_kwargs["potential_field"] = U
        elif "drift_field" in params:
            # The solver takes only a velocity, and there is only U. On a meshfree solver's own points the velocity
            # cannot be computed here (compute_fp_velocity_field is grid-based), and U handed over as drift_field would
            # be read as a velocity.
            raise ValueError(
                "Cannot auto-route the value function as FP drift: the FP solver exposes only "
                "`drift_field` (velocity α*) and no `potential_field`, so U cannot be passed as a "
                "velocity (this would silently advect the value function as a velocity). Pass an "
                "explicit `drift_field=α*` (the precomputed optimal control, e.g. -∇U/control_cost via "
                "`compute_fp_velocity_field` at the solver's own points), or use an FP solver with "
                "`potential_field` support (e.g. FPFDMSolver). Issue #1420 (G-017 V2)."
            )

    return drift_kwargs
