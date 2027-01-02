from __future__ import annotations

import inspect
import math
import numbers
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.core.route_inputs import refuse_what_this_route_does_not_read

from .source_composition import compose_fp_source, compose_hjb_source

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.alg.numerical.fp_solvers.base_fp import BaseFPSolver, DriftConvention
    from mfgarchon.alg.numerical.hjb_solvers.base_hjb import BaseHJBSolver
    from mfgarchon.core.mfg_problem import CouplingBinding, MFGProblem

    from .coupled_result import SweepRecord
    from .iteration_state import IterationState
else:
    pass


def refuse_a_capped_exit_in_a_coupled_solve(fp_solvers: Any, where: str) -> None:
    """Refuse a capped exit (``flux_capacity``) in a coupled solve; a cap is offered for a standalone FP solve only.

    Paired with an HJB that reads u = g at the exit it is not an equilibrium: as c -> 0 the FP side becomes a wall
    while the HJB side stays an exit.

    Every coupled solver calls this when it runs, on the ``boundary_conditions`` of each FP solver it holds.
    FP-FDM, the one FP family that honours a cap, keeps there the condition it imposes, one set after the solver
    was built included; every other family refuses a cap itself.

    **Limit.** This reads the object it is handed, not what that delegates to. A user's object that wraps a capped
    FP-FDM and does not expose its ``boundary_conditions`` is not seen, and the cap is honoured inside the coupled
    solve. A cold start asks the wrapper for a ``prescribed_density``; a warm start does not.
    """
    for fp_solver in fp_solvers:
        bc = getattr(fp_solver, "boundary_conditions", None)
        capped = sorted(
            seg.name for seg in getattr(bc, "segments", None) or () if getattr(seg, "flux_capacity", None) is not None
        )
        if capped:
            raise NotImplementedError(
                f"{where}: {type(fp_solver).__name__}'s boundary conditions cap the exit(s) {capped} (flux_capacity). "
                "A capped exit is offered for a standalone FP solve only: paired with an HJB that reads u = g at the "
                "exit it is not an equilibrium, since as c -> 0 the FP side becomes a wall while the HJB side stays an "
                "exit (user rulings of 2026-10-10 and 2026-10-31, #2581). Solve the FP alone, "
                "fp_solver.solve_fp_system(M_initial, potential_field=U), or remove the cap for the coupled solve."
            )


def fp_boundary_conditions(fp_solver: Any, problem: MFGProblem) -> Any:
    """The BC the FP solve will impose, which is not always the problem's.

    A BC handed to the FP solver (``boundary_conditions=``) outranks the problem's shared one
    (`MFGProblem.get_boundary_conditions`), and the FP translates either, so the solver's own attribute is the
    answer.

    A solver that exposes no ``boundary_conditions`` attribute, as the weak-form family, which keeps its BC in
    ``_bc``, is asked through ``get_boundary_conditions()``, which ends in the FP's reading of the shared BC
    (``BaseFPSolver._fp_view_of_shared``). That reading is not the shared value: a shared Dirichlet exit is
    absorbing at the FP, its value dropped. A solver of the caller's own that has neither gets the problem's.
    """
    resolved = getattr(fp_solver, "boundary_conditions", None)
    if resolved is not None:
        return resolved
    ask = getattr(fp_solver, "get_boundary_conditions", problem.get_boundary_conditions)
    return ask()


def _declared_points(solver: Any) -> Any:
    """``solver.dof_points``, or None for a solver that declares none. An AttributeError raised while a declared
    ``dof_points`` is read propagates, where ``getattr`` with a default would read it as no declaration."""
    try:
        return solver.dof_points
    except AttributeError:
        if any("dof_points" in vars(klass) for klass in type(solver).__mro__):
            raise
        return None


def assert_paired_solver_geometry(hjb_solver: Any, fp_solver: Any, context: str, *, problem: Any) -> None:
    """Refuse an HJB and FP pair that does not hold its values at the points, and at the times, of the problem that the
    loop solves.

    The loop hands each half the problem's initial density and terminal value, and the other half's arrays, point
    for point. Every loop that pairs an HJB and an FP solver calls this, once per pair.

    On each side:

    - The solver carries ``problem``, the problem it was built for.
    - That problem has the solved problem's T and Nt: a solver steps by its own problem's.
    - That problem's geometry has the solved problem's points, by `how_points_differ`: two equal grids or meshes
      built apart are one geometry. An `ImplicitDomain` is one only with itself, as one object.
    - A solver whose DOFs are its own points declares them as ``dof_points``, an (N, d) array in the DOFs' order
      (HJB-FEM, FP-FEM and the meshless Galerkin pair), and they are the solved problem's points, bit for bit. A
      solver whose values come back at its geometry's points declares none, and the check above holds it. A user's
      solver that has DOFs of its own and does not declare them is not seen.
    - On an implicit domain a side that declares ``dof_points`` is refused: the domain samples new points on every
      read, so the problem's initial density and terminal value sit at other points than the ones it stores
      (#2778).

    A pair that declares ``n_dof`` on both sides is also checked by that count.

    And the HJB solver solves with the problem's discount: its ``solve_hjb_system`` names it where the problem has one
    (`refuse_a_solver_that_drops_the_discount`), and the problem it was built for has the same rate, or none where this
    one has none. Two numbers are compared by value, two functions as objects. All of this is asked once, when the loop
    is built.

    Not checked here: the boundary conditions, and the volatility (`assert_paired_solver_sigma`).
    """
    from mfgarchon.core.route_inputs import refuse_a_solver_that_drops_the_discount
    from mfgarchon.geometry.implicit.implicit_domain import ImplicitDomain
    from mfgarchon.geometry.protocol import how_points_differ

    refuse_a_solver_that_drops_the_discount(problem, hjb_solver)
    for side, solver in (("HJB", hjb_solver), ("FP", fp_solver)):
        solver_problem = getattr(solver, "problem", None)
        if any(getattr(solver_problem, name, None) is None for name in ("geometry", "T", "Nt")):
            raise TypeError(
                f"{context}: the {side} solver, {type(solver).__name__}, has no `problem` with a geometry, T and Nt, so "
                "what it discretizes cannot be compared with the problem being solved (#2775). Every built-in HJB and FP "
                "solver sets it; a solver written to the protocol sets `self.problem` to the problem it was built for."
            )
        theirs, own = (solver_problem.T, solver_problem.Nt), (problem.T, problem.Nt)
        if theirs[1] != own[1] or not math.isclose(
            theirs[0], own[0], rel_tol=1e-7
        ):  # A T in single precision is the same T
            raise ValueError(
                f"{context}: the {side} solver was built for a problem with T={theirs[0]} and Nt={theirs[1]}, and the "
                f"problem being solved has T={own[0]} and Nt={own[1]}. A solver steps on its own problem's time grid. "
                "Build the solvers from the problem being solved."
            )
        how = how_points_differ(solver_problem.geometry, problem.geometry)
        if how is None:
            continue
        if isinstance(problem.geometry, ImplicitDomain) or isinstance(solver_problem.geometry, ImplicitDomain):
            raise ValueError(
                f"{context}: the {side} solver was built for a {type(solver_problem.geometry).__name__} that is not the "
                f"problem's own {type(problem.geometry).__name__} object. An implicit domain's points are a fresh random "
                "sample on every read (#2778), so it is one geometry only with itself, as one object (#2775). Build "
                "the solvers from the problem being solved, or from a problem that shares its domain object, such as one "
                "made from it by with_conditions or with_model."
            )
        raise ValueError(
            f"{context}: the {side} solver was built for a {type(solver_problem.geometry).__name__} whose points "
            f"are not those of the problem being solved, a {type(problem.geometry).__name__} ({how}). The two "
            "halves exchange arrays point for point, so each would read the other's values at its own points "
            "(#2775). Build the solvers from the problem being solved, or from one whose geometry is bit-identical."
        )
    theirs, own = getattr(hjb_solver.problem, "discount_rate", None), problem.discount_rate
    if theirs != own:
        raise ValueError(
            f"{context}: the HJB solver was built for a problem with discount_rate={theirs}, and the problem being "
            f"solved has discount_rate={own}. Two functions are one rate only as one object. Build the solver from the "
            "problem being solved."
        )
    declared = _declared_points(hjb_solver), _declared_points(fp_solver)
    if isinstance(problem.geometry, ImplicitDomain):
        for side, points in zip(("HJB", "FP"), declared, strict=True):
            if points is not None:
                raise ValueError(
                    f"{context}: the {side} solver declares the points its DOFs sit at, and the problem is solved on a "
                    f"{type(problem.geometry).__name__}, whose own data have no fixed points: its initial density and "
                    "terminal value are evaluated on other samples than the points it stores (#2778), so the declared "
                    "points cannot be checked against them (#2775). A meshless Galerkin pair on those points runs on a "
                    "PointCloudGeometry of them, MFGProblem(domain=PointCloudGeometry(points), ...), in a block or "
                    "Newton loop."
                )
    else:
        problem_points = None
        for side, points in zip(("HJB", "FP"), declared, strict=True):
            if points is None:
                continue
            if problem_points is None:
                problem_points = np.asarray(problem.geometry.get_spatial_grid())
            points = np.asarray(points)
            if points.shape != problem_points.shape or not np.array_equal(points, problem_points):
                how = (
                    f"{points.shape} points against {problem_points.shape}"
                    if points.shape != problem_points.shape
                    else "other coordinates"
                )
                raise ValueError(
                    f"{context}: the {side} solver holds its values at points that are not those of the problem being "
                    f"solved, a {type(problem.geometry).__name__} ({how}). The loop hands each half the problem's data, "
                    "its initial density and terminal value, and the other half's arrays, point for point at the "
                    "problem's points (#2775). Build the solver on those points: a meshless solver with "
                    "collocation_points=problem.geometry.get_spatial_grid(), or a FEM solver with order=1, whose DOFs "
                    "are the mesh's vertices."
                )
    hjb_n, fp_n = getattr(hjb_solver, "n_dof", None), getattr(fp_solver, "n_dof", None)
    if hjb_n is not None and fp_n is not None and hjb_n != fp_n:
        raise ValueError(
            f"{context}: paired HJB and FP solvers report different DOF counts (HJB n_dof={hjb_n}, FP n_dof={fp_n}); "
            "a coupled solve needs a shared DOF layout (Issue #1489)."
        )


def _volatilities_differ(a: Any, b: Any, kind_a: Any = None, kind_b: Any = None) -> bool:
    """Whether two volatilities are shown to differ: by value, by content, and by volatility_kind.

    Two callables are never shown to differ, since only evaluating them could compare them; a callable differs from
    a scalar or an array. An array is read by its kind, so the same entries under two kinds are two diffusions, and
    a scalar equals only a constant field of its value, never a tensor.
    """
    if a is b:
        return False
    a_real, b_real = isinstance(a, numbers.Real), isinstance(b, numbers.Real)
    a_array, b_array = isinstance(a, np.ndarray), isinstance(b, np.ndarray)
    if callable(a) or callable(b):
        return not (callable(a) and callable(b)) and (a_real or a_array or b_real or b_array)
    if a_real and b_real:
        return abs(float(a) - float(b)) > 1e-12
    if a_array and b_array:
        return kind_a != kind_b or not np.array_equal(a, b)
    if (a_real and b_array) or (a_array and b_real):
        scalar, array, array_kind = (a, b, kind_b) if a_real else (b, a, kind_a)
        return array_kind != "field" or not np.all(array == float(scalar))
    return False


def assert_paired_solver_sigma(
    hjb_solver: Any, fp_solver: Any, context: str, *, problem: Any = None, override: Any = None
) -> None:
    """Refuse an HJB and FP pair whose volatilities differ, or differ from that of the problem being solved.

    Each solver reads the volatility from the problem it was built from. If the two differ, the two halves diffuse
    at different rates and the fixed point is neither problem's. Scalars are compared by value, and arrays by
    content and volatility_kind. Two callables are not compared with each other (`_volatilities_differ`).

    With ``problem``, the one the loop solves, and no ``override``, each solver's volatility must also be that
    problem's. A solver built from ``problem`` itself is skipped, and here two callables are compared by identity,
    so that a solver built for another problem's callable is refused. An override is handed to both solvers and
    needs no such check.

    Every loop that pairs an HJB and an FP solver calls this, once per pair, naming the pair in ``context``.
    """
    hjb_problem, fp_problem = getattr(hjb_solver, "problem", None), getattr(fp_solver, "problem", None)
    hjb_volatility = getattr(hjb_problem, "volatility", None)
    fp_volatility = getattr(fp_problem, "volatility", None)
    kinds = getattr(hjb_problem, "volatility_kind", None), getattr(fp_problem, "volatility_kind", None)
    if _volatilities_differ(hjb_volatility, fp_volatility, *kinds):
        raise ValueError(
            f"{context}: paired HJB / FP solvers were built from problems with different volatility "
            f"(HJB={hjb_volatility!r}, FP={fp_volatility!r}); a coupled MFG pair is an adjoint pair and "
            f"must share it -- the Picard fixed point would correspond to neither problem. Build both "
            f"solvers from the same MFGProblem, or use create_paired_solvers. Issue #1603."
        )
    if problem is None or override is not None:
        return
    own, own_kind = getattr(problem, "volatility", None), getattr(problem, "volatility_kind", None)
    for side, solver_problem in (("HJB", hjb_problem), ("FP", fp_problem)):
        if solver_problem is None or solver_problem is problem:
            continue
        theirs = getattr(solver_problem, "volatility", None)
        theirs_kind = getattr(solver_problem, "volatility_kind", None)
        distinct_callables = callable(own) and callable(theirs) and own is not theirs
        if distinct_callables or _volatilities_differ(own, theirs, own_kind, theirs_kind):
            why = (
                "; two distinct callables count as different, since they cannot be compared"
                if distinct_callables
                else ""
            )
            raise ValueError(
                f"{context}: the {side} solver was built from a problem whose volatility differs from the "
                f"problem being solved (solved={own!r}, solver's={theirs!r}{why}). With no volatility= override "
                f"each solver reads "
                f"its own problem's volatility, so the interior would diffuse at the solver's value while the "
                f"boundary conditions read this problem's. Build the solvers from the problem being solved, or "
                f"pass volatility= (with volatility_kind for an array) to a coupling loop that takes it (#2378)."
            )


def resolve_backend(backend: Any, iterator_name: str) -> Any:
    """A backend from its name; a backend object, or None, as it is.

    It is called when the iterator is built, so that a bad value is refused early, and again by
    ``iteration_state.allocate_iterate``, since ``self.backend`` is an attribute that can be assigned afterwards.
    That function also checks that the array the backend allocates can be written.
    """
    if backend is None:
        return None
    if isinstance(backend, str):
        from mfgarchon.backends import create_backend

        return create_backend(backend)
    from mfgarchon.backends.base_backend import BaseBackend

    if isinstance(backend, BaseBackend):
        return backend
    raise TypeError(
        f"{iterator_name}: backend must be a backend name (str), a BaseBackend instance, or "
        f"None; got {type(backend).__name__}. Refs #2250."
    )


def matches_problem_sigma(problem: Any, volatility: Any, volatility_kind: str | None = None) -> bool:
    """Whether dropping this override would change nothing: it is ``problem.volatility`` itself with the problem's
    kind, or both are scalars equal to 1e-12.

    Another array or callable cannot be shown equal without evaluating it. ``numbers.Real`` includes
    ``np.float32``, which ``(int, float)`` does not.
    """
    own = getattr(problem, "volatility", None)
    if volatility is own:
        return volatility_kind == getattr(problem, "volatility_kind", None)
    if not isinstance(volatility, numbers.Real) or not isinstance(own, numbers.Real):
        return False
    return abs(float(volatility) - float(own)) <= 1e-12


def resolve_volatility_kwarg(
    params: Any,
    volatility: Any,
    volatility_kind: str | None,
    problem: Any,
    solver_name: str,
    method: str,
    side: str,
) -> dict[str, Any]:
    """The ``volatility`` and ``volatility_kind`` keywords for ``method``, or ``{}`` when there is nothing to hand
    over.

    The coupled routes that take an override ask here:

    - **The solver names the parameter:** hand it over with its kind, also when it equals the problem's own. A
      solver that names ``volatility`` and not ``volatility_kind`` is refused an override with a kind, rather than
      left to read the kind from the shape.
    - **It does not, and dropping the override would change the equation:** raise. Taking ``**kwargs`` is not
      naming it: a signature that accepts a keyword does not show that the solver reads it, and one half would run
      at another diffusion than the other.
    - **It does not, and dropping it changes nothing** (`matches_problem_sigma`): drop it.
    """
    if volatility is None:
        return {}
    if "volatility" in params:
        if volatility_kind is None:
            return {"volatility": volatility}
        if "volatility_kind" not in params:
            raise NotImplementedError(
                f"{solver_name}.{method} names 'volatility' but not 'volatility_kind', and the override "
                f"declares volatility_kind={volatility_kind!r}. Forwarding the value without its kind "
                f"would leave the solver to guess it from the shape (#2375 ruling 6)."
            )
        return {"volatility": volatility, "volatility_kind": volatility_kind}
    if matches_problem_sigma(problem, volatility, volatility_kind):
        return {}
    other = "FP" if side == "HJB" else "HJB"
    raise NotImplementedError(
        f"{solver_name}.{method} does not accept 'volatility', but a volatility override was "
        f"supplied. Its signature is ({', '.join(sorted(params))}). Dropping it would leave the "
        f"{side} side on problem.volatility while the {other} side uses the override, so the two equations "
        f"would be solved with different diffusion and the result would be neither problem "
        f"(Issue #1783). Either declare volatility on the solver's {method}, or remove it "
        f"from the solve. A solver taking **kwargs does not count as accepting it -- the parameter "
        f"must be named."
    )


def discount_kwarg(problem: Any) -> dict[str, Any]:
    """The ``discount_rate`` keyword for ``solve_hjb_system``, or ``{}`` where ``problem`` has no discount. A solver that
    does not name it is refused where the route is built (`refuse_a_solver_that_drops_the_discount`)."""
    return {} if problem.discount_rate is None else {"discount_rate": problem.discount_rate}


def resolve_source_kwarg(
    params: Any, source_term: Any, solver_name: str, method: str, side: str, *, origin: str | None = None
) -> dict[str, Any]:
    """The ``source_term`` keyword for ``method``, or ``{}`` when there is no source.

    The coupled routes ask here. A solver that names the parameter is handed the source; one that does not is refused,
    also when it takes ``**kwargs``, which does not show that it reads the source.

    A source is ``source_term(t, x) -> NDArray`` of N values at the solver's own evaluation points:
    ``geometry.get_spatial_grid()`` for a grid solver, the collocation points for GFDM. A function the user wrote
    reads them as a coordinate tuple, and a closure the library composed as an array of shape (N, d)
    (`evaluate_solver_source`).

    ``origin`` says what composed the source when the problem is not its only author, as for
    `RegimeSwitchingIterator`'s cross-regime term and a graph's coupling. The refusal then names it, and does not advise removing the term
    from the problem.
    """
    if source_term is None:
        return {}
    if "source_term" in params:
        return {"source_term": source_term}
    composed = origin if origin is not None else f"the problem composed a non-None {side} source"
    remedy = (
        f"Declare `source_term` on the solver's {method} -- a wrapper keeps the signature it wraps with "
        f"functools.wraps -- and the convention is"
        if origin is not None
        else f"Either declare `source_term` on the solver's {method} -- the convention is"
    )
    removal = "" if origin is not None else " -- or remove the term from the problem"
    raise NotImplementedError(
        f"{solver_name}.{method} does not accept 'source_term', but {composed}. Its signature is "
        f"({', '.join(sorted(params))}). Silently dropping it would solve a different problem (Issue #1424). "
        f"{remedy} source_term(t, x) -> (N,) with x a coordinate tuple of the solver's own evaluation "
        f"points{removal}. A solver taking "
        f"**kwargs does not count as accepting it: the parameter must be named. To find one that "
        f"does, ask any candidate the same question this check asks: "
        f"`'source_term' in inspect.signature(solver.{method}).parameters`. That is deliberately a "
        f"predicate rather than a list -- a list in an error message goes stale, and this one is "
        f"the check itself."
    )


def hjb_coupling_binding(hjb_solver: Any) -> CouplingBinding | None:
    """The coupling cost's binding from ``hjb_solver`` (``BaseHJBSolver.coupling_binding``), for `hjb_solve_kwargs`.
    None for a solver that is not a ``BaseHJBSolver``: its source takes the problem's own binding, which off a grid
    is none, and a declared cost is then refused by name."""
    from mfgarchon.alg.numerical.hjb_solvers.base_hjb import BaseHJBSolver

    return hjb_solver.coupling_binding() if isinstance(hjb_solver, BaseHJBSolver) else None


def hjb_terminal_binding(hjb_solver: Any) -> CouplingBinding | None:
    """The terminal coupling's binding from ``hjb_solver`` (``BaseHJBSolver.terminal_binding``), for
    ``problem.terminal_value``. None for a solver that is not a ``BaseHJBSolver``, as in `hjb_coupling_binding`:
    off a grid a declared terminal coupling is then refused by name."""
    from mfgarchon.alg.numerical.hjb_solvers.base_hjb import BaseHJBSolver

    return hjb_solver.terminal_binding() if isinstance(hjb_solver, BaseHJBSolver) else None


def call_handed[**P, R](solver_method: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> R:
    """Call a solver's method with a copy of each array argument and every other argument as it is. A coupled route
    reads its own arrays after the call, and a caller's solver may write into what it is handed, so every call that
    hands a solver an array goes through this. It is typed by the method's own signature, so that a type checker
    reads each call against it."""

    def own(value: Any) -> Any:
        return value.copy() if isinstance(value, np.ndarray) else value

    call: Callable[..., R] = solver_method
    return call(*(own(a) for a in args), **{k: own(v) for k, v in kwargs.items()})


def solver_signature(solver: Any, half: str) -> set[str]:
    """The parameter names of the solve method of ``solver`` for its ``half`` of a coupled solve: ``"HJB"`` reads
    ``solve_hjb_system``, ``"FP"`` reads ``solve_fp_system``.

    A route hands the value function, the problem's source and a volatility override by the keywords that these
    names show. So a signature that `inspect` cannot read is refused here, when the route is built, and so is an FP
    signature that names neither ``potential_field`` nor ``drift_field``, a ``(*args, **kwargs)`` wrapper's
    included: the route would have no keyword for the value function, and by position it would arrive where
    `FPFDMSolver` reads a drift.
    """
    method = {"HJB": "solve_hjb_system", "FP": "solve_fp_system"}[half]
    try:
        params = set(inspect.signature(getattr(solver, method)).parameters)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(
            f"{type(solver).__name__}.{method}: the {half} solver's signature cannot be read "
            f"({type(error).__name__}: {error}). A coupled route hands the value function, the problem's source and a "
            "volatility override by the keywords the signature shows, so it refuses a solver whose signature "
            "inspect.signature cannot read (#2209)."
        ) from error
    if half == "FP" and not params & {"potential_field", "drift_field"}:
        raise ValueError(
            f"{type(solver).__name__}.{method}: the FP solver's signature names neither potential_field nor drift_field "
            f"(it reads {sorted(params)}). A coupled route hands the value function by one of those two keywords, so it "
            "refuses an FP solver that takes neither: name the parameter that takes U potential_field (#2209)."
        )
    return params


def hjb_solve_kwargs(
    problem: Any,
    params: set[str],
    solver_name: str,
    *,
    M: np.ndarray,
    U: np.ndarray,
    volatility: float | np.ndarray | Any | None = None,
    volatility_kind: str | None = None,
    binding: CouplingBinding | None = None,
) -> dict[str, Any]:
    """The keywords an HJB solve receives from ``problem``: its composed source, its discount and any volatility override.

    For a loop that hands the problem's source to the solver unchanged; `MultiPopulationIterator` uses it once per
    population. A loop that adds a term of its own, as `RegimeSwitchingIterator` does, composes with
    ``compose_hjb_source`` and hands the sum through ``resolve_source_kwarg``.

    ``params`` is the parameter names of the solver's ``solve_hjb_system`` (`solver_signature`). ``binding`` is the
    solver's binding of the coupling cost (`hjb_coupling_binding`); off a grid the source has no other.
    """
    kwargs: dict[str, Any] = {}
    source_term = compose_hjb_source(problem, M, U, binding=binding, reader=solver_name)
    kwargs.update(
        resolve_volatility_kwarg(params, volatility, volatility_kind, problem, solver_name, "solve_hjb_system", "HJB")
    )
    kwargs.update(discount_kwarg(problem))
    kwargs.update(resolve_source_kwarg(params, source_term, solver_name, "solve_hjb_system", "HJB"))
    return kwargs


def fp_solve_kwargs(
    problem: Any,
    params: set[str],
    solver_name: str,
    *,
    M: np.ndarray,
    U: np.ndarray,
    drift_field: np.ndarray | Callable | Any | None = None,
    volatility: float | np.ndarray | Any | None = None,
    volatility_kind: str | None = None,
) -> dict[str, Any]:
    """The keywords an FP solve receives from ``problem``: its composed source, a ``drift_field`` the caller passes,
    and any volatility override. The twin of `hjb_solve_kwargs`; ``params`` is the parameter names of the solver's
    ``solve_fp_system``."""
    kwargs: dict[str, Any] = {}
    source_term = compose_fp_source(problem, M, U)
    if "drift_field" in params and drift_field is not None:
        kwargs["drift_field"] = drift_field
    kwargs.update(
        resolve_volatility_kwarg(params, volatility, volatility_kind, problem, solver_name, "solve_fp_system", "FP")
    )
    kwargs.update(resolve_source_kwarg(params, source_term, solver_name, "solve_fp_system", "FP"))
    return kwargs


class BaseCouplingIterator(ABC):
    """
    The base of the solvers that iterate between an HJB and an FP solver.

    A subclass that holds one pair calls ``_init_solver_signatures(hjb_solver, fp_solver)`` in ``__init__``, which
    ``_build_hjb_kwargs`` and ``_build_fp_kwargs`` need. It is no subclass of ``alg.base_solver.BaseMFGSolver``, which
    is the base of the HJB and FP solvers.
    """

    #: The parameter names of the HJB and FP solvers' solve methods, read when the route is built (`solver_signature`).
    _hjb_sig_params: set[str]
    _fp_sig_params: set[str]
    #: The route's HJB and FP solvers, on the routes that hold one pair; Graph, RegimeSwitching and MultiPopulation hold
    #: one per component and do not set these.
    hjb_solver: BaseHJBSolver
    fp_solver: BaseFPSolver
    #: The caller's overrides on those routes, which their constructors take and their hand-off reads.
    volatility: float | np.ndarray | Any | None
    volatility_kind: str | None
    drift_field: np.ndarray | Callable | Any | None
    #: The record of a solve's sweeps on those routes. Each solve makes its own.
    _record: SweepRecord | None

    def __init__(self, problem: MFGProblem) -> None:
        """
        Keep the problem, and refuse one that declares an input this route does not read.

        Args:
            problem: The MFG problem to solve
        """
        refuse_what_this_route_does_not_read(problem, type(self))
        self.problem = problem
        self.warm_start_data: dict[str, Any] | None = None
        self._solution_computed: bool = False
        # The FP solver's declared reading of its drift input, for resolve_fp_drift_kwargs
        self._fp_drift_convention: DriftConvention | None = None
        self._hjb_solver_name: str = "<hjb solver>"
        self._fp_solver_name: str = "<fp solver>"
        # The HJB solver's bindings of the coupling cost and the terminal coupling
        self._hjb_coupling_binding: CouplingBinding | None = None
        self._hjb_terminal_binding: CouplingBinding | None = None

    @staticmethod
    def _reshape_to(arr: np.ndarray, shape: tuple) -> np.ndarray:
        return arr.reshape(shape) if arr.shape != shape else arr

    def _init_solver_signatures(self, hjb_solver: Any, fp_solver: Any, drift_field: Any = None) -> None:
        """Read the pair's signatures, bindings and drift convention; call it in ``__init__`` once the solvers are
        stored. A ``drift_field`` of the caller's that the FP solver does not take is refused here.
        """
        from .fixed_point_utils import refuse_a_drift_the_solver_does_not_take

        self._hjb_solver_name = type(hjb_solver).__name__
        self._fp_solver_name = type(fp_solver).__name__
        self._hjb_coupling_binding = hjb_coupling_binding(hjb_solver)
        self._hjb_terminal_binding = hjb_terminal_binding(hjb_solver)
        self._hjb_sig_params = solver_signature(hjb_solver, "HJB")
        self._fp_sig_params = solver_signature(fp_solver, "FP")
        self._fp_drift_convention = getattr(fp_solver, "_drift_convention", None)
        if drift_field is not None:
            refuse_a_drift_the_solver_does_not_take(fp_solver, self._fp_sig_params)

    def _build_hjb_kwargs(
        self,
        *,
        M: np.ndarray,
        U: np.ndarray,
        volatility: float | np.ndarray | Any | None = None,
        volatility_kind: str | None = None,
    ) -> dict[str, Any]:
        """The keywords for ``solve_hjb_system``, by what the solver's signature takes.

        ``M`` and ``U`` are the iterates from which the problem's source is composed. They are required, so that a
        loop cannot leave the source out unnoticed.
        """
        return hjb_solve_kwargs(
            self.problem,
            self._hjb_sig_params,
            self._hjb_solver_name,
            M=M,
            U=U,
            volatility=volatility,
            volatility_kind=volatility_kind,
            binding=self._hjb_coupling_binding,
        )

    def _build_fp_kwargs(
        self,
        *,
        M: np.ndarray,
        U: np.ndarray,
        drift_field: np.ndarray | Callable | Any | None = None,
        volatility: float | np.ndarray | Any | None = None,
        volatility_kind: str | None = None,
    ) -> dict[str, Any]:
        """The keywords for ``solve_fp_system``, by what the solver's signature takes.

        ``M`` and ``U`` are the iterates from which the FP source is composed, required as in `_build_hjb_kwargs`.
        ``U`` is the one that the FP solve itself reads, which the order of the sweep decides (`FixedPointStep`):
        the new one under Gauss-Seidel, the old one under Jacobi.
        """
        return fp_solve_kwargs(
            self.problem,
            self._fp_sig_params,
            self._fp_solver_name,
            M=M,
            U=U,
            drift_field=drift_field,
            volatility=volatility,
            volatility_kind=volatility_kind,
        )

    @abstractmethod
    def solve(self) -> object:
        """Solve the coupled system and return the route's result.

        Each route adds its own parameters, every one of them optional, and takes no ``**kwargs``: a keyword
        outside its signature is Python's own ``TypeError``.
        """

    @abstractmethod
    def get_results(self) -> tuple[np.ndarray, np.ndarray]:
        """
        The computed ``(U, M)``.
        """

    def _iteration_state(self) -> IterationState | None:
        """The route's one iterate owner, or None for a route that holds one `IterationState` per component
        (GraphMFGSolver, RegimeSwitchingIterator). A route that returns None takes no warm start."""
        return None

    def set_warm_start_data(
        self,
        previous_solution: tuple[np.ndarray, np.ndarray],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        Start the next solve from a previous solution.

        Args:
            previous_solution: ``(U, M)`` of a previous solve, each of the iterate's shape ``(Nt + 1, *shape)``;
                copied
            metadata: Kept beside it, and not read

        Raises:
            NotImplementedError: On a route with no single iterate owner, whose `_iteration_state` returns None:
                GraphMFGSolver, RegimeSwitchingIterator, and any subclass that does not return one
            ValueError: When U or M is not of the iterate's shape or holds a non-finite value, naming the field
                (`IterationState.set_warm_start`)
        """
        U_prev, M_prev = previous_solution
        state = self._iteration_state()
        if state is None:
            raise NotImplementedError(
                f"{type(self).__name__} takes no warm start: it has no single iterate owner, its _iteration_state() "
                "returning None, as GraphMFGSolver and RegimeSwitchingIterator, which iterate one (U, M) per component, "
                "have none (the user's rulings of 2026-11-25, #2997). A subclass takes a warm start as "
                "FixedPointIterator does: one mfgarchon.alg.numerical.coupling.iteration_state.IterationState, built "
                "once and returned by every call of _iteration_state, whose start() its solve calls."
            )
        state.set_warm_start(U_prev, M_prev)
        self.warm_start_data = {"metadata": metadata or {}}

    def get_warm_start_data(self) -> tuple[np.ndarray, np.ndarray] | None:
        """
        The stored ``(U, M)``, or None without a warm start.
        """
        state = self._iteration_state()
        return None if state is None else state.warm_start()

    def clear_warm_start_data(self) -> None:
        """Forget the warm start."""
        state = self._iteration_state()
        if state is not None:
            state.clear_warm_start()
        self.warm_start_data = None

    @property
    def has_warm_start_data(self) -> bool:
        """Whether a warm start is stored."""
        return self.get_warm_start_data() is not None

    @property
    def is_solved(self) -> bool:
        """Whether a solve has ended, on `NewtonMFGSolver`; the other iterators do not record it."""
        return self._solution_computed
