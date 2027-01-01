"""
Characteristic feet of the semi-Lagrangian steps: how a step is cut, where its foot lies, and how a foot past a wall
is folded back.

The HJB step from t + dt to t evaluates u(t + dt) at the foot of the optimal trajectory that leaves x at t,

    x - dt * dH/dp(x, grad u, m),

with the velocity held constant over the step: explicit Euler, first order in dt.

Functions:
    check_substep_settings, cfl_substeps: how many sub-steps a step takes
    trace_characteristic_backward_1d, trace_characteristic_backward_nd: the foot of one node
    fold_into_domain, reflect_into_domain: many feet folded into the domain
    apply_boundary_conditions_1d, apply_boundary_conditions_nd: one foot folded into the domain
"""

from __future__ import annotations

import warnings

import numpy as np

from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read

# How finely a semi-Lagrangian step is cut when its CFL number exceeds max(1, cfl_target). Both halves of the SL pair
# (HJBSemiLagrangianSolver and FPSLSolver) share this function; each measures the CFL number on its own velocity and
# time level.
DEFAULT_CFL_TARGET = 0.9
DEFAULT_MAX_SUBSTEPS = 100


def _refuse_meaningless_substep_settings(cfl_target: float, max_substeps: int) -> None:
    """Refuse a sub-step schedule that means nothing: no positive, finite target, or no cap of at least 1."""
    if not 0 < cfl_target < np.inf:  # also refuses NaN
        raise ValueError(f"cfl_target must be positive and finite, got {cfl_target}")
    if not max_substeps >= 1:  # also refuses NaN, which would switch the cap off
        raise ValueError(f"max_substeps must be at least 1, got {max_substeps}")


def check_substep_settings(cfl_target: float, max_substeps: int) -> None:
    """Check a half's sub-step schedule when it is built: refuse one that means nothing, warn above 1.

    ``cfl_target`` is the *planned* crossing: the cells a sub-step's foot would cross at the velocity measured at the
    step's start. The HJB half's traced feet run past it, since the gradient can steepen within the step; the FP half
    holds its velocity fixed within a step and does not. A step is not split at all while its CFL number is at most
    ``max(1, cfl_target)``, so an unsplit foot can cross that many cells: one at the default, ``cfl_target`` above 1.

    Above 1 the target is accepted with a warning, not refused: the coupled sweeps can amplify an asymmetry there,
    and from which value depends on the problem and the grid (#2448). A half with a very large target does not
    sub-step at all, which the pair's duality check does not see, since it compares the declared switch.
    """
    _refuse_meaningless_substep_settings(cfl_target, max_substeps)
    if cfl_target > 1:
        warnings.warn(
            f"cfl_target={cfl_target} is above 1: a sub-step's foot may be planned to cross up to "
            f"{cfl_target} cells, on a half that sub-steps, and a step whose CFL number is at most "
            f"{cfl_target} is not split at all. It is accepted, but measure it on your problem. On "
            f"#1880's matrix fixture (sigma = 0.2) the HJB "
            f"half grew a seeded asymmetry 1.005x per sweep at 1.02, 1.121x at 1.1 and 2.190x at 1.5, "
            f"and an FP half at up to 1.5 beside a default HJB half was stable. At 50 either half "
            f"behaved as if it did not sub-step, which check_solver_duality does not detect. The "
            f"default is 0.9 (#2448, #2458).",
            UserWarning,
            stacklevel=3,
        )


def cfl_substeps(
    cfl: float, *, cfl_target: float = DEFAULT_CFL_TARGET, max_substeps: int = DEFAULT_MAX_SUBSTEPS
) -> int:
    """Sub-steps for one semi-Lagrangian step of CFL number ``cfl``.

    One when ``cfl <= 1``; otherwise ``ceil(cfl / cfl_target)``. A step that needs more than ``max_substeps`` is
    refused rather than capped, since a capped HJB step can run away: the HJB half's pointwise update takes one foot
    from the node's own gradient; for the quadratic control cost that can only overestimate the Lax-Oleinik infimum,
    and does once the foot is cells away.

    Both halves measure the CFL number on the velocity their foot moves at: the HJB half on dH/dp, the FP half on its
    drift.

    The two halves of the SL pair must structure a step alike: sub-stepped in both, or in neither. With one half
    sub-stepping alone, whichever it is, the coupled Picard sweeps can amplify an antisymmetric perturbation.
    """
    _refuse_meaningless_substep_settings(cfl_target, max_substeps)
    refuse_a_non_finite_read("cfl_substeps", "its sub-step count", {"the CFL number of the foot's velocity": cfl})
    if cfl <= 1.0:
        return 1
    needed = int(np.ceil(cfl / cfl_target))
    if needed > max_substeps:
        raise ValueError(
            f"A semi-Lagrangian step of CFL number {cfl:.2f} needs {needed} sub-steps at "
            f"cfl_target={cfl_target}, more than max_substeps={max_substeps} (capped, each sub-step "
            f"would have CFL number {cfl / max_substeps:.2f}). Neither half caps: a capped HJB step can "
            f"run away (#2438), and the FP half must sub-step as its HJB half does (#1880). Refine dt "
            f"(a larger Nt, with the solvers rebuilt for it), or raise max_substeps to at least "
            f"{needed}; a later Picard sweep can need more. In Expert Mode, create_paired_solvers(..., "
            f"hjb_config={{'max_substeps': n}}) hands the value to both halves."
        )
    return needed


def trace_characteristic_backward_1d(
    x_current: float,
    p_optimal: float,
    dt: float,
    use_jax: bool = False,
    jax_solve_fn: object | None = None,
) -> float:
    """
    The foot ``x_current - dt * p_optimal`` of a 1D step.

    Args:
        x_current: Current spatial position (scalar)
        p_optimal: Foot velocity dH/dp, which is the gradient p itself for H = |p|²/2 (scalar)
        dt: Time step size
        use_jax: Whether to use JAX acceleration
        jax_solve_fn: JAX solve function if available

    Returns:
        The foot, not folded into the domain
    """
    x_scalar = float(x_current) if np.ndim(x_current) > 0 else x_current
    p_scalar = float(p_optimal) if np.ndim(p_optimal) > 0 else p_optimal

    if use_jax and jax_solve_fn is not None:
        return float(jax_solve_fn(x_scalar, p_scalar, dt))

    return x_scalar - p_scalar * dt


def trace_characteristic_backward_nd(
    x_current: np.ndarray,
    p_optimal: np.ndarray,
    dt: float,
    dimension: int,
) -> np.ndarray:
    """
    The foot ``x_current - dt * p_optimal`` of an nD step.

    Args:
        x_current: Current spatial position, shape (dimension,)
        p_optimal: Foot velocity dH/dp, shape (dimension,)
        dt: Time step size
        dimension: Spatial dimension

    Returns:
        The foot, not folded into the domain, shape (dimension,)
    """
    x_vec = np.atleast_1d(x_current)
    p_vec = np.atleast_1d(p_optimal)

    if len(x_vec) != dimension or len(p_vec) != dimension:
        raise ValueError(f"x_current and p_optimal must have {dimension} components, got {len(x_vec)} and {len(p_vec)}")

    return x_vec - p_vec * dt


def _wrapped(x: float, xmin: float, xmax: float) -> float:
    """``x`` itself within ``[xmin, xmax]``, and its periodic image elsewhere."""
    return x if xmin <= x <= xmax else float(fold_into_domain(np.asarray(x), xmin, xmax, "periodic"))


def apply_boundary_conditions_1d(
    x: float,
    xmin: float,
    xmax: float,
    bc_type: str | None = None,
    max_reflections: int = 10,
) -> float:
    """
    Fold one point into the domain (1D).

    Args:
        x: Position to constrain
        xmin: Domain minimum
        xmax: Domain maximum
        bc_type: Boundary condition type:
            - 'periodic': Wrap around domain
            - 'reflect' / 'no_flux' / 'neumann': Mirror about boundary
            - anything else, None included: Clamp to boundary
        max_reflections: Maximum number of reflections; a point still outside after them is clamped. Default 10.

    Returns:
        Position within domain bounds
    """
    if bc_type == "periodic":
        return _wrapped(x, xmin, xmax)

    if bc_type in ("reflect", "no_flux", "neumann"):
        for _ in range(max_reflections):
            if x < xmin:
                x = 2 * xmin - x
            elif x > xmax:
                x = 2 * xmax - x
            else:
                break
        # Still outside after max_reflections
        return float(np.clip(x, xmin, xmax))

    return float(np.clip(x, xmin, xmax))


def reflect_into_domain(
    x: np.ndarray,
    xmin: float | np.ndarray,
    xmax: float | np.ndarray,
) -> np.ndarray:
    r"""
    Vectorized mirror-reflection of points into ``[xmin, xmax]`` (no-flux / Neumann fold).

    Closed-form triangle wave, equivalent to the iterated scalar reflection in
    :func:`apply_boundary_conditions_1d` (apply ``2*xmin - x`` / ``2*xmax - x`` until in
    bounds):

    .. math::
        x' = x_{\min} + L - \bigl|\,((x - x_{\min}) \bmod 2L) - L\,\bigr|,
        \qquad L = x_{\max} - x_{\min}.

    Identity for in-bounds ``x``; resolves arbitrarily many bounces in one pass. ``xmin`` /
    ``xmax`` may be scalars (1D) or per-axis arrays broadcastable against ``x`` (nD).

    Without the leading ``L -`` the formula is a point inversion about the domain's *center*
    (``x -> xmin + xmax - x``), which moves in-bounds points too.
    """
    span = xmax - xmin
    return xmin + span - np.abs(((x - xmin) % (2.0 * span)) - span)


#: The geometric operations :func:`bc_type_to_geometric_operation` can return. Named here so
#: :func:`fold_into_domain` can refuse anything else instead of folding it silently.
_FOLD_OPERATIONS = frozenset({"reflect", "periodic", "clamp"})


def fold_into_domain(
    x: np.ndarray,
    xmin: float | np.ndarray,
    xmax: float | np.ndarray,
    bc_op: str | tuple[str, ...],
) -> np.ndarray:
    r"""Fold departure points into ``[xmin, xmax]`` under the geometric operation ``bc_op``.

    ``bc_op`` must come from :func:`~mfgarchon.geometry.boundary.bc_utils.bc_type_to_geometric_operation`; this
    function dispatches on that vocabulary and no other.

    ``xmin`` / ``xmax`` are scalars (1D) or per-axis arrays broadcastable against ``x`` (nD).

    ``bc_op`` may be one operation per axis, from :func:`~mfgarchon.geometry.boundary.bc_utils.per_axis_operations`;
    axis ``d`` of ``x`` (its last dimension) is then folded by ``bc_op[d]``.

    Raises:
        ValueError: for any other operation, so that an unrecognised spelling does not pick a boundary condition.
    """
    if not isinstance(bc_op, str):
        lo, hi = np.broadcast_to(xmin, (len(bc_op),)), np.broadcast_to(xmax, (len(bc_op),))
        folded = np.array(x, dtype=float, copy=True)
        for axis, op in enumerate(bc_op):
            folded[..., axis] = fold_into_domain(folded[..., axis], lo[axis], hi[axis], op)
        return folded
    if bc_op == "reflect":
        return reflect_into_domain(x, xmin, xmax)
    if bc_op == "periodic":
        return xmin + (x - xmin) % (xmax - xmin)
    if bc_op == "clamp":
        return np.clip(x, xmin, xmax)
    raise ValueError(
        f"unknown geometric boundary operation {bc_op!r}; expected one of "
        f"{sorted(_FOLD_OPERATIONS)}. This fold dispatches on the vocabulary of "
        "bc_type_to_geometric_operation (Issue #1739)."
    )


def apply_boundary_conditions_nd(
    x: np.ndarray,
    bounds: list[tuple[float, float]],
    bc_type: str | tuple[str, ...] | None = None,
    max_reflections: int = 10,
) -> np.ndarray:
    """
    Fold one point into the domain (nD).

    Args:
        x: Position vector to constrain, shape (dimension,)
        bounds: List of (min, max) tuples for each dimension
        bc_type: Boundary condition type, or one per axis:
            - 'periodic': Wrap around domain
            - 'reflect' / 'no_flux' / 'neumann': Mirror about boundary
            - anything else, None included: Clamp to boundary
        max_reflections: Maximum number of reflections per dimension; a point still outside after them is clamped.
            Default 10.

    Returns:
        Position within domain bounds, shape (dimension,)
    """
    x_bounded = x.copy()
    dimension = len(bounds)

    for d in range(dimension):
        xmin, xmax = bounds[d]
        axis_type = bc_type if bc_type is None or isinstance(bc_type, str) else bc_type[d]
        if axis_type == "periodic":
            x_bounded[d] = _wrapped(x_bounded[d], xmin, xmax)
        elif axis_type in ("reflect", "no_flux", "neumann"):
            for _ in range(max_reflections):
                if x_bounded[d] < xmin:
                    x_bounded[d] = 2 * xmin - x_bounded[d]
                elif x_bounded[d] > xmax:
                    x_bounded[d] = 2 * xmax - x_bounded[d]
                else:
                    break
            x_bounded[d] = np.clip(x_bounded[d], xmin, xmax)
        else:
            x_bounded[d] = np.clip(x_bounded[d], xmin, xmax)

    return x_bounded
