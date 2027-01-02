"""
Characteristic feet of the semi-Lagrangian steps: how a step is cut, and how a foot past a wall is folded back.

The HJB step from t + dt to t evaluates u(t + dt) at the foot of the optimal trajectory that leaves x at t,

    x - dt * dH/dp(x, grad u, m),

with the velocity held constant over the step: explicit Euler, first order in dt.

Functions:
    check_substep_settings, cfl_substeps: how many sub-steps a step takes
    fold_into_domain: feet folded into the domain
"""

from __future__ import annotations

import warnings

import numpy as np

from mfgarchon.geometry.boundary.corner import fold_axis
from mfgarchon.geometry.boundary.periodic import wrap_axis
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


#: The geometric operations :func:`bc_type_to_geometric_operation` can return. Named here so
#: :func:`fold_into_domain` can refuse anything else instead of folding it silently.
_FOLD_OPERATIONS = frozenset({"reflect", "periodic", "clamp"})


def fold_into_domain(
    x: np.ndarray, xmin: float | np.ndarray, xmax: float | np.ndarray, bc_op: str | tuple[str, ...]
) -> np.ndarray:
    """Fold feet into the domain, at any distance from it.

    Args:
        x: The feet: of any shape for one operation, and with one column per axis for a tuple of them
        xmin, xmax: The domain's bounds: numbers for one operation, and one entry per axis for a tuple
        bc_op: ``"reflect"``, ``"periodic"`` or ``"clamp"``, or one of them per axis, as
            :func:`~mfgarchon.geometry.boundary.bc_utils.per_axis_operations` returns them

    Returns:
        The folded feet, in ``[xmin, xmax]``. A periodic axis keeps ``[xmin, xmax)``: its last node is its first.

    Raises:
        ValueError: for any other operation, so that an unrecognised spelling does not pick a boundary condition.
    """
    if not isinstance(bc_op, str):
        return np.stack([fold_into_domain(x[..., d], xmin[d], xmax[d], op) for d, op in enumerate(bc_op)], axis=-1)
    if bc_op == "reflect":
        return fold_axis(x, xmin, xmax)
    if bc_op == "periodic":
        return wrap_axis(x, xmin, xmax)
    if bc_op == "clamp":
        return np.clip(x, xmin, xmax)
    raise ValueError(
        f"unknown geometric boundary operation {bc_op!r}; expected one of "
        f"{sorted(_FOLD_OPERATIONS)}. This fold dispatches on the vocabulary of "
        "bc_type_to_geometric_operation (Issue #1739)."
    )
