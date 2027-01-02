"""Time-stepping routines for multi-dimensional Fokker-Planck FDM solver.

This module contains the forward time evolution logic for solving the FP equation
using finite differences on multi-dimensional grids.

Functions:
    solve_fp_nd_full_system: Main time evolution loop for nD FP equation
    solve_timestep_tensor_explicit: Explicit timestep with tensor diffusion
    solve_timestep_full_nd: Implicit timestep solver for a scalar, a field or a constant diagonal tensor

Mathematical Background:
    FP Equation: dm/dt + div(alpha * m) = Laplacian(D * m), D = sigma^2/2 per point (Ito; d_i d_j(A_ij m) for a
    tensor)

    The implicit scheme solves:
        (I/dt + A + D) m^{n+1} = m^n / dt

    where A is advection, D is diffusion operators.

The explicit steps take their advection from `tensor_calculus.advection` or AdvectionOperator, and the implicit step
assembles its matrix in the fp_fdm_alg_*.py modules.
"""

from __future__ import annotations

import itertools
import math
import numbers
import warnings
from functools import partial, reduce
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sparse

from mfgarchon.geometry.base import CartesianGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.boundary.conditions import BoundaryConditions, bound_to, wrapped_axes
from mfgarchon.geometry.boundary.periodic import repeated_endpoint_mirror, shared_at_repeated_endpoints
from mfgarchon.geometry.boundary.types import BCType, BoundaryFace, segment_robin_coefficients, segment_value
from mfgarchon.geometry.grids.tensor_grid import periodic_axis_spans
from mfgarchon.geometry.protocols.topology import periodic_axes
from mfgarchon.types.callable_protocols import (
    VOLATILITY_SLOTS,
    CallableRefusedError,
    _remembered,
    evaluate_solver_source,
    point_tuple,
)
from mfgarchon.utils.numerical import clip_nonnegative_or_raise, mass_fabricated_by_clip
from mfgarchon.utils.numerical.linear_solve import LinearSolve, checked_linear_solve, name_of
from mfgarchon.utils.numerical.mass_fabrication_gate import MAX_CLIP_MASS_FABRICATION, refuse_what_a_flux_takes_negative
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility, is_diagonal_tensor
from mfgarchon.utils.pde_coefficients import (
    CoefficientField,
    _DriftDispatcher,
    fp_drift_coefficient,
    resolve_volatility_override,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

from mfgarchon.utils.exceptions import InnerSolveFailure, report_inner_failure
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.non_finite_read import refuse_the_first_read_that_entered
from mfgarchon.utils.validation.functions import LIBRARY

from .fp_fdm_advection import _velocity_field, compute_advection_from_drift_nd, drift_from_value_function
from .fp_fdm_alg_divergence_centered import (
    add_boundary_no_flux_entries_divergence_centered,
    add_interior_entries_divergence_centered,
)
from .fp_fdm_alg_divergence_upwind import add_interior_entries_divergence_upwind
from .fp_fdm_bc import add_boundary_no_flux_entries_divergence_upwind
from .fp_fdm_operators import is_boundary_point, ito_diffusion
from .fp_fvm_flux import advective_outflow_rate

logger = get_logger(__name__)


# =============================================================================
# Scheme dispatch tables
# =============================================================================

_BOUNDARY_HANDLERS: dict[str, Any] = {
    "divergence_centered": add_boundary_no_flux_entries_divergence_centered,
    "divergence_upwind": add_boundary_no_flux_entries_divergence_upwind,
}

_INTERIOR_HANDLERS: dict[str, Any] = {
    "divergence_centered": add_interior_entries_divergence_centered,
    "divergence_upwind": add_interior_entries_divergence_upwind,
}

_VALID_SCHEMES = frozenset(_INTERIOR_HANDLERS)

# Schemes whose assembly handlers read `interface_velocity`. A velocity handed to any other scheme would be dropped, so
# `_why_a_velocity_is_not_consumed` tests against this set and the solve refuses it. The driver also reads here
# which schemes leave the scalar coefficient unread.
_INTERFACE_VELOCITY_SCHEMES = frozenset({"divergence_upwind"})

# Marker for "the scalar drift coefficient does not apply on this path": the consuming scheme carries alpha* per face
# and never reads the coefficient. NaN rather than 0.0, so that a scheme added to _INTERFACE_VELOCITY_SCHEMES without an
# interface_velocity branch fails at the per-timestep NaN guard instead of advecting at rate zero.
_COEFFICIENT_NOT_APPLICABLE = float("nan")


def _why_a_velocity_is_not_consumed(advection_scheme: str, use_tensor_diffusion: bool) -> str | None:
    """Why FP-FDM's step leaves a velocity unread, or None where it reads one: the one decider.

    A velocity is consumed only where the assembly it reaches has an ``interface_velocity`` parameter.
    `solve_timestep_tensor_explicit` has none, so where a tensor volatility takes that step no scheme reads it,
    ``divergence_upwind`` included; elsewhere the scheme must be in `_INTERFACE_VELOCITY_SCHEMES`. Its one reader is the
    guard in `solve_fp_nd_full_system`, on the scheme and volatility kind the solve resolved.
    """
    if use_tensor_diffusion:
        return (
            "no advection scheme reads 'interface_velocity' on the tensor-diffusion path "
            "(solve_timestep_tensor_explicit takes no such parameter), whatever the scheme"
        )
    if _resolve_and_validate_scheme(advection_scheme) not in _INTERFACE_VELOCITY_SCHEMES:
        return f"advection_scheme={advection_scheme!r} does not read 'interface_velocity'"
    return None


def _resolve_and_validate_scheme(advection_scheme: str) -> str:
    """Reject an unknown scheme name.

    One owner for the error string. ``solve_timestep_full_nd`` can be called directly, so it validates its own input
    through this too.
    """
    if advection_scheme not in _VALID_SCHEMES:
        raise ValueError(f"Unknown advection_scheme '{advection_scheme}'. Valid options: {sorted(_VALID_SCHEMES)}")
    return advection_scheme


# Dirichlet BC support for nD


def _add_boundary_dirichlet_entries(
    row_indices: list[int],
    col_indices: list[int],
    data_values: list[float],
    flat_idx: int,
    dt: float,
    bc_value: float,
) -> None:
    """Add sparse matrix entries for Dirichlet BC at a boundary point.

    Sets the row to enforce m(boundary) = bc_value by making the diagonal
    entry 1/dt and placing bc_value/dt in the RHS (handled by the caller).
    """
    row_indices.append(flat_idx)
    col_indices.append(flat_idx)
    data_values.append(1.0 / dt)


def _declares_dirichlet(boundary_conditions: Any) -> bool:
    """Could `_is_dirichlet_at_point` answer True anywhere: a uniform Dirichlet, a Dirichlet segment, or a DIRICHLET
    ``default_bc`` fall-through. The matrix assembly gives each such point an identity row, so the right-hand side
    must be written wherever this answers True. `_get_bc_type` is None for a mixed BC, so it cannot be the test."""
    if _get_bc_type(boundary_conditions) == "dirichlet":
        return True
    if any(seg.bc_type.value == "dirichlet" for seg in getattr(boundary_conditions, "segments", None) or []):
        return True
    default = getattr(boundary_conditions, "default_bc", None)
    return getattr(default, "value", None) == "dirichlet"


def _declares_a_wall_flux(boundary_conditions: Any) -> bool:
    """Could a face be FLUX or ROBIN: as a segment, a uniform condition's one segment included, or as ``default_bc``."""
    declared = [seg.bc_type for seg in getattr(boundary_conditions, "segments", None) or []]
    return not {BCType.FLUX, BCType.ROBIN}.isdisjoint([*declared, getattr(boundary_conditions, "default_bc", None)])


def _wall_nodes(face: BoundaryFace, shape: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
    """The nodes on a face."""
    at_the_wall = 0 if face.side == "min" else shape[face.axis] - 1
    along = [range(n) if axis != face.axis else (at_the_wall,) for axis, n in enumerate(shape)]
    return itertools.product(*along)


def _faces_of(
    kind: BCType, boundary_conditions: Any, grid: Any, shape: tuple[int, ...]
) -> list[tuple[BoundaryFace, Any]]:
    """The faces that a condition of this kind governs, each with its segment, as the face owner says."""
    if not _declares_a_wall_flux(boundary_conditions):
        return []
    faces = [(face, boundary_conditions.segment_for_face(face, grid)) for face in _wall_faces(grid, len(shape))]
    return [(face, segment) for face, segment in faces if segment.bc_type == kind]


def _robin_exits(
    boundary_conditions: Any, grid: Any, shape: tuple[int, ...], spacing: tuple[float, ...]
) -> np.ndarray | None:
    """What a Robin wall takes from the cells of its nodes, per unit of ``D m``: shape ``(*shape, d)``, or None without
    such a wall.

    A ROBIN face imposes J.n = (D/beta)(alpha m - g). The part in m is an exit at a finite rate, which leaves the cell of
    a wall node, half a cell wide along the face's axis (the no-flux handler's volume), at (D alpha/beta)/(dx/2). A node
    that a Dirichlet face takes is that face's.
    """
    faces = _faces_of(BCType.ROBIN, boundary_conditions, grid, shape)
    if not faces:
        return None
    exits = np.zeros((*shape, len(shape)))
    for face, segment in faces:
        alpha, beta = segment_robin_coefficients(segment, where=f"FP-FDM's ROBIN face {face.to_string()}")
        for multi_idx in _wall_nodes(face, shape):
            if not _is_dirichlet_at_point(boundary_conditions, multi_idx, shape, grid):
                exits[(*multi_idx, face.axis)] = alpha / beta / (spacing[face.axis] / 2.0)
    return exits


def _flux_sources(
    boundary_conditions: Any,
    grid: Any,
    shape: tuple[int, ...],
    spacing: tuple[float, ...],
    time: float | None,
    diffusion_at: Callable[[tuple[int, ...], int], float],
) -> np.ndarray | None:
    """The right-hand side a prescribed flux puts on the implicit step, or None when no face has one.

    A FLUX face imposes J.n = q, outward positive, and the datum of a ROBIN face is the flux q = -(D/beta) g beside its
    exit (`_robin_exits`), with D = ``diffusion_at(node, axis)``. The wall node owns half a cell along the face's axis
    (the no-flux handler's volume), so the face's flux enters its balance as -q/(dx/2), with the operator unchanged: the
    trapezoid mass then changes by exactly -q|face| per unit time. A flux is a face quantity, so a corner node takes each
    face's q over that face's piece. Each face is read through the face owner, as the Dirichlet rows read it, and its
    datum at the node and at ``time``, the level solved for, by the value owner a Dirichlet value goes through. A node a
    Dirichlet face takes keeps its identity row and gets nothing here.
    """
    flux_faces = [
        (face, segment, kind)
        for kind in (BCType.FLUX, BCType.ROBIN)
        for face, segment in _faces_of(kind, boundary_conditions, grid, shape)
    ]
    if not flux_faces:
        return None
    sources = np.zeros(int(np.prod(shape)))
    for face, segment, kind in flux_faces:
        half_cell = spacing[face.axis] / 2.0
        named = f"FP-FDM's {kind.name} face {face.to_string()}"
        for multi_idx in _wall_nodes(face, shape):
            if _is_dirichlet_at_point(boundary_conditions, multi_idx, shape, grid):
                continue
            where = f"{named} at node {tuple(int(i) for i in multi_idx)}"
            q = float(segment_value(segment, t=time, x=_node(grid, multi_idx), where=where, time_keyword="time"))
            if kind == BCType.ROBIN and q != 0.0:
                q *= -diffusion_at(multi_idx, face.axis) / segment_robin_coefficients(segment, where=named)[1]
            sources[grid.get_index(multi_idx)] -= q / half_cell
    return sources


def _refuse_flux_off_the_implicit_step(boundary_conditions: Any, path: str) -> None:
    """A step that lets nothing through a FLUX or a ROBIN face refuses one rather than solve it as a no-flux wall."""
    if _declares_a_wall_flux(boundary_conditions):
        raise NotImplementedError(
            f"FP-FDM's {path} lets nothing through a FLUX or a ROBIN face, so it would be solved as a no-flux wall "
            "(#2581). The implicit step (a U-derived or velocity drift, with a scalar, a field or a constant diagonal "
            "tensor) honours both."
        )


def _refuse_cap_off_the_implicit_step(boundary_conditions: Any, path: str) -> None:
    """A step that runs no capped-exit switch refuses a ``flux_capacity`` rather than solve the exit uncapped."""
    capped = [seg.name for seg in getattr(boundary_conditions, "segments", None) or () if seg.flux_capacity is not None]
    if capped:
        raise NotImplementedError(
            f"FP-FDM's {path} runs no capped-exit switch, so segment(s) {capped} would be solved as uncapped exits "
            "(#2581). The implicit step (a U-derived or velocity drift, with a scalar, a field or a constant diagonal "
            "tensor) honours flux_capacity."
        )


def _refuse_centered_off_the_implicit_step(advection_scheme: str, path: str) -> None:
    """A step that is upwind refuses the centered scheme rather than run the upwind one in its place."""
    if advection_scheme == "divergence_centered":
        raise NotImplementedError(
            f"FP-FDM's {path} is upwind and reads no advection_scheme, so 'divergence_centered' would run as "
            "'divergence_upwind'. The implicit step (a drift from the value function, with a scalar, a field or a "
            "constant diagonal tensor) has the centered scheme."
        )


def _refuse_another_shape(
    name: str, given: Any, shapes: dict[str, tuple[int, ...]], last: tuple[int, ...] | None = None
) -> None:
    """Refuse an array whose shape is none of ``shapes``, each under its name in words: the one check of the arrays that
    FP-FDM is handed on its grid. Another shape would be read as another problem: fewer levels as a shorter horizon, a
    velocity without its components as one speed along every axis. ``last`` is the shape with the components last."""
    shape = np.shape(given)
    if shape in shapes.values():
        return
    takes = " or ".join(f"{words} = {expected}" for words, expected in shapes.items())
    raise ValueError(
        f"FPFDMSolver: {name} has shape {shape}; on this grid it is {takes}."
        + (" Its components come last, as in FPFVMSolver; here they come before the grid." if shape == last else "")
    )


def _diffusion_laplacian(geometry: Any, boundary_conditions: Any) -> sparse.csr_matrix:
    """The Laplacian's matrix for the step that puts it in its system, the one for a callable drift. It adds no
    boundary term, so walls that do not all carry one condition are refused here, and so are types other than no-flux,
    Neumann and Dirichlet. Dirichlet the step refuses itself."""
    from mfgarchon.operators import laplacian_operator

    if boundary_conditions is not None and len(wrapped_axes(boundary_conditions, geometry)) < geometry.dimension:
        segment = boundary_conditions.uniform_segment
        if segment is None or segment.bc_type not in (BCType.NO_FLUX, BCType.NEUMANN, BCType.DIRICHLET):
            raise NotImplementedError(
                "FP-FDM's step for a callable drift takes no-flux on all walls, from "
                "no_flux_bc(dimension=d) or from segments with default_bc=BCType.NO_FLUX beside them. Got "
                f"{boundary_conditions!r}. The step for a potential takes walls that differ."
            )
    return laplacian_operator(geometry, bc=boundary_conditions).as_scipy_sparse()


def _refuse_an_inadmissible_cap(boundary_conditions: Any) -> None:
    """Every ``flux_capacity`` the BC carries is one FP-FDM honours, or the BC is refused: a cap goes on a DIRICHLET
    segment whose value is the number 0, and is a real c that a float holds, finite and >= 0, and not a bool.

    The one owner of that check. Three sites read it: the solver's constructor; ``solve_fp_nd_full_system``, before it
    writes level 0; and the step, ``solve_timestep_full_nd``. The last two can be handed a BC the constructor never
    saw: one set on the solver after construction, or either called directly.
    """
    for segment in getattr(boundary_conditions, "segments", None) or ():
        c = segment.flux_capacity
        if c is None:
            continue
        if segment.bc_type != BCType.DIRICHLET:
            raise NotImplementedError(
                f"FP-FDM: segment {segment.name!r} is {segment.bc_type.value} and carries a flux_capacity, which caps "
                "an exit: a DIRICHLET segment with value 0 on the FP's own BC (#2581)."
            )
        value = segment.value
        if isinstance(value, bool) or not (isinstance(value, numbers.Real) and value == 0):
            raise NotImplementedError(
                f"FP-FDM: segment {segment.name!r} carries a flux_capacity on a DIRICHLET with value {value!r}. A capped "
                "exit is a DIRICHLET whose value is the number 0: on the FP's own BC a DIRICHLET(g) with g != 0 is a "
                "prescribed density m = g, not an exit, and has no outflow to cap, and a callable or array value is "
                "not read as 0 here (#2581). Give the capped exit the value 0."
            )
        try:
            admissible = (
                not isinstance(c, bool) and isinstance(c, numbers.Real) and np.isfinite(float(c)) and float(c) >= 0
            )
        except OverflowError:  # an integer or a fraction past float's range is finite, but no float holds it
            admissible = False
        if not admissible:
            raise ValueError(
                f"FP-FDM: segment {segment.name!r} has flux_capacity {c!r}; a cap is a finite mass per unit time per "
                "unit boundary measure, >= 0, within float's range, not a bool, and no cap is None (#2581)."
            )


def _capped_exit_nodes(
    boundary_conditions: Any, dirichlet_nodes: list[int], shape: tuple[int, ...], grid: Any, spacing: tuple[float, ...]
) -> dict[int, tuple[Any, float]]:
    """The Dirichlet nodes whose governing segment carries a ``flux_capacity``, each with that segment and the half cell
    normal to its exit face, dx/2 along the face's axis.

    A node's outflow over the step is read off the no-flux row's balance, which counts every wall face of the node
    together; it is the exit face's alone only when each other wall face of the node is NO_FLUX. So every face that
    meets a capped face must be governed by a NO_FLUX segment, or the BC is refused. That is read on the faces, not
    on the nodes, so which segment governs a corner -- by priority or declaration order -- cannot decide between a
    refusal and a solve. A corner that a NO_FLUX face governs is a wall node: the cap then holds on the capped face
    less that corner's half cell, an O(h) difference.
    """
    _refuse_an_inadmissible_cap(boundary_conditions)
    faces = _wall_faces(grid, len(shape))
    governing = {face: boundary_conditions.segment_for_face(face, grid) for face in faces}
    for face, segment in governing.items():
        if segment.flux_capacity is None:
            continue
        for other in faces:
            met = governing[other]
            if other.axis != face.axis and met.bc_type != BCType.NO_FLUX:
                raise NotImplementedError(
                    f"FP-FDM: segment {segment.name!r} caps the {face.to_string()} face, which meets the "
                    f"{other.to_string()} face, governed by {met.name!r} ({met.bc_type.value}). A node where the two "
                    "meet counts the outflow of all its wall faces together, so the cap cannot be read on one face "
                    f"(#2581). Make every face that meets the capped {face.to_string()} face a NO_FLUX wall."
                )
    capped: dict[int, tuple[Any, float]] = {}
    for idx in dirichlet_nodes:
        multi_idx = tuple(int(i) for i in grid.get_multi_index(idx))
        segment = _segment_at_node(boundary_conditions, multi_idx, shape, grid)
        if segment is None or segment.flux_capacity is None:
            continue
        exit_face = next(face for face in _faces_of_node(multi_idx, shape, grid) if governing[face] is segment)
        capped[idx] = (segment, spacing[exit_face.axis] / 2.0)
    return capped


def _refuse_a_cap_off_upwind(names: list[str], advection_scheme: str) -> None:
    """A capped exit on any scheme but ``divergence_upwind`` is refused.

    Per node and step the cap is a linear complementarity problem: m >= 0, outflow <= c |face| dt, and their product
    zero. Upwind's matrix is an M-matrix, which makes its solution unique, so the switch's root is the one. On
    ``divergence_centered`` a node can satisfy all three both capped and absorbing, and nothing the switch or its
    check reads tells the wrong root from the right one.
    """
    if names and advection_scheme != "divergence_upwind":
        raise NotImplementedError(
            f"FP-FDM: segment(s) {sorted(set(names))} carry a flux_capacity, which advection_scheme={advection_scheme!r} does not "
            "honour: off upwind the capped exit's complementarity can have two roots at a node, and the switch could "
            "take the wrong one (#2581). Use advection_scheme='divergence_upwind'."
        )


def _with_capped_rows(
    A: sparse.csr_matrix,
    b: np.ndarray,
    walls: sparse.csr_matrix,
    balance: np.ndarray,
    capped: list[int],
    capped_exits: dict[int, tuple[Any, float]],
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """The step with each capped node's Dirichlet row replaced by its FLUX(c) row: the no-flux row ``walls`` holds
    there, and ``balance - c / (dx/2)`` on its right-hand side."""
    if not capped:
        return A, b
    take = np.zeros(A.shape[0])
    take[capped] = 1.0
    A_capped = (sparse.diags(1.0 - take) @ A + sparse.diags(take) @ walls).tocsr()
    b_capped = b.copy()
    for i in capped:
        segment, half = capped_exits[i]
        b_capped[i] = balance[i] - segment.flux_capacity / half
    return A_capped, b_capped


def _refuse_a_capped_node_negative(
    m: np.ndarray,
    capped: list[int],
    capped_exits: dict[int, tuple[Any, float]],
    weights: np.ndarray,
    grid: Any,
    time: float | None,
) -> None:
    """A capped node the step takes negative, past the gate's threshold, is refused, never clipped.

    No upwind input should reach it: upwind's step matrix is an M-matrix, so each exit node's complementarity, m >=
    0, outflow <= c |face| dt and their product zero, is a linear complementarity problem with a unique solution,
    which holds m >= 0 at a capped node, and the switch ends at it.
    """
    negative = [i for i in capped if m[i] < 0.0]
    if not negative:
        return
    positive = float(weights @ np.maximum(m, 0.0))
    made = float(sum(weights[i] * -m[i] for i in negative))
    share = made / positive if positive > 0 else float("inf")
    if share <= MAX_CLIP_MASS_FABRICATION:
        return
    worst = min(negative, key=lambda i: m[i])
    segment, _ = capped_exits[worst]
    node = tuple(int(j) for j in grid.get_multi_index(worst))
    raise ValueError(
        f"FP-FDM: in the step to t={time}, the capped exit {segment.name!r} (flux_capacity {segment.flux_capacity}) "
        f"holds node {node} at m = {m[worst]:.3e}; clipping its capped nodes would fabricate {share:.3e} of the mass, "
        f"past the threshold {MAX_CLIP_MASS_FABRICATION:.0e}, so the step is refused (#2581). The switch caps a node "
        "only where its absorbing outflow exceeds the cap, which is meant to keep it non-negative on upwind."
    )


def _wall_faces(grid: Any, ndim: int) -> list[BoundaryFace]:
    """The faces ``grid`` has: both faces of each axis it does not declare periodic, which has none."""
    periodic = periodic_axes(grid) if grid is not None else {}
    return [BoundaryFace(axis, side) for axis in range(ndim) if axis not in periodic for side in ("min", "max")]


def _faces_of_node(multi_idx: tuple[int, ...], shape: tuple[int, ...], grid: Any) -> list[BoundaryFace]:
    """The faces of ``grid`` a node lies on: none inside, one on a face's interior, two or more at a corner or edge. An
    axis ``grid`` declares periodic has no face, so a node at its first or last index lies on none."""
    periodic = periodic_axes(grid) if grid is not None else {}
    faces = []
    for d in range(len(shape)):
        if d in periodic:
            continue
        if multi_idx[d] == 0:
            faces.append(BoundaryFace(d, "min"))
        if multi_idx[d] == shape[d] - 1:
            faces.append(BoundaryFace(d, "max"))
    return faces


def _segment_at_node(
    boundary_conditions: Any, multi_idx: tuple[int, ...], shape: tuple[int, ...], geometry: Any = None
) -> Any:
    """The segment governing a wall node, from the face owner, or None for an interior node.

    A node on several faces takes `BoundaryConditions.segment_for_corner`'s answer, the same one the FDM Dirichlet
    rows use, on the same ``geometry`` (the grid), on which the owner reads a ``region``, ``sdf_region`` or
    ``region_name`` placement. Nothing here catches the owner's refusal: a BC it cannot place on a face is refused,
    not read as "no Dirichlet here".
    """
    faces = _faces_of_node(multi_idx, shape, geometry)
    if not faces:
        return None
    return boundary_conditions.segment_for_corner(faces, geometry)


def _is_dirichlet_at_point(
    boundary_conditions: Any,
    multi_idx: tuple[int, ...],
    shape: tuple[int, ...],
    geometry: Any = None,
) -> bool:
    """Is this node Dirichlet: does the segment governing it, per the face owner, impose DIRICHLET?"""
    segment = _segment_at_node(boundary_conditions, multi_idx, shape, geometry)
    return segment is not None and segment.bc_type == BCType.DIRICHLET


def _get_dirichlet_value_at_point(
    boundary_conditions: Any,
    multi_idx: tuple[int, ...],
    shape: tuple[int, ...],
    *,
    time: float | None = None,
    point: np.ndarray | None = None,
    geometry: Any = None,
) -> float:
    """The Dirichlet value at a boundary node: its governing segment's value, read by the owner at ``time`` and at the
    node ``point``. The time stepping passes the level it solves for, t_{k+1}."""
    segment = _segment_at_node(boundary_conditions, multi_idx, shape, geometry)
    if segment is None or segment.bc_type != BCType.DIRICHLET:
        raise RuntimeError(f"FP-FDM read a Dirichlet value at node {tuple(multi_idx)}, which is on no Dirichlet wall.")
    # The governing segment's value, read by the value owner the accessor itself uses. Not re-resolved through a face:
    # a `default_bc` fall-through segment is built per query, so it is no face's segment by identity.
    where = f"FP-FDM's Dirichlet row at node {tuple(int(i) for i in multi_idx)}"
    return float(segment_value(segment, t=time, x=point, where=where, time_keyword="time"))


def prescribed_nodes_and_values(
    boundary_conditions: Any, shape: tuple[int, ...], grid: Any, time: float | None
) -> tuple[list[int], list[float]]:
    """The nodes whose rows the implicit step holds at a prescribed density, flat, and the values it holds there at
    ``time``: each boundary node the per-point resolver answers Dirichlet, read through the BC's value owner. The
    step's right-hand side writes these, and `FPFDMSolver.prescribed_density` returns them, so a coupled route's cold
    start holds at a later level what the step holds there."""
    nodes: list[int] = []
    values: list[float] = []
    if not _declares_dirichlet(boundary_conditions):
        return nodes, values
    ndim = len(shape)
    for idx in range(int(np.prod(shape))):
        multi_idx = np.unravel_index(idx, shape)
        if is_boundary_point(multi_idx, shape, ndim) and _is_dirichlet_at_point(
            boundary_conditions, multi_idx, shape, grid
        ):
            nodes.append(idx)
            values.append(
                _get_dirichlet_value_at_point(
                    boundary_conditions, multi_idx, shape, time=time, point=_node(grid, multi_idx), geometry=grid
                )
            )
    return nodes, values


def _grid_axes(grid: Any) -> tuple[np.ndarray, ...]:
    """The grid's node axes, read only from `CartesianGrid`, the type that declares them and their order."""
    if not isinstance(grid, CartesianGrid):
        raise TypeError(
            f"FP-FDM reads node coordinates only from a CartesianGrid, the type that declares them and their order; "
            f"the problem's geometry is a {type(grid).__name__} (#2490)."
        )
    return grid.coordinates


def _node(grid: Any, multi_idx: tuple[int | np.integer[Any], ...]) -> np.ndarray:
    """The coordinates of a grid node, one point of shape (d,)."""
    axes = _grid_axes(grid)
    return np.array([axes[d][multi_idx[d]] for d in range(len(multi_idx))], dtype=float)


def volatility_varies(volatility: Any, read: np.ndarray) -> bool:
    """Whether a per-point volatility takes the Ito branch, Delta(D m), of an FP-FDM step: the one test both the
    explicit and the implicit step read. It reads the volatility at ``read`` alone, the flat nodes whose own value
    the step reads, each step handing the set it reads (the implicit step, the column support of its kept rows' unit
    stencil; the explicit step, every node `shared_at_repeated_endpoints` keeps). A non-finite entry there reads as
    varying, so it takes the branch where each entry enters its own column and the step names it. A volatility that
    varies only at nodes the step does not read (a periodic repeated endpoint, a Dirichlet node no kept row reads)
    reads as uniform; there the two branches differ by rounding alone."""
    arr = np.asarray(volatility, dtype=float)
    if arr.ndim == 0:
        return False
    return not float(np.ptp(arr.reshape(-1)[read])) <= 1e-12


def initial_density_as_held(m_initial: Any) -> np.ndarray:
    """Level 0 as the FP-FDM step holds it: the caller's initial density at every node, in every BC layout, a node whose
    BC prescribes a value included. The step's rows hold the prescribed value from level 1 on, so an uncapped exit's
    level-0 content leaves in the first step and is counted in its outflow record; a capped exit's queues. A
    coefficient that reads the density reads this row at step 0. The solver's door reads it, and the time loop starts
    from it."""
    return np.array(m_initial, dtype=np.float64, copy=True)


def _get_bc_type(boundary_conditions: Any) -> str | None:
    """
    Get BC type string from boundary conditions object.

    Args:
        boundary_conditions: Any BC object

    Returns:
        BC type string (e.g., "dirichlet", "no_flux") or None
    """
    from mfgarchon.geometry.boundary import BoundaryConditions

    if not isinstance(boundary_conditions, BoundaryConditions):
        return None  # None, or an object FP-FDM cannot honour: its dispatch refuses the latter

    # Unified BC: has is_uniform property and type property
    try:
        # Try accessing type - may raise ValueError for mixed BC
        return boundary_conditions.type
    except ValueError:
        # Mixed BC: type property raises ValueError when segments have different types.
        # If all segments share the same type, return it (e.g., all Dirichlet).
        try:
            types = {seg.bc_type.value for seg in boundary_conditions.segments}
            if len(types) == 1:
                return types.pop()
        except (AttributeError, TypeError):
            pass
        return None


if TYPE_CHECKING:
    from collections.abc import Callable


def reads_the_density(volatility: Any) -> bool:
    """Whether a volatility is a callable of the density m, by the arguments it names."""
    return callable(volatility) and "m" in _remembered(volatility, VOLATILITY_SLOTS, "volatility").passes


#: The linear solves that a step of `_at_its_own_density` may take.
OWN_DENSITY_PASSES = 100
#: The L1 error, relative to the mass, that one iteration in each step may leave in the density over a whole solve:
#: `_at_its_own_density`, or a caller's linear solve. A step that has both has it twice.
STEP_RTOL = 1e-10


def _allowed_residual(mass: float, horizon: float, terms: float) -> float:
    """The L1 norm of a step's residual at which its iteration may stop: the step's part of `STEP_RTOL`, by its length in
    the horizon. The errors of the steps add up where a step does not expand the L1 distance of two densities, which is on
    the upwind scheme, where the drift does not read m and sigma(m)^2 m does not fall. Beside it stands an allowance for
    the rounding of ``terms``, the L1 norm of what the residual is the sum of, which grows as 1 / dx^2."""
    return STEP_RTOL * mass / horizon + 100.0 * np.finfo(float).eps * terms


def _solve_directly(A: Any, b: np.ndarray, x0: np.ndarray) -> np.ndarray:
    return sparse.linalg.spsolve(A, b)


def _judged(
    linear_solve: LinearSolve,
    level: int,
    *,
    weights: np.ndarray,
    spans: tuple[int | None, ...],
    shape: tuple[int, ...],
    horizon: float,
    policy: str,
    record: list[InnerSolveFailure] | None,
) -> LinearSolve:
    """A caller's ``linear_solve`` for the systems of the step to ``level``, with what it returns judged by
    `_allowed_residual`. ``policy`` and ``record`` are `mfgarchon.utils.exceptions.report_inner_failure`'s.

    The unknowns that a row gives are taken from it: a row with its diagonal alone, as a Dirichlet wall's, and the
    repeated endpoint of a periodic axis, which is the node it repeats. An error there would spread over the domain by more
    than its residual shows, and by more on a finer grid. In the other rows of an upwind step no entry off the diagonal is
    positive, and in the grid's weights w a column sums to w / dt or more. So dt times the L1 norm of the residual bounds the
    L1 error of the density. Under the centered scheme it bounds that of the mass. A step can solve several systems, for a
    flux, a capped exit or a volatility of m, and reports the first one that misses."""
    solve = checked_linear_solve(linear_solve, "FPFDMSolver")
    nodes = np.arange(weights.size, dtype=float).reshape(shape)
    same_as = shared_at_repeated_endpoints(nodes, spans, shape).ravel().astype(np.intp)
    # The two ends of a periodic axis are one node, with the cells of both
    cells = np.bincount(same_as, weights=weights, minlength=weights.size)
    reported = False

    def judged(A: Any, b: np.ndarray, x0: np.ndarray) -> np.ndarray:
        nonlocal reported
        A = A.tocsr()
        if not (np.all(np.isfinite(A.data)) and np.all(np.isfinite(b))):
            return _solve_directly(A, b, x0)  # it has no solution, and the time loop names the read that entered it
        x = solve(A.copy(), b.copy(), x0.copy())
        if not np.all(np.isfinite(x)):
            raise CallableRefusedError(
                f"FPFDMSolver: linear_solve {name_of(linear_solve)!r} returned {np.sum(~np.isfinite(x))} value(s) that are "
                f"not finite in the step to t_idx={level}, for a system that is."
            )
        given = np.diff(A.indptr) == 1
        x = np.where(given, b / A.diagonal(), x)[same_as]
        residual = float(cells @ np.abs(A @ x - b))
        allowed = _allowed_residual(float(cells @ np.abs(x)), horizon, float(cells @ (abs(A) @ np.abs(x))))
        if not residual <= allowed < math.inf and not reported:
            reported = True
            reason, measure = "the caller's linear solve is not exact enough", "the L1 norm of A x - b"
            report_inner_failure(
                InnerSolveFailure(level, residual, allowed, 1, reason, measure),
                f"FPFDMSolver: linear_solve {name_of(linear_solve)!r} left a residual of {residual:.3e} in the step to "
                f"t_idx={level}, and {allowed:.3e} is allowed ({measure}): the steps of a solve share an error of "
                f"{STEP_RTOL:.0e} of the mass. Lower the tolerance it solves to, and see whether it reports a success.",
                solver="FPFDMSolver",
                steps=1,
                residual=residual,
                policy=policy,
                record=record,
                on_raise=" To keep the step as it is, set on_inner_failure='record'.",
                on_record=" A coupled solve does not report convergence over it.",
            )
        return x

    return judged


class _DiffusionOfTheDensity:
    """D(m) at every node, for a volatility that reads the density m: ``read_at(m)`` is the volatility, of ``kind`` "field"
    or "tensor". A periodic axis's repeated endpoint has the D of the node it repeats, as in the step.

    ``read`` marks the nodes whose D the step reads: every one, unless `_at_its_own_density` finds fewer. No row of the
    implicit step reads a corner between two Dirichlet walls, for one, so what D is there is not judged."""

    def __init__(self, read_at: Callable[[np.ndarray], Any], grid: Any, kind: str) -> None:
        self._read_at, self._kind = read_at, kind
        self._shape, self._spans = tuple(grid.get_grid_shape()), periodic_axis_spans(grid)
        self.read = np.ones(self._shape, dtype=bool)
        self._colour = self._shared(np.indices(self._shape).sum(axis=0)) % 2 == 0

    def _shared(self, values: np.ndarray) -> np.ndarray:
        return shared_at_repeated_endpoints(values, self._spans, self._shape)

    def of(self, volatility: Any) -> np.ndarray:
        """D for a volatility that has been read."""
        d = np.asarray(diffusion_from_volatility(np.asarray(volatility), kind=self._kind))
        return self._shared(np.broadcast_to(d, self._shape) if self._kind == "field" else d)

    def __call__(self, m: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return self.of(self._read_at(m))

    def where_a_node_moves(self, m: np.ndarray, step: float, *, moved: bool = True) -> np.ndarray:
        """D at every node with that node's density times ``1 + step`` and its neighbours' as they are: the two colours of
        a checkerboard, one after the other. Moving every node at once would leave a body that reads the field whole,
        such as one of ``m / np.max(m)``, unmoved. ``moved=False`` gives D with the other colour's densities moved."""
        one, other = (self(np.where(nodes, m * (1.0 + step), m)) for nodes in (self._colour, ~self._colour))
        return np.where(self._colour.reshape(m.shape + (1,) * (one.ndim - m.ndim)) == moved, one, other)

    def slope_of_the_flux(self, m: np.ndarray, d: np.ndarray) -> np.ndarray:
        """d(D m)/dm = D + m dD/dm at every node, in that node's own density, where D(m) is ``d``.

        m dD/dm is a difference quotient over 1e-5 of the node's density: forward, backward where D is not finite on that
        side, and 0, which holds D at ``m``, where it is finite on neither."""
        step = 1e-5
        with np.errstate(all="ignore"):
            rise = (self.where_a_node_moves(m, step) - d) / step
            if not np.all(np.isfinite(rise)):
                backward = (d - self.where_a_node_moves(m, -step)) / step
                rise = np.where(np.isfinite(rise), rise, np.where(np.isfinite(backward), backward, 0.0))
            return d + rise

    def rounding(self, m: np.ndarray, d: np.ndarray, slope: np.ndarray) -> np.ndarray:
        """How far D is from its line of ``slope``, `slope_of_the_flux`, one part in 1e7 above ``m``: the rounding of a
        volatility computed in less than double precision. More than 1e-6 of ``d`` is no rounding and counts as 0: D
        jumps there. A kink of D within the 1e-5 that ``slope`` is taken over counts as rounding, whatever the precision."""
        step = 1e-7
        with np.errstate(all="ignore"):
            off = np.abs(self.where_a_node_moves(m, step) - d - step * (slope - d))
        return np.where(off <= 1e-6 * d, off, 0.0)


def _secant(ends: list[np.ndarray], gaps: list[np.ndarray]) -> np.ndarray:
    """Anderson's step for a map whose values are ``ends`` and whose values less their arguments are ``gaps``, oldest
    first: the combination of ``ends`` whose gap is least in the mean square."""
    end_steps, gap_steps = np.diff(ends, axis=0).T, np.diff(gaps, axis=0).T
    return ends[-1] - end_steps @ np.linalg.lstsq(gap_steps, gaps[-1], rcond=1e-10)[0]


def _warn_where_the_flux_falls(
    slope: np.ndarray, d: np.ndarray, m: np.ndarray, t: float, grid: Any, warned_of: set[str]
) -> None:
    """Warn, unless ``warned_of`` has it already, where D(m) m falls as m grows: ``slope`` is `slope_of_the_flux` at
    ``m``, and more than a hundredth of the diffusion ``d`` below 0. Of a tensor that is any entry of the diagonal
    against its own of ``d``, or any direction against the trace of ``d``."""
    if "a falling flux" in warned_of:
        return
    somewhere = " in some direction" if d.ndim > m.ndim else ""
    if d.ndim > m.ndim:
        known = np.all(np.isfinite(slope), axis=(-2, -1))
        least = np.linalg.eigvalsh(np.where(known[..., None, None], slope, 0.0))[..., 0]
        slope, d = (np.diagonal(tensor, axis1=-2, axis2=-1) for tensor in (slope, d))
        falls = np.any(slope < -0.01 * d, axis=-1) | (least < -0.01 * np.sum(d, axis=-1))
    else:
        falls = slope < -0.01 * d
    if not np.any(falls):
        return
    warned_of.add("a falling flux")
    at = np.unravel_index(int(np.argmax(falls)), falls.shape)
    where = tuple(float(axis[i]) for axis, i in zip(_grid_axes(grid), at, strict=True))
    warnings.warn(
        f"FPFDMSolver: sigma(m)^2 m falls{somewhere} as m grows, first at t = {t:.6g}, x = {where}, where m = {m[at]:.6g}. The "
        "density's equation is a backward diffusion there, so its answer moves with the grid and the time step, and a "
        "finer one does not settle it. Said once for each solver (docs/user/CONVENTIONS.md § The density the HJB step "
        "reads).",
        RuntimeWarning,
        skip_file_prefixes=(LIBRARY,),
    )


@np.errstate(over="ignore", invalid="ignore")  # sigma can be infinite at a node that no row of the step reads
def _at_its_own_density(
    linear_step: Callable[[np.ndarray, np.ndarray], np.ndarray],
    laplacian: sparse.csr_matrix,
    *,
    diffusion_at: _DiffusionOfTheDensity,
    volatility: float | np.ndarray,
    start: np.ndarray,
    l1: Callable[[np.ndarray], Any],
    horizon: float,
    missed: list[InnerSolveFailure] | None,
    level: int,
) -> np.ndarray:
    """The density m of an implicit step whose diffusion Laplacian(D(m) m), D = sigma(m)^2 / 2, reads m itself.

    ``linear_step(e, c)`` solves the step with Laplacian(e m + c) for the diffusion. ``laplacian`` holds the rows that
    this solve reads, so its columns are the nodes whose volatility the step reads. ``volatility`` is the volatility at
    ``start``, and ``l1`` is the L1 norm of the problem's measure. Each pass puts a line through the last iterate for
    f(m) = D(m) m. Its slope is that of f, which is Newton's step, or 0 where f falls.

    Newton's slope alone can alternate for ever between the two sides of a kink of sigma, since neither side's slope
    holds on the other. So where the residual did not fall by a tenth, the slope is at least the chord of f between the
    two iterates, which spans the kink. Half of that chord is kept at each later pass, so that Newton's step returns.

    A volatility may read the field whole, as ``m / np.max(m)`` does. Neither the slope nor the chord, which are of f at a
    node in that node's density, holds what the other nodes do to it. There the next iterate is `_secant` over the last
    six passes, which finds the few directions that this leaves out.

    The residual is ``laplacian`` applied to the line's error, in L1. Where f does not fall and the advection is upwind, a
    step does not expand the L1 distance of two densities, and the stop is `_allowed_residual`. A residual that no longer
    falls also stops within the volatility's own rounding, `_DiffusionOfTheDensity.rounding`, and what is left of it there
    is not bounded by `STEP_RTOL`.

    An iterate can be negative: the volatility is read at 0 there. A step that does not end takes D at its last iterate,
    which keeps the mass and the sign, and says so in ``missed``. None there, on a failure-path re-run, makes one pass."""
    shape = start.shape

    def size(field: np.ndarray) -> float:
        return float(l1(field.reshape(shape)))

    m, d, last, kept = start, diffusion_at.of(volatility), math.inf, np.zeros(shape)
    # The volatility reads the field whole if D at a node moves with other nodes' densities.
    diffusion_at.read = np.isin(np.arange(start.size), laplacian.indices).reshape(shape)
    whole = np.any((diffusion_at.where_a_node_moves(m, 1e-3, moved=False) != diffusion_at(m))[diffusion_at.read])
    ends: list[np.ndarray] = []
    gaps: list[np.ndarray] = []
    e = np.maximum(diffusion_at.slope_of_the_flux(m, d), 0.0)
    passes = 0
    while passes < OWN_DENSITY_PASSES:
        passes += 1
        flux = d * m
        m_next = linear_step(e, flux - e * m).reshape(shape)
        if missed is None or not np.all(np.isfinite(m_next)):  # a non-finite read: the caller names it
            return m_next
        read_at = np.maximum(m_next, 0.0)
        d_next = diffusion_at(read_at)
        flux_next = d_next * m_next
        residual = size(laplacian @ (flux + e * (m_next - m) - flux_next).ravel())
        if not math.isfinite(residual):
            reason = "the volatility is not finite at a density the iteration reached"
            residual, bound = math.inf, 0.0
            break
        bound = _allowed_residual(size(m_next), horizon, size(abs(laplacian) @ np.abs(flux_next).ravel()))
        if residual <= bound:
            return m_next
        gap, stalled, last = m_next - m, residual > 0.9 * last, residual
        slope = diffusion_at.slope_of_the_flux(read_at, d_next)
        if stalled:
            off = diffusion_at.rounding(read_at, d_next, slope)
            if residual <= 10.0 * size(abs(laplacian) @ (off * read_at).ravel()):
                return m_next
        if whole:  # the secant
            ends, gaps = [*ends[-5:], m_next.ravel()], [*gaps[-5:], gap.ravel()]
            m = np.maximum(_secant(ends, gaps), 0.0).reshape(shape) if len(ends) > 1 else m_next
            d = diffusion_at(np.maximum(m, 0.0))
            slope = diffusion_at.slope_of_the_flux(np.maximum(m, 0.0), d)
        else:  # a volatility of the node's own density: the chord
            if stalled:
                moved = np.abs(gap) > 1e-9 * np.max(read_at)
                chord = np.divide(flux_next - flux, gap, out=np.zeros(shape), where=moved)
                kept = np.maximum(kept, chord)
            else:
                kept = 0.5 * kept
            m, d = m_next, d_next
        e = np.maximum(slope, kept)
    else:
        reason = "the linear solves are spent"
    missed.append(InnerSolveFailure(level, residual, bound, passes, reason, "the L1 norm of the step's residual"))
    return linear_step(d, np.zeros(shape)).reshape(shape)


def solve_timestep_explicit_with_drift(
    M_current: np.ndarray,
    drift: np.ndarray,
    dt: float,
    volatility: float | np.ndarray,
    geometry: CartesianGrid,
    boundary_conditions: BoundaryConditions,
    source_term: np.ndarray | None = None,
    cached_laplacian: Any | None = None,  # pre-computed Laplacian sparse matrix
    own_density: Callable[..., np.ndarray] | None = None,  # `_at_its_own_density`, for a volatility that reads it
    linear_solve: LinearSolve = _solve_directly,
) -> np.ndarray:
    """
    Solve one timestep using semi-implicit scheme with direct drift.

    Uses operator splitting (Lie splitting):
    1. Implicit diffusion: (I - dt*Δ(D ·)) m* = m^k, D = σ²/2 per point (Itô), at m* where σ reads the density
    2. Explicit advection: m^{k+1} = m* - dt * div(α * m*)

    The diffusion step is unconditionally stable; the advection step has a CFL limit.

    Parameters
    ----------
    M_current : np.ndarray
        Current density field
    drift : np.ndarray
        Drift field. For 1D: shape (N,). For nD: shape (ndim, N1, N2, ...)
    dt : float
        Time step
    volatility : float or np.ndarray
        SDE volatility σ (the diffusion is D = σ²/2) (scalar or spatially varying)
    geometry : CartesianGrid
        The grid the density lives on
    boundary_conditions : BoundaryConditions
        Boundary conditions on the faces of the axes ``geometry`` does not declare periodic. One that names a face of
        a periodic axis, or carries any condition when every axis is periodic, is refused.

    Returns
    -------
    np.ndarray
        Updated density at next timestep

    Notes
    -----
    The diffusion matrix is LaplacianOperator.as_scipy_sparse()'s. With no_flux_bc() both steps conserve mass.
    """
    shape = M_current.shape
    N_total = int(np.prod(shape))

    sigma_arr = np.asarray(volatility)
    spans = periodic_axis_spans(geometry)
    # The nodes whose own volatility this step reads: every node its shared coefficient keeps, which is all but a
    # periodic repeated endpoint (it takes the value of the node it repeats, below).
    if sigma_arr.ndim > 0 and sigma_arr.shape[: len(shape)] == tuple(shape):
        nodes = np.arange(int(np.prod(shape)), dtype=float).reshape(shape)
        kept = shared_at_repeated_endpoints(nodes, spans, shape).reshape(-1) == nodes.reshape(-1)
        varying_sigma = volatility_varies(sigma_arr, np.flatnonzero(kept))
    else:
        varying_sigma = volatility_varies(sigma_arr, np.arange(sigma_arr.size))

    # RHS: m^k / dt
    # Note: No b_bc term needed - BCs are incorporated into L_matrix
    b_rhs = M_current.ravel() / dt

    def with_ito(unit: sparse.csr_matrix, d_field: np.ndarray) -> sparse.csr_matrix:
        """Per-point sigma, as Ito diffusion Delta(D m): the unit mass-conservative Laplacian acting on D m, so w^T L = 0
        carries over to any D."""
        d_field = shared_at_repeated_endpoints(d_field, spans, shape)
        return sparse.eye(N_total) / dt - ito_diffusion({"laplacian": unit}, {"laplacian": d_field})

    # Step 1: implicit diffusion (I/dt - L_D) m* = m^k/dt, mass-conservative no-flux stencil.
    if own_density is not None:
        unit = _diffusion_laplacian(geometry, boundary_conditions)

        def linear_step(e: np.ndarray, c: np.ndarray) -> np.ndarray:
            c = shared_at_repeated_endpoints(c, spans, shape)
            return linear_solve(with_ito(unit, e), b_rhs + unit @ c.ravel(), M_current.ravel())

        M_star = own_density(linear_step, unit)
    elif varying_sigma:
        unit = _diffusion_laplacian(geometry, boundary_conditions)
        A_diffusion = with_ito(unit, np.asarray(diffusion_from_volatility(sigma_arr, kind="field")))
        M_star = linear_solve(A_diffusion, b_rhs, M_current.ravel()).reshape(shape)
    else:
        # Scalar (or uniform-array) sigma: unit mass-conservative Laplacian scaled by the scalar D.
        scalar_sigma = float(sigma_arr.reshape(-1)[0]) if sigma_arr.ndim > 0 else float(volatility)
        D = diffusion_from_volatility(scalar_sigma)
        # Reuse the cached unit Laplacian (constant sigma across time steps) if given.
        if cached_laplacian is not None:
            L_matrix = cached_laplacian
        else:
            L_matrix = _diffusion_laplacian(geometry, boundary_conditions)
        A_diffusion = sparse.eye(N_total) / dt - D * L_matrix
        M_star = linear_solve(A_diffusion, b_rhs, M_current.ravel()).reshape(shape)

    # Step 2: explicit advection by the drift handed. The boundary conditions are passed, since AdvectionOperator reads
    # none as periodic, and the divergence is the conservative one, so that mass driven against a no-flux wall does not
    # leak.
    advection_term = compute_advection_from_drift_nd(M_star, drift, geometry, bc=boundary_conditions)
    M_next = M_star - dt * advection_term

    # Step 3: Add source term (MMS verification)
    if source_term is not None:
        M_next += dt * source_term.reshape(shape)

    return M_next


def _refuse_partial_periodic(geometry: Any, dimension: int, consumer: str | None = None) -> None:
    """Refuse a grid that declares some of its axes periodic and not others.

    This assembly wraps every axis or none. A wall node is routed to `_BOUNDARY_HANDLERS`, which cannot wrap, so a
    channel -- no-flux walls beside a periodic axis -- would be assembled as no-flux on every face, with no error.
    Which axes wrap is the grid's (`periodic_axes`).

    Called where the handlers are dispatched, `solve_timestep_full_nd`, and by `FPFDMSolver` at hand-over, and by the
    FP velocity builder, which names itself as ``consumer``.
    """
    periodic = periodic_axes(geometry) if geometry is not None else {}
    if periodic and len(periodic) < dimension:
        raise NotImplementedError(
            (f"{consumer}, which builds for FP-FDM: " if consumer else "")
            + f"FP-FDM wraps every axis or none, and this grid declares axes {sorted(periodic)} of {dimension} "
            "periodic (a channel). Its wall rows cannot wrap, so it would be solved as no-flux on every face. Use a "
            "grid periodic on every axis or on none, or the semi-Lagrangian pair, which honours a different BC on "
            "each axis (#1560). Per-axis FP-FDM is #2505. (#2495)"
        )


def solve_fp_nd_full_system(
    m_initial_condition: np.ndarray,
    U_solution_for_drift: np.ndarray | None,
    problem: Any,
    boundary_conditions: BoundaryConditions | None = None,
    show_progress: bool | None = None,
    backend: Any | None = None,
    volatility: float | np.ndarray | Any | None = None,
    advection_scheme: str = "divergence_upwind",
    # Callable drift
    drift_field: Callable | None = None,
    # Progress callback for HierarchicalProgress
    progress_callback: Callable[[int], None] | None = None,
    # MMS verification support
    source_term: Callable | None = None,
    # A velocity array
    velocity_field: np.ndarray | None = None,
    volatility_kind: str | None = None,
    outflow: dict[str, np.ndarray] | None = None,
    drift_free: bool = False,
    on_inner_failure: str = "raise",
    inner_failures: list[InnerSolveFailure] | None = None,
    warned_of: set[str] | None = None,
    linear_solve: LinearSolve | None = None,
) -> np.ndarray:
    """
    Solve multi-dimensional FP equation using full-dimensional sparse linear system.

    ``outflow``, when given, is filled with each DIRICHLET segment's cumulative outflow: the mass that left through it
    by each time level, from 0 at the first, negative where mass came in. The implicit step records it; the explicit
    steps refuse those walls. Internal: its one reader is FPFDMSolver's private record (#2846).

    Evolves density forward in time from t=0 to t=T by directly assembling
    and solving the full multi-dimensional system at each timestep.

    Parameters
    ----------
    m_initial_condition : np.ndarray
        Initial density at t=0. Shape: (N1, N2, ..., Nd)
    U_solution_for_drift : np.ndarray | None
        Value function over time-space grid. Shape: (Nt+1, N1, N2, ..., Nd)
        Used to compute drift velocity v = -coupling_coefficient * grad(U)
        Must be None when drift_field or velocity_field is provided:
            supplying more than one drift input is ambiguous and raises.
    velocity_field : np.ndarray | None
        Precomputed velocity field α*(t, x) at the faces. Shape: (Nt+1, ndim, *spatial_shape) for nD; for 1D
        (Nt+1, faces) or (Nt+1, nodes), entry i at the face between nodes i and i+1. When provided, used directly
        without U→α conversion.
    problem : MFGProblem
        The MFG problem definition with geometry and parameters
    boundary_conditions : BoundaryConditions | None
        Boundary condition specification (default: no-flux)
    show_progress : bool
        Whether to display progress bar
    backend : Any | None
        Array backend (currently unused, NumPy only)
    volatility : float | np.ndarray | Callable | None
        The SDE volatility, not the diffusion. None uses problem.volatility with the problem's kind; an array needs
        volatility_kind; a callable sigma(t, x, m) is read per point unless volatility_kind="tensor".
    volatility_kind : str | None
        "field" (one sigma per point, spatial or (Nt+1, *grid)) or "tensor" (a (d, k) noise matrix,
        constant or per point) for an array; "tensor" for a tensor-valued callable.
    advection_scheme : str
        Advection term discretization scheme. Options:
        - "divergence_centered": Divergence form + centered fluxes
          (conservative via telescoping, oscillates for Peclet > 2)
        - "divergence_upwind": Divergence form + upwind fluxes
          (conservative via telescoping, stable, O(dx))
    drift_field : Callable | None
        Optional callable drift field:
        - None: Use U_solution_for_drift to compute drift
        - Callable: State-dependent drift α(t, x, m) -> ndarray
          Signature: (t: float, x: list[ndarray], m: ndarray) -> ndarray
          Returns drift vector field at the nodes, shape (ndim, N1, N2, ..., Nd)
          where ndim is spatial dimension; for 1D (N1,) or a number too.
    drift_free : bool
        The caller handed no drift, so ``U_solution_for_drift`` is zero and forms none: no drift coefficient is
        resolved for a Hamiltonian that is not separable, or for none. A non-zero ``U_solution_for_drift`` with it is
        refused.
    on_inner_failure, inner_failures : str, list
        What a step does that does not reach the density its volatility reads (`_at_its_own_density`), or whose
        ``linear_solve`` is not exact enough (`_judged`): "raise", or "record" into ``inner_failures``, by
        `mfgarchon.utils.exceptions.report_inner_failure`.
    warned_of : set, optional
        What `_warn_where_the_flux_falls` and `_warn_of_a_step_past_the_explicit_limit` have warned of. A caller that hands
        its own set is warned once of each for that set; None warns once for this call.
    linear_solve : callable, optional
        ``linear_solve(A, b, x0) -> x`` for each linear system of the steps, judged by `_judged`. None is a direct solve.

    Returns
    -------
    np.ndarray
        Density evolution over time. Shape: (Nt+1, N1, N2, ..., Nd)

    Notes
    -----
    - No splitting error: Direct discretization preserves operator coupling
    - Mass conservation: Proper flux balance at all boundaries
    - Non-negativity: round-off below 0 is clipped, and a step that would need more is refused
    - Forward time evolution: k=0 -> Nt-1
    - Complexity: O(N^d) unknowns per timestep

    Mathematical Formulation
    ------------------------
    FP Equation: dm/dt + div(m * v) = Laplacian(D m), D = sigma^2/2 per point; d_i d_j(A_ij m) for a tensor (Ito)

    Direct Discretization:
        (I/dt + A + D) m^{n+1} = m^n / dt

    where:
    - I: identity matrix (size N_total x N_total)
    - A: advection operator (full multi-D upwind discretization)
    - D: diffusion operator (full multi-D Laplacian)
    """
    _refuse_an_inadmissible_cap(boundary_conditions)
    # Get problem dimensions
    ndim = problem.geometry.dimension
    shape = tuple(problem.geometry.get_grid_shape())
    dt = problem.dt
    # One dispatch on the declared kind, for an override and for the problem's own volatility alike.
    volatility, volatility_kind = resolve_volatility_override(
        volatility, volatility_kind, problem=problem, consumer="solve_fp_nd_full_system"
    )
    # Is the drift a callable?
    use_callable_drift = drift_field is not None and callable(drift_field)
    tensor_shapes = ((ndim, ndim), (*shape, ndim, ndim))
    if volatility_kind == "tensor" and not callable(volatility) and np.shape(volatility) not in tensor_shapes:
        raise ValueError(
            f"FPFDMSolver: a volatility_kind='tensor' volatility has shape {np.shape(volatility)}; on this grid it is "
            f"{tensor_shapes[0]}, one matrix, or {tensor_shapes[1]}, one per node."
        )
    # A constant diagonal tensor is one diffusion per axis, which the implicit step's stencils take; any other tensor, and
    # every tensor beside a callable drift, is the explicit step's.
    is_per_axis = (
        volatility_kind == "tensor"
        and not use_callable_drift
        and not callable(volatility)
        and np.shape(volatility) == (ndim, ndim)
        and is_diagonal_tensor(np.asarray(volatility))
    )
    if is_per_axis:
        CoefficientField(volatility, None, "volatility", dimension=ndim).validate_tensor_psd(np.asarray(volatility))
    use_tensor_diffusion = volatility_kind == "tensor" and not is_per_axis
    # `drift_free` is the caller's word that U forms no drift, so a U that would form one is refused, not dropped.
    if drift_free and U_solution_for_drift is not None and np.any(np.asarray(U_solution_for_drift, dtype=float) != 0.0):
        raise ValueError(
            "solve_fp_nd_full_system: drift_free=True says no drift was handed, but U_solution_for_drift is not zero and "
            "would form one, with no drift coefficient read for it (#2977). Pass drift_free=False with a U that forms a "
            "drift."
        )
    # The drift coefficient is the Hamiltonian's: alpha* = -c grad(U), c = 1/control_cost. `fp_drift_coefficient` raises
    # for a Hamiltonian whose optimal control has no such form, so it is asked for only where the step reads it: such a
    # problem still runs with a velocity handed.
    _resolved_coefficient: list[float] = []

    def resolve_coupling_coefficient() -> float:
        """Drift coefficient c in alpha* = -c*grad(U), resolved once, only if consumed."""
        if not _resolved_coefficient:
            _resolved_coefficient.append(fp_drift_coefficient(problem, context="FPFDMSolver, from potential_field=U"))
        return _resolved_coefficient[0]

    def coefficient_the_step_reads() -> float:
        """The scalar coefficient the step's handler reads. Where the drift is a velocity, an array or a function, no
        coefficient of U is resolved: it gets the NaN marker, but for an array that is not consumed. That one is all
        zero (the guard below refuses any other), U is the zero-U dispatcher's, and 0.0 gives the drift exactly.
        Without a velocity the drift comes from U, and c is resolved.
        """
        if use_callable_drift:
            return _COEFFICIENT_NOT_APPLICABLE
        if velocity_field is None:
            # A solve handed no drift (``drift_free``) forms none from its zero U, so no coefficient is asked of a
            # Hamiltonian that is not separable, or of none, and 0.0 gives that drift exactly. A separable one is
            # resolved, its refusals included.
            from mfgarchon.core.hamiltonian import SeparableHamiltonian

            if drift_free and not isinstance(getattr(problem, "hamiltonian_class", None), SeparableHamiltonian):
                return 0.0
            return resolve_coupling_coefficient()
        return _COEFFICIENT_NOT_APPLICABLE if _velocity_is_consumed else 0.0

    # Get grid spacing and geometry
    spacing = problem.geometry.get_grid_spacing()
    grid = problem.geometry  # Geometry IS the grid

    # A velocity goes to the implicit step as interface_velocity
    _velocity_array = velocity_field  # Store for per-timestep slicing
    # A misspelled scheme is reported as such here, before the velocity guard below reads the name.
    _resolve_and_validate_scheme(advection_scheme)
    # Whether the velocity is consumed is `_why_a_velocity_is_not_consumed`'s to say: it depends on the scheme and on
    # the volatility's kind.
    _unconsumed = _why_a_velocity_is_not_consumed(advection_scheme, use_tensor_diffusion)
    _velocity_is_consumed = velocity_field is not None and _unconsumed is None
    if use_tensor_diffusion:
        _refuse_flux_off_the_implicit_step(boundary_conditions, "explicit tensor-diffusion step")
        _refuse_cap_off_the_implicit_step(boundary_conditions, "explicit tensor-diffusion step")
        if not drift_free:
            _refuse_centered_off_the_implicit_step(advection_scheme, "explicit tensor-diffusion step")
        if linear_solve is not None:
            raise NotImplementedError(
                "FPFDMSolver: linear_solve= would not be read, since the step of this volatility tensor is explicit and "
                "solves no linear system. Leave it out, or give a volatility that the implicit step takes: a number, one "
                "sigma per point, or a constant diagonal tensor without a callable drift."
            )
    elif use_callable_drift:
        _refuse_flux_off_the_implicit_step(boundary_conditions, "explicit step for a callable drift")
        _refuse_cap_off_the_implicit_step(boundary_conditions, "explicit step for a callable drift")
        _refuse_centered_off_the_implicit_step(advection_scheme, "explicit step for a callable drift")

    # More than one drift input is ambiguous, whichever pair it is: each arm below would drop the others.
    _drift_inputs = [
        name
        for name, given in (
            ("velocity_field", velocity_field is not None),
            ("U_solution_for_drift", U_solution_for_drift is not None),
            ("drift_field", drift_field is not None),
        )
        if given
    ]
    if len(_drift_inputs) > 1:
        raise NotImplementedError(
            f"{len(_drift_inputs)} drift inputs were supplied ({', '.join(_drift_inputs)}), and the "
            f"dispatch below is a precedence order: the winner silently discards the rest, so the "
            f"solve would run on one of them and report nothing about the others (Issue #1632). "
            f"Supply exactly one drift input."
        )
    Nt = problem.Nt + 1  # the time levels
    # Each array is named by the argument that FPFDMSolver.solve_fp_system took it under.
    _refuse_another_shape("M_initial", m_initial_condition, {"grid": shape})
    if U_solution_for_drift is not None:
        _refuse_another_shape("potential_field", U_solution_for_drift, {"(Nt + 1, *grid)": (Nt, *shape)})
    if velocity_field is not None:
        if ndim == 1:
            faces = periodic_axis_spans(grid)[0] or shape[0] - 1
            velocities = {"(Nt + 1, faces)": (Nt, faces), "(Nt + 1, nodes)": (Nt, *shape)}
        else:
            velocities = {"(Nt + 1, d, *grid)": (Nt, ndim, *shape)}
        _refuse_another_shape("drift_field", velocity_field, velocities, last=(Nt, *shape, ndim) if ndim > 1 else None)
    # An unconsumed velocity would be dropped, which is harmless only when it is all zeros.
    if velocity_field is not None and not _velocity_is_consumed and np.any(velocity_field):
        _where = _unconsumed
        raise NotImplementedError(
            f"A non-zero velocity_field cannot be honoured: {_where}, so the step would not read it; a "
            f"velocity passed by hand would be dropped and the solve would return a pure-diffusion density "
            f"that looks converged (Issue #1632). The coupling layer hands FP-FDM a velocity for a "
            f"Hamiltonian whose drift is not known to be -c*grad(U) (drift_is_the_control_costs is false, "
            f"#2900), so this can arise with no velocity passed by hand. Where drift_is_the_control_costs "
            f"holds, as for a Hamiltonian as the library ships it, supply the value function instead -- "
            f"'potential_field' on FPFDMSolver.solve_fp_system, 'U_solution_for_drift' here -- and the drift "
            f"is derived as -c*grad(U). Otherwise use one of {sorted(_INTERFACE_VELOCITY_SCHEMES)} with a "
            f"scalar, a per-point or a constant diagonal tensor volatility, whose step reads the velocity."
        )
    if velocity_field is not None:
        # Zero-U dispatcher: a velocity is the only drift input here.
        drift = _DriftDispatcher(drift_field=None, Nt=Nt, spatial_shape=shape, dimension=ndim)
    elif U_solution_for_drift is not None:
        drift = _DriftDispatcher(
            drift_field=U_solution_for_drift,
            Nt=Nt,
            spatial_shape=shape,
            dimension=ndim,
        )
    elif use_callable_drift:
        drift = _DriftDispatcher(
            drift_field=drift_field,
            Nt=Nt,
            spatial_shape=shape,
            dimension=ndim,
        )
    else:
        raise ValueError("Either velocity_field, U_solution_for_drift, or callable drift_field must be provided")

    # Tensor or scalar diffusion, on the kind resolved above
    if use_tensor_diffusion:
        # Tensor diffusion path
        tensor_base = volatility
        sigma_base = None  # Not used for tensor diffusion
    else:
        # Scalar diffusion: a scalar, a field, or a callable read per point; or one diffusion per axis.
        if is_per_axis:
            sigma_base = np.asarray(volatility, dtype=float)
        elif isinstance(volatility, numbers.Real):
            sigma_base = float(volatility)
        elif callable(volatility) or isinstance(volatility, np.ndarray):
            # Callable: evaluated per timestep. Array: spatially or spatiotemporally varying.
            sigma_base = volatility
        else:
            raise TypeError(
                f"volatility must be a real scalar, an ndarray or a callable, got {type(volatility).__name__}"
            )
        tensor_base = None

    # The caller's initial density is refused where it is negative, not clipped: a direct call bypasses MFGProblem's
    # check.
    if np.any(m_initial_condition < 0):
        raise ValueError(
            f"m_initial_condition contains negative values (min={float(np.min(m_initial_condition)):.6e}). "
            "An initial density must be non-negative; the solver does not clip it (Issue #1683)."
        )

    # Allocate solution array
    M_solution = np.zeros((Nt, *shape), dtype=np.float64)
    M_solution[0] = initial_density_as_held(m_initial_condition)

    steps_out: list[dict[str, float]] | None = [] if outflow is not None else None

    # Set default boundary conditions: none where every axis wraps, since there is no face to govern.
    if boundary_conditions is None:
        boundary_conditions = (
            BoundaryConditions(dimension=ndim) if len(periodic_axes(grid)) == ndim else no_flux_bc(dimension=ndim)
        )
    boundary_conditions = bound_to(boundary_conditions, grid)  # once: the steps' own binds make no copy

    # Progress bar over the n_time_points - 1 steps, off when progress_callback reports to HierarchicalProgress
    use_external_progress = progress_callback is not None
    from mfgarchon.utils.progress import create_progress_bar, should_show_progress

    timestep_range = create_progress_bar(
        range(Nt - 1),
        verbose=should_show_progress(show_progress) and not use_external_progress,
        desc=f"FP {ndim}D (full system)",
    )

    # Pre-compute spatial grid for source term evaluation (if needed)
    if source_term is not None:
        x_grid = grid.get_spatial_grid()  # (N, d) ndarray

    # For a constant sigma the Laplacian matrix is the same at every time step: assemble it once.
    _cached_laplacian = None
    _is_constant_sigma = not callable(getattr(problem, "volatility", None)) and not isinstance(
        getattr(problem, "volatility", None), np.ndarray
    )
    # Only cache for uniform BCs, and only where the cache's one reader runs: the explicit step for a callable drift with
    # scalar diffusion (the time loop's second arm). The implicit step builds its own operator and never reads it.
    _bc_is_uniform = getattr(boundary_conditions, "is_uniform", False) if boundary_conditions is not None else False
    periods = wrapped_axes(boundary_conditions, grid)
    cacheable = _bc_is_uniform or len(periods) == ndim
    if _is_constant_sigma and cacheable and drift.is_callable() and not use_tensor_diffusion:
        try:
            _cached_laplacian = _diffusion_laplacian(grid, boundary_conditions)
        except (ValueError, AttributeError):
            _cached_laplacian = None  # Fallback: rebuild each step

    # A volatility per node that reads the density is read at the density its step ends at; a tensor's step is explicit.
    solves_for_its_density = not use_tensor_diffusion and reads_the_density(sigma_base)
    measure = problem.spatial_measure() if solves_for_its_density else None
    warned_of = set() if warned_of is None else warned_of
    judged = None
    if linear_solve is not None:
        judged = partial(
            _judged,
            linear_solve,
            weights=np.asarray(grid.measure_weights(), dtype=float).ravel(),
            spans=periodic_axis_spans(grid),
            shape=shape,
            horizon=float(problem.T),
            policy=on_inner_failure,
            record=inner_failures,
        )

    # Time evolution loop (forward in time)
    for k in timestep_range:
        M_current = M_solution[k]
        step_out: dict[str, float] | None = {} if steps_out is not None else None

        # What step k reads, in the order it reads it: the drift (a callable drift's output, U at t_k, or the velocity
        # at t_k), the coefficient (the volatility at t_k, or its tensor), then the source at t_{k+1} (implicit). The
        # step takes them from this mapping, so a non-finite result can be traced to the first of them that entered it.
        # U and the velocity are named by the argument FPFDMSolver.solve_fp_system took them under, potential_field and
        # drift_field. With a velocity handed, U is the zero-U dispatcher's, which is not a read.
        reads: dict[str, Any] = {}
        U_current = own_density = flux_slope = None
        if drift.is_callable():
            velocity = drift.evaluate_velocity_at(k, _grid_axes(grid), M_current, dt)
            shapes = {"(d, *grid)": (ndim, *shape)} | ({"(nodes,)": shape} if ndim == 1 else {})
            _refuse_another_shape(
                "the drift callable's value", velocity, shapes, last=(*shape, ndim) if ndim > 1 else None
            )
            reads["the drift callable"] = velocity
        else:
            U_current = drift.get_U_at(k)
            if _velocity_array is None:
                reads["potential_field"] = U_current
        if _velocity_array is not None:
            # the velocity at each face
            reads["drift_field"] = _velocity_array[k]
        if use_tensor_diffusion:
            reads["the volatility tensor"] = _tensor_at_step(tensor_base, k, dt, M_current, grid, shape, ndim)
            if reads_the_density(tensor_base):
                tensor_at = partial(_tensor_at_step, tensor_base, k, dt, grid=grid, shape=shape, ndim=ndim)
                diffusion_at = _DiffusionOfTheDensity(tensor_at, grid, "tensor")
                d = diffusion_at.of(reads["the volatility tensor"])
                flux_slope = diffusion_at.slope_of_the_flux(M_current, d)
                _warn_where_the_flux_falls(flux_slope, d, M_current, k * dt, grid, warned_of)
        elif is_per_axis:
            reads["volatility"] = sigma_base
        else:
            diffusion = problem.get_diffusion_coefficient_field(
                override=sigma_base, field_name="volatility", dimension=ndim
            )
            volatility_at = partial(diffusion.evaluate_at, k, _grid_axes(grid), dt=dt)
            reads["volatility"] = volatility_at(M_current)
            if measure is not None:
                diffusion_at = _DiffusionOfTheDensity(volatility_at, grid, "field")
                own_density = partial(
                    _at_its_own_density,
                    diffusion_at=diffusion_at,
                    start=M_current,
                    l1=measure.l1_norm,
                    horizon=float(problem.T),
                    level=k + 1,
                )
        if source_term is not None:
            reads["source_term"] = np.ravel(
                evaluate_solver_source(source_term, t=(k + 1) * dt, x=x_grid, dimension=grid.dimension)
            )

        def step(
            read: dict[str, Any],
            out: dict[str, float] | None,
            M_current: np.ndarray = M_current,
            U_current: np.ndarray | None = U_current,
            k: int = k,
            judge: bool = True,
            missed: list[InnerSolveFailure] | None = None,
            own_density: Callable[..., np.ndarray] | None = own_density,
            flux_slope: np.ndarray | None = flux_slope,
        ) -> np.ndarray:
            """Step k on ``read``: the tensor's explicit step, the explicit step of a callable drift with scalar
            diffusion, or the implicit step of the MFG-coupled mode (a velocity or U; any other volatility). ``judge``
            is False on a failure-path re-run, which skips the step's admissibility checks, hands no ``missed`` and solves
            directly."""
            solve = judged(k + 1) if judge and judged is not None else _solve_directly
            vel_at_k = None
            vel_slice = read.get("drift_field")
            if vel_slice is not None:
                vel_at_k = [vel_slice] if ndim == 1 else list(vel_slice)
            if use_tensor_diffusion:
                return solve_timestep_tensor_explicit(
                    M_current,
                    read.get("potential_field", U_current),
                    problem,
                    dt,
                    read["the volatility tensor"],
                    # The tensor path has no interface_velocity parameter and derives its advection from U; with a
                    # velocity handed, U is zero.
                    coefficient_the_step_reads(),
                    spacing,
                    grid,
                    ndim,
                    shape,
                    boundary_conditions,
                    k,
                    drift=read.get("the drift callable"),
                    source_term=read.get("source_term"),
                    judge=judge,
                    flux_slope=flux_slope,
                    warned_of=warned_of,
                )
            if own_density is not None:
                own_density = partial(own_density, volatility=read["volatility"], missed=missed)
            if drift.is_callable():
                # Callable drift with scalar diffusion - explicit Forward Euler, which avoids the
                # mathematically incorrect synthetic U approach
                return solve_timestep_explicit_with_drift(
                    M_current,
                    read["the drift callable"],
                    dt,
                    read["volatility"],
                    grid,
                    boundary_conditions,
                    source_term=read.get("source_term"),
                    cached_laplacian=_cached_laplacian,
                    own_density=own_density,
                    linear_solve=solve,
                )
            # MFG-coupled mode: a drift from U or a velocity, and one D per node or per axis - implicit solver
            return solve_timestep_full_nd(
                M_current,
                read.get("potential_field", U_current),
                problem,
                dt,
                read["volatility"],
                # A coefficient the handler does not read is not resolved.
                coefficient_the_step_reads(),
                spacing,
                grid,
                ndim,
                shape,
                boundary_conditions,
                advection_scheme=advection_scheme,
                source_term=read.get("source_term"),
                interface_velocity=vel_at_k,
                time=(k + 1) * dt,
                outflow=out,
                judge=judge,
                volatility_kind="tensor" if is_per_axis else None,
                own_density=own_density,
                linear_solve=solve,
            )

        missed: list[InnerSolveFailure] = []
        M_next = step(reads, step_out, missed=missed)
        M_solution[k + 1] = M_next
        if steps_out is not None:
            steps_out.append(step_out or {})

        # NaN/Inf detection after each timestep. A non-finite read that entered the step is named first; what is left is
        # a failure computed from finite reads.
        if not np.all(np.isfinite(M_next)):

            def where(name: str, i: int, k: int = k, reads: dict[str, Any] = reads) -> str:
                return f"time step {k + 1} of {Nt - 1}, from t={k * dt:g} to t={(k + 1) * dt:g}, " + _where_in_a_read(
                    reads[name], i, shape
                )

            refuse_the_first_read_that_entered(
                "FPFDMSolver",
                reads,
                # A re-run asks only whether a non-finite read reaches the result, so it skips the step's checks of
                # whether the solution is admissible.
                lambda read: step(read, None, judge=False),
                where,
            )
            nan_count = np.sum(~np.isfinite(M_next))
            raise ValueError(
                f"FP solver produced NaN/Inf at timestep {k + 1}/{Nt - 1} "
                f"({nan_count} non-finite values). "
                "Check CFL condition: dt * sigma^2 / dx^2 should be < 0.5 for explicit schemes."
            )

        if solves_for_its_density and "a falling flux" not in warned_of:
            # The density at the step's end, which with a callable drift is not the one its diffusion half read.
            read_at = np.maximum(M_next, 0.0)
            d = diffusion_at(read_at)
            slope = np.where(diffusion_at.read, diffusion_at.slope_of_the_flux(read_at, d), d)
            _warn_where_the_flux_falls(slope, d, read_at, (k + 1) * dt, grid, warned_of)

        for failure in missed:
            report_inner_failure(
                failure,
                f"FPFDMSolver: the step to t_idx={failure.t_idx} did not reach the density its volatility reads: "
                f"{failure.reason} after {failure.steps} solves, residual {failure.residual:.3e} against "
                f"{failure.tolerance:.3e} ({failure.measure}). The step needs a volatility that is finite and continuous "
                "in m, with sigma^2 m not falling as m grows (docs/user/CONVENTIONS.md § The density the HJB step reads).",
                solver="FPFDMSolver",
                steps=failure.steps,
                residual=failure.residual,
                policy=on_inner_failure,
                record=inner_failures,
                on_raise=" To keep the step, with the volatility at its last iterate, set on_inner_failure='record'.",
                on_record=" A coupled solve does not report convergence over it.",
            )

        # Round-off negatives are clipped. A step whose clip would add mass beyond round-off is refused: a failed
        # scheme's large negatives, raised to 0, would leave a density that is finite, non-negative and wrong. The test
        # is how much mass the clip would add, relative to the mass present.
        min_val = np.min(M_next)
        if min_val < 0:
            fabricated = mass_fabricated_by_clip(M_next)
            remedy = (
                "'divergence_centered' is not positivity-preserving: it oscillates at "
                "cell-Peclet > 2. Switch to 'divergence_upwind', add diffusion (sigma > 0), "
                "or refine the grid."
                if advection_scheme == "divergence_centered"
                else "A tensor volatility that is not a constant diagonal one is stepped explicitly, and the density keeps "
                "its sign only below the step's limit, of which the solver warns. Reduce dt (increase Nt). The cross terms "
                "can go negative at any dt: where a smaller step does not help, a finer grid does."
                if use_tensor_diffusion
                else "'divergence_upwind' preserves positivity only under a CFL-type "
                "restriction on dt. Reduce dt (increase Nt), refine the grid, or add "
                "diffusion (sigma > 0)."
            )
            # The gate and its threshold are the shared owner's. The clip stays inline because this loop needs `min_val`
            # for its own sub-threshold warning.
            clip_nonnegative_or_raise(
                M_next,
                context=f"FP solver: at timestep {k + 1}/{Nt - 1}, advection_scheme={advection_scheme!r}",
                remedy=remedy,
            )

            if min_val < -1e-10:
                logger.warning(
                    "FP solver: negative density clipped at timestep %d (min=%.2e, "
                    "fabricating %.2e of total mass). This may indicate discretization issues.",
                    k + 1,
                    min_val,
                    fabricated,
                )
            M_solution[k + 1] = np.maximum(M_solution[k + 1], 0)

        # Report progress to the hierarchical progress bar
        if progress_callback is not None:
            progress_callback(1)

    if outflow is not None and steps_out is not None:
        names = sorted({name for step in steps_out for name in step})
        for name in names:
            outflow[name] = np.concatenate(([0.0], np.cumsum([step.get(name, 0.0) for step in steps_out])))
    return M_solution


def _tensor_at_step(
    tensor_field: Any,
    timestep_idx: int,
    dt: float,
    M_current: np.ndarray,
    grid: Any,
    shape: tuple,
    ndim: int,
) -> Any:
    """The volatility tensor step ``timestep_idx`` reads: a callable Sigma(t, x, m) -> (d, d) evaluated at every node,
    as ``(*shape, d, d)``; an array as handed. The step checks it."""
    if not callable(tensor_field):
        return tensor_field
    t = timestep_idx * dt
    Sigma = np.zeros((*shape, ndim, ndim))
    axes = _grid_axes(grid)
    bound = _remembered(tensor_field, VOLATILITY_SLOTS, "volatility")  # one state across the steps
    for idx in np.ndindex(shape):
        x_coords = point_tuple([axes[d][idx[d]] for d in range(ndim)])
        Sigma[idx] = bound(t=t, x=x_coords, m=M_current[idx])
    return Sigma


def _where_in_a_read(read: Any, i: int, shape: tuple) -> str:
    """Where entry ``i`` (flat) of a step's read sits: the node, for a read with one value per node, else its index in
    the read's own shape (a face, an axis component, a tensor entry)."""
    size = int(np.prod(shape))
    array = np.asarray(read)
    if array.size == size:
        return f"node {tuple(int(j) for j in np.unravel_index(i, shape))}"
    if array.ndim == 0:
        return "its one value"
    return f"entry {tuple(int(j) for j in np.unravel_index(i, array.shape))} of its {array.shape}"


def _spreading_rate(A: np.ndarray, h: np.ndarray, *, walls: bool) -> np.ndarray:
    """Half the largest eigenvalue that ``-div(A grad)`` can have on a grid of spacings ``h``, for a symmetric ``A`` that is
    the same at every node: ``2 tr(a)`` with ``a_ij = A_ij / (h_i h_j)`` for a positive semidefinite one that is diagonal
    or in 2-D.

    The kernel's energy, with no flux through the walls, is the sum over the grid's cells of the energies at each cell's
    ``2^d`` corners. So no eigenvalue is larger than the largest on one cell, and a grid of two nodes an axis has that one.
    On a cell the products of the axes' alternating modes, one product for each set ``S`` of axes, are a basis, in which
    half the operator has ``2 sum_(i in S) a_ii`` on its diagonal and ``2 a_ij`` between ``S`` and the set that has ``j`` in
    place of ``i``: one matrix for each size of ``S``.

    Without ``walls`` the modes are Fourier's. One at angle ``t`` on every axis has ``(1 - cos t)^2 + d sin(t)^2`` per axis,
    at most ``d^2 / (d - 1)``, so a positive semidefinite ``a`` has at most that times ``tr(a)``, and any other no more than
    its positive part.
    """
    d, a = A.shape[-1], A / np.multiply.outer(h, h)
    # the set of the axes whose a_ii is positive: all of them, but for an indefinite A + m dA/dm
    largest = np.sum(np.maximum(np.diagonal(a, axis1=-2, axis2=-1), 0.0), axis=-1)
    if is_diagonal_tensor(A):
        return 2 * largest
    a = np.where(np.isfinite(a), a, 0.0)  # eigvalsh can raise on a NaN, which `largest` carries
    if not walls:
        positive = np.sum(np.maximum(np.linalg.eigvalsh(a), 0.0), axis=-1)
        return d**2 / (2 * (d - 1)) * np.maximum(largest, positive)
    for size in range(1, d):
        sets = [set(axes) for axes in itertools.combinations(range(d), size)]
        block = np.zeros((*a.shape[:-2], len(sets), len(sets)))
        for p, q in np.ndindex(block.shape[-2:]):
            if p == q:
                block[..., p, p] = sum(a[..., i, i] for i in sets[p])
            elif len(sets[p] - sets[q]) == 1:
                (i,), (j,) = sets[p] - sets[q], sets[q] - sets[p]
                block[..., p, q] = a[..., i, j]
        largest = np.maximum(largest, np.linalg.eigvalsh(block)[..., -1])
    return 2 * largest


def _warn_of_a_step_past_the_explicit_limit(
    tensors: list[np.ndarray],
    drift: np.ndarray,
    dt: float,
    t: float,
    grid: Any,
    shape: tuple[int, ...],
    n_steps: int,
    warned_of: set[str],
) -> None:
    """Warn, unless ``warned_of`` has it already, of a forward Euler step longer than ``1 / max(spread + outflow)``: each
    node's upwind outflow over its own control volume (`advective_outflow_rate`), and what bounds half the largest
    eigenvalue of the diffusion with the node's tensor everywhere (`_spreading_rate`). Of two ``tensors``, as ``A`` and the
    ``A + m dA/dm`` of one that reads the density, the one that spreads faster at the node counts.

    For a diagonal ``A`` the limit is sufficient, whatever varies. The rate is minus the diagonal of the step's
    operator, whose other entries are non-negative and which conserves mass, so inside the limit the density stays
    non-negative and its mass-weighted L1 norm does not grow. A perturbation of the density spreads by ``A + m dA/dm``.

    Where ``A`` has off-diagonal entries it is proved for constant coefficients. Where such a tensor, or the drift beside
    it, changes from node to node, a step inside the limit can still grow, and the limit does not make the density
    non-negative (#2413).

    A rate that is not finite is not judged: the read behind it is named where the density comes out non-finite.
    """
    if "a long step" in warned_of:
        return
    h, spans = np.asarray(grid.get_grid_spacing(), dtype=float), periodic_axis_spans(grid)
    faces, seams = [], []
    for axis, component in enumerate(_velocity_field(drift, shape)):
        v = np.moveaxis(component, axis, 0)
        faces.append(np.moveaxis(0.5 * (v[:-1] + v[1:]), 0, axis))
        seams.append(0.5 * (v[-1] + v[0]) if spans[axis] == shape[axis] else None)
    kinds = ["no_flux" if span is None else "periodic" for span in spans]
    spread = reduce(np.maximum, [_spreading_rate(A, h, walls="no_flux" in kinds) for A in tensors])
    rate = spread + advective_outflow_rate(faces, seams, list(h), kinds, shape, list(spans))
    worst = float(np.max(rate))
    if not math.isfinite(worst) or dt * worst <= 1.0 + 1e-12:
        return
    warned_of.add("a long step")
    node = tuple(int(i) for i in np.unravel_index(int(np.argmax(rate)), shape))
    warnings.warn(
        f"FPFDMSolver steps this volatility tensor by forward Euler, and dt={dt:.15g} is past the step's limit "
        f"{1.0 / worst:.15g}, first at t = {t:.6g}, at node {node}: 1 / (the rate at which the tensor spreads, 2 sum_i A_ii / h_i^2 where it is "
        f"positive semidefinite, and diagonal or in 2-D, + the drift's upwind outflow over the node's control volume, half "
        f"a spacing wide at a wall), with "
        f"A = 1/2 Sigma Sigma^T, or A + m dA/dm where that spreads faster and Sigma reads the density m. Past it the "
        f"density can oscillate from node to node with a growing amplitude, and a coupled solve can still converge. Nt >= "
        f"{math.ceil(n_steps * dt * worst)} meets it at that t and drift. A constant diagonal tensor whose drift is no callable is "
        f"stepped implicitly and has no such limit. Said once for each solver.",
        RuntimeWarning,
        skip_file_prefixes=(LIBRARY,),
    )


def solve_timestep_tensor_explicit(
    M_current: np.ndarray,
    U_current: np.ndarray | None,
    problem: Any,
    dt: float,
    tensor_field: np.ndarray | Callable,
    coupling_coefficient: float,
    spacing: tuple[float, ...],
    grid: Any,
    ndim: int,
    shape: tuple[int, ...],
    boundary_conditions: Any,
    timestep_idx: int,
    drift: np.ndarray | None = None,
    source_term: np.ndarray | None = None,
    judge: bool = True,
    flux_slope: np.ndarray | None = None,
    warned_of: set[str] | None = None,
) -> np.ndarray:
    """
    Solve one timestep with tensor diffusion using explicit Forward Euler.

    Implements: m^{k+1} = m^k + dt * (d_i d_j(D_ij m) - div(alpha * m)), D = 1/2 Sigma Sigma^T, which is div(D grad m)
    for a constant D (Ito)

    Parameters
    ----------
    M_current : np.ndarray
        Current density
    U_current : np.ndarray or None
        Current value function (for MFG coupling). None if drift is provided.
    problem : Any
        MFG problem
    dt : float
        Time step
    tensor_field : np.ndarray or callable
        The SDE volatility tensor Sigma, ``(d, d)`` or ``(*shape, d, d)``; converted here to the
        diffusion D (docs/user/CONVENTIONS.md § Volatility and diffusion)
    coupling_coefficient : float
        Drift coupling coefficient
    spacing : tuple
        Grid spacing (dx, dy, ...)
    grid : Any
        Geometry/grid object
    ndim : int
        Spatial dimension
    shape : tuple
        Grid shape
    boundary_conditions : BoundaryConditions
        Boundary condition specification
    timestep_idx : int
        Current timestep index
    drift : np.ndarray or None
        Direct drift field (for standalone FP). If provided, U_current is ignored.
    judge : bool
        False on a failure-path re-run, which asks only whether a non-finite read reaches the result: the step's
        checks of whether its solution is admissible do not run.

    flux_slope : np.ndarray, optional
        A + m dA/dm, by which a perturbation of m spreads, for a tensor A = 1/2 Sigma Sigma^T that reads the density. The
        step's limit counts it too.
    warned_of : set, optional
        What the caller was warned of already; None warns of a step past its limit.

    Returns
    -------
    np.ndarray
        Updated density at next timestep
    """
    from mfgarchon.operators.differential.diffusion import apply_diffusion

    boundary_conditions = bound_to(boundary_conditions, grid)

    # Evaluate tensor at current state
    if callable(tensor_field):
        Sigma = _tensor_at_step(tensor_field, timestep_idx, dt, M_current, grid, shape, ndim)
    elif isinstance(tensor_field, np.ndarray):
        # Array tensor: constant or spatially varying
        if tensor_field.ndim == 2:
            # Constant tensor (d, d)
            Sigma = tensor_field
        elif tensor_field.ndim == ndim + 2:
            # Spatially varying (*shape, d, d)
            Sigma = tensor_field
        else:
            raise ValueError(
                f"tensor_field array must have shape (d, d) or (*shape, d, d), "
                f"got shape {tensor_field.shape} for ndim={ndim}"
            )
    else:
        raise TypeError(f"tensor_field must be np.ndarray or callable, got {type(tensor_field)}")
    if judge:
        CoefficientField(tensor_field, None, "volatility", dimension=ndim).validate_tensor_psd(Sigma)

    # Compute the tensor diffusion term d_i d_j(D_ij m), div(D grad m) for a constant D. Sigma is the SDE volatility;
    # the diffusion operator needs the PDE diffusion tensor D = (1/2) Sigma Sigma^T (docs/user/CONVENTIONS.md §
    # Volatility and diffusion), which the one converter gives.
    D_tensor = np.asarray(diffusion_from_volatility(Sigma, kind="tensor"))
    if D_tensor.ndim > 2:
        D_tensor = shared_at_repeated_endpoints(D_tensor, periodic_axis_spans(grid), shape)
    if drift is None:
        drift = drift_from_value_function(U_current, coupling_coefficient, grid)
    if judge:
        tensors = [D_tensor] if flux_slope is None else [D_tensor, flux_slope]
        warned_of = set() if warned_of is None else warned_of
        _warn_of_a_step_past_the_explicit_limit(
            tensors, drift, dt, timestep_idx * dt, grid, shape, problem.Nt, warned_of
        )
    if D_tensor.ndim == 2:
        # a constant A: d_i d_j(A_ij m) is div(A grad m), the kernel's own form
        diffusion_term = apply_diffusion(M_current, D_tensor, list(spacing), bc=boundary_conditions, geometry=grid)
    else:
        # A per point, or read from a callable: Ito diffusion d_i d_j(A_ij m), each component's unit operator (the
        # kernel at e_i e_i^T for i = j, at e_i e_j^T + e_j e_i^T for i < j, both off-diagonal entries) acting on A_ij
        # m; an off-diagonal that is zero everywhere contributes nothing and is not passed to the kernel
        def unit_operator(i: int, j: int) -> Callable[[np.ndarray], np.ndarray]:
            e = np.zeros((ndim, ndim))
            e[i, j] = e[j, i] = 1.0
            tensor = np.broadcast_to(e, (*shape, ndim, ndim))
            return lambda u: apply_diffusion(u, tensor, list(spacing), bc=boundary_conditions, geometry=grid)

        pairs = [(i, j) for i in range(ndim) for j in range(i, ndim) if i == j or np.any(D_tensor[..., i, j])]
        diffusion_term = ito_diffusion(
            {pair: unit_operator(*pair) for pair in pairs}, {(i, j): D_tensor[..., i, j] for i, j in pairs}
        )(M_current)

    # Advection term div(alpha * m), upwind. The boundary conditions are passed, since none reads as periodic, and the
    # divergence is the conservative one, with no advective flux through a no-flux wall.
    advection_term = compute_advection_from_drift_nd(M_current, drift, grid, bc=boundary_conditions)

    # Explicit Forward Euler update
    M_next = M_current + dt * (diffusion_term - advection_term)

    # Add source term (MMS verification)
    if source_term is not None:
        M_next += dt * source_term.reshape(shape)

    return M_next


def solve_timestep_full_nd(
    M_current: np.ndarray,
    U_current: np.ndarray,
    problem: Any,
    dt: float,
    volatility: float,
    coupling_coefficient: float,
    spacing: tuple[float, ...],
    grid: Any,
    ndim: int,
    shape: tuple[int, ...],
    boundary_conditions: Any,
    advection_scheme: str = "divergence_upwind",
    source_term: np.ndarray | None = None,
    interface_velocity: np.ndarray | None = None,
    time: float | None = None,
    outflow: dict[str, float] | None = None,
    judge: bool = True,
    volatility_kind: str | None = None,
    own_density: Callable[..., np.ndarray] | None = None,
    linear_solve: LinearSolve = _solve_directly,
) -> np.ndarray:
    """
    Solve one timestep of the full nD FP equation, for the level at ``time``: the time at which a Dirichlet value is
    read. With none, a value that declares ``t`` is refused; a constant needs none.

    Assembles sparse matrix A and RHS b, then solves A*m_{k+1} = b.

    Parameters
    ----------
    M_current : np.ndarray
        Current density field. Shape: (N1, N2, ..., Nd)
    U_current : np.ndarray
        Current value function. Shape: (N1, N2, ..., Nd)
    problem : MFGProblem
        Problem definition
    dt : float
        Time step
    volatility : float or np.ndarray
        SDE volatility σ (the diffusion is D = σ²/2): one number, one per node, or with ``volatility_kind="tensor"`` a
        constant diagonal Σ, whose entry i gives the diffusion along axis i
    coupling_coefficient : float
        Coupling coefficient for drift term
    spacing : tuple[float, ...]
        Grid spacing in each dimension
    grid : TensorProductGrid
        Grid object
    ndim : int
        Spatial dimension
    shape : tuple[int, ...]
        Grid shape (N1, N2, ..., Nd)
    boundary_conditions : Any
        Boundary condition specification
    advection_scheme : str
        Advection term discretization scheme. Options:
        - "divergence_centered": Divergence form + centered fluxes
          (conservative via telescoping, oscillates for Peclet > 2)
        - "divergence_upwind": Divergence form + upwind fluxes
          (conservative via telescoping, stable, O(dx)) [DEFAULT]
    outflow : dict[str, float] | None
        When given, each DIRICHLET segment's name gains the mass that left through it over this step, negative where
        mass came in: read off the no-flux row the capped exit uses, at every Dirichlet node. Internal, as on
        `solve_fp_nd_full_system`. A volatility that reads the density is taken as the step's last solve took it, which
        at a node that no row of the step reads, a corner between two such segments, can be a pass old.
    judge : bool
        False on a failure-path re-run, which asks only whether a non-finite read reaches the result: the step's
        checks of whether its solution is admissible do not run.
    own_density : callable, optional
        `_at_its_own_density` with its keywords, for a volatility that reads the density: the step then solves for the
        density that the volatility is read at. None takes ``volatility`` as it is.
    linear_solve : callable, optional
        ``linear_solve(A, b, x0) -> x`` for each linear system of the step, a direct solve by default. This function does
        not judge what it returns.

    Returns
    -------
    np.ndarray
        Next density field. Shape: (N1, N2, ..., Nd)
    """
    # Validate the scheme name: this function can be called directly.
    _resolve_and_validate_scheme(advection_scheme)
    # Total number of unknowns
    N_total = int(np.prod(shape))

    # Flatten current state and value function
    m_flat = M_current.ravel()  # Row-major (C-order)
    u_flat = U_current.ravel()

    # Pre-allocate lists for COO format sparse matrix
    row_indices: list[int] = []
    col_indices: list[int] = []
    data_values: list[float] = []

    # A grid periodic on every axis wraps every node; which axes wrap is the grid's.
    _refuse_partial_periodic(grid, ndim)
    spans = periodic_axis_spans(grid)
    wraps_everywhere = all(span is not None for span in spans)

    # Nodes that an inclusive periodic wrap makes duplicates of another node. They get a constraint row instead of a
    # stencil row: they are not unknowns.
    repeated_rows: list[int] = []

    # Determine the BC type. An unknown one, and an object without is_uniform, are refused. A uniform 'neumann' is
    # homogeneous Neumann, which this handler takes as no-flux.
    try:
        # A FLUX wall is the no-flux row with its flux on the right-hand side (`_flux_sources`), and a ROBIN wall that
        # with its exit on the diagonal (`_robin_exits`).
        is_no_flux = boundary_conditions.is_uniform and boundary_conditions.type in (
            "no_flux",
            "neumann",
            "flux",
            "robin",
        )
        is_uniform = boundary_conditions.is_uniform
    except AttributeError:
        # An object without `is_uniform` is no BC this solver can read.
        raise TypeError(
            f"Unsupported boundary_conditions type: {type(boundary_conditions).__name__}. "
            "Expected BoundaryConditions from mfgarchon.geometry.boundary (dirichlet_bc, no_flux_bc)."
        ) from None

    def row_kind(multi_idx: tuple[int, ...]) -> tuple[str, int | None]:
        """What a node's row is: "repeated" (with the node it repeats), "dirichlet", "wall" or "interior". The one
        classification the assembly below makes, and the unit stencil's pass before it."""
        # On an endpoint-inclusive periodic grid the last node along a wrapping axis IS the first one. Assembling a
        # stencil row for it solves for one cell too many on a torus one cell too long, and the duplicated pair drifts
        # apart because their neighbourhoods differ. Constrain it to the node it repeats.
        mirror = repeated_endpoint_mirror(spans, multi_idx)
        if mirror is not None:
            return "repeated", grid.get_index(tuple(mirror))
        is_boundary = is_boundary_point(multi_idx, shape, ndim)
        if is_boundary and _is_dirichlet_at_point(boundary_conditions, multi_idx, shape, grid):
            return "dirichlet", None
        if (is_no_flux or not is_uniform) and is_boundary and not wraps_everywhere:
            return "wall", None
        return "interior", None

    multi_indices = [grid.get_multi_index(flat_idx) for flat_idx in range(N_total)]
    kinds = [row_kind(multi_idx) for multi_idx in multi_indices]
    exits = _robin_exits(boundary_conditions, grid, shape, spacing)

    def add_wall_row(
        rows: tuple[list, list, list],
        flat_idx: int,
        multi_idx: tuple[int, ...],
        step: float,
        diffusion: tuple[float, ...],
        coupling: float,
        u: np.ndarray,
        **advection: Any,
    ) -> None:
        """The no-flux handler's row at a wall node, and what a Robin wall takes out of its cell, which is a part of the
        row's diffusion."""
        _BOUNDARY_HANDLERS[advection_scheme](
            *rows, flat_idx, multi_idx, shape, ndim, step, diffusion, coupling, spacing, u, grid, **advection
        )
        if exits is not None:
            rate = float(np.asarray(diffusion) @ exits[multi_idx])
            for triplet, entry in zip(rows, (flat_idx, flat_idx, rate), strict=True):
                triplet.append(entry)

    # A volatility that varies in space is Ito diffusion, Delta(D m): the rows below are then assembled with D = 0, and
    # the handlers' unit stencil (sigma = 1, so D = 1/2, with no time derivative and no advection) is scaled by D column
    # by column (`ito_diffusion`). A row scaled by its own D_i would be D Delta m, which does not conserve mass. The
    # unit stencil is assembled at the kept rows (neither Dirichlet nor repeated) before the branch is chosen: its
    # column support is the set of nodes whose volatility the Ito branch reads, which is all the choice reads, and the
    # same rows are the Ito branch's. The scalar path assembles none, and neither does an array that does not vary over
    # every node: it does not vary over the nodes the step reads either.
    unit_rows: tuple[list[int], list[int], list[float]] = ([], [], [])
    unit_diffusion = (0.5,) * ndim
    if own_density is not None or (
        volatility_kind != "tensor"
        and isinstance(volatility, np.ndarray)
        and volatility_varies(volatility, np.arange(volatility.size))
    ):
        unit_u = np.zeros_like(u_flat)
        for flat_idx, (kind, _) in enumerate(kinds):
            multi_idx = multi_indices[flat_idx]
            if kind == "wall":
                add_wall_row(unit_rows, flat_idx, multi_idx, np.inf, unit_diffusion, 0.0, unit_u)
            elif kind == "interior":
                _INTERIOR_HANDLERS[advection_scheme](
                    *unit_rows,
                    flat_idx,
                    multi_idx,
                    shape,
                    ndim,
                    np.inf,
                    unit_diffusion,
                    0.0,
                    spacing,
                    unit_u,
                    grid,
                    boundary_conditions,
                )
        varying_sigma = own_density is not None or volatility_varies(
            volatility, np.unique(np.asarray(unit_rows[1], dtype=int))
        )
    else:
        varying_sigma = False
    zero_u = np.zeros_like(u_flat) if varying_sigma else u_flat

    one_diffusion: tuple[float, ...] | None = None  # D per axis, where it is one for every node
    if varying_sigma:
        one_diffusion = (0.0,) * ndim
    elif volatility_kind == "tensor":
        one_diffusion = tuple(float(diffusion_from_volatility(s)) for s in np.diag(volatility))
    elif not isinstance(volatility, np.ndarray):
        one_diffusion = (float(diffusion_from_volatility(volatility)),) * ndim

    def local_diffusion(multi_idx: tuple[int, ...]) -> tuple[float, ...]:
        if one_diffusion is not None:
            return one_diffusion
        return (float(diffusion_from_volatility(float(np.asarray(volatility)[multi_idx]))),) * ndim

    def add_wall_rows(
        rows: tuple[list, list, list], unit: tuple[list, list, list], flat_idx: int, multi_idx: tuple[int, ...]
    ) -> None:
        """The row of a wall node, and its unit stencil when the volatility varies. The one call the assembly below makes
        at a wall, and the capped exit's row."""
        add_wall_row(
            rows,
            flat_idx,
            multi_idx,
            dt,
            local_diffusion(multi_idx),
            coupling_coefficient,
            u_flat,
            interface_velocity=interface_velocity,
        )
        if varying_sigma and unit is not unit_rows:  # the kept rows' unit stencil is assembled once, above
            add_wall_row(unit, flat_idx, multi_idx, np.inf, unit_diffusion, 0.0, zero_u)

    def diffusion_at(multi_idx: tuple[int, ...], axis: int) -> float:
        """D along an axis at a node, for the datum of a Robin wall."""
        if own_density is not None:
            raise NotImplementedError(
                "FP-FDM: a ROBIN wall with a value g that is not 0 lets (D / beta) g in, and this volatility reads the "
                "density, so D is not known before the step is solved. With g = 0 it is an exit, which the step takes."
            )
        if varying_sigma:
            return float(diffusion_from_volatility(float(np.asarray(volatility)[multi_idx])))
        return local_diffusion(multi_idx)[axis]

    def unit_laplacian(unit: tuple[Any, Any, Any]) -> sparse.csr_matrix:
        # the unit rows hold -L/2 (D = 1/2, 1/dt = 0); Dirichlet and repeated-endpoint rows carry no diffusion
        return (-2.0 * sparse.coo_matrix((unit[2], (unit[0], unit[1])), shape=(N_total, N_total))).tocsr()

    def with_ito(matrix: sparse.csr_matrix, unit: sparse.csr_matrix | None, d_field: Any) -> sparse.csr_matrix:
        if unit is None:
            return matrix
        return (matrix - ito_diffusion({"laplacian": unit}, {"laplacian": d_field})).tocsr()

    # Build matrix by iterating over all grid points, each row by its kind (`row_kind`)
    for flat_idx, (kind, mirror_flat) in enumerate(kinds):
        multi_idx = multi_indices[flat_idx]

        if kind == "repeated":
            row_indices.extend((flat_idx, flat_idx))
            col_indices.extend((flat_idx, mirror_flat))
            data_values.extend((1.0, -1.0))
            repeated_rows.append(flat_idx)
            continue

        # The scheme's assembly function
        if kind == "dirichlet":
            # Dirichlet BC: row becomes identity (m = prescribed value)
            bc_value = _get_dirichlet_value_at_point(
                boundary_conditions, multi_idx, shape, time=time, point=_node(grid, multi_idx), geometry=grid
            )
            _add_boundary_dirichlet_entries(row_indices, col_indices, data_values, flat_idx, dt, bc_value)
        elif kind == "wall":
            # No-flux or mixed BC at boundary: scheme-specific assembly
            add_wall_rows((row_indices, col_indices, data_values), unit_rows, flat_idx, multi_idx)
        else:
            # Interior point or periodic boundary
            _INTERIOR_HANDLERS[advection_scheme](
                row_indices,
                col_indices,
                data_values,
                flat_idx,
                multi_idx,
                shape,
                ndim,
                dt,
                local_diffusion(multi_idx),
                coupling_coefficient,
                spacing,
                u_flat,
                grid,
                boundary_conditions,
                interface_velocity=interface_velocity,
            )

    # Assemble sparse matrix
    A_0 = sparse.coo_matrix((data_values, (row_indices, col_indices)), shape=(N_total, N_total)).tocsr()
    unit_kept = unit_laplacian(unit_rows) if varying_sigma else None

    # Right-hand side
    b_rhs = m_flat / dt

    # Add source term to RHS (MMS verification)
    if source_term is not None:
        b_rhs = b_rhs + source_term

    # The Dirichlet right-hand sides are written after the source: a Dirichlet row reads m = g, a constraint rather than
    # a balance, so a source added to it would hold the wall at g + dt*S. The rows come from the per-point resolver
    # above, so the values are written wherever it can answer Dirichlet: `prescribed_nodes_and_values`, which a cold
    # start asks too.
    dirichlet_nodes, dirichlet_values = prescribed_nodes_and_values(boundary_conditions, shape, grid, time)
    for idx, bc_value in zip(dirichlet_nodes, dirichlet_values, strict=True):
        b_rhs[idx] = bc_value / dt

    # The repeated-endpoint rows assembled above read `m[i] - m[mirror] = 0`. Zeroed last so a
    # source term cannot re-enter a row that carries a constraint rather than a balance.
    if repeated_rows:
        b_rhs = b_rhs.copy()
        b_rhs[repeated_rows] = 0.0

    # A prescribed flux enters by linearity, m = m0 + A^-1 b_q with m0 the step without it: one more solve on the same
    # matrix, none when every q is zero, so q = 0 is the no-flux step bit for bit. The flux's own gate refuses the step
    # where the clip would fabricate mass the flux decides, with the post-step guard's weights; otherwise a step whose
    # own clip is past the guard's threshold is the guard's, which decides the step with the flux as it decides any.
    # Upwind's matrix is an M-matrix, so an inflow's part is non-negative in exact arithmetic; the linear solve's own
    # negatives are measured on the step that holds them. The exception is a step too long for a Robin wall with
    # alpha/beta < 0, whose matrix is no M-matrix.
    flux_sources = _flux_sources(boundary_conditions, grid, shape, spacing, time, diffusion_at)
    has_flux = flux_sources is not None and bool(np.any(flux_sources))

    # A capped exit: on its segment m >= 0, J.n <= c and m (c - J.n) = 0, as an active set within the step. Every exit
    # node starts absorbing, its Dirichlet row. A node whose outflow over the step would exceed c |face| dt takes the
    # FLUX(c) row instead -- the no-flux handler's row, with -c/(dx/2) on its right-hand side -- and the step is solved
    # again, until no absorbing node exceeds its cap. A node's outflow is read off that same no-flux row: with the
    # Dirichlet row in its place, its balance is the mass the exit takes, so the cap, the switch and the outflow record
    # all read the row the scheme already owns. The rows are built at the Dirichlet nodes alone.
    capped_exits = _capped_exit_nodes(boundary_conditions, dirichlet_nodes, shape, grid, spacing)
    _refuse_a_cap_off_upwind([segment.name for segment, _ in capped_exits.values()], advection_scheme)
    walls_0 = unit_walls = None
    if dirichlet_nodes and (capped_exits or outflow is not None):
        weights = np.asarray(grid.measure_weights(), dtype=float).ravel()
        wall_rows: tuple[list, list, list] = ([], [], [])
        wall_unit: tuple[list, list, list] = ([], [], [])
        for idx in dirichlet_nodes:
            add_wall_rows(wall_rows, wall_unit, idx, tuple(int(i) for i in grid.get_multi_index(idx)))
        walls_0 = sparse.coo_matrix((wall_rows[2], (wall_rows[0], wall_rows[1])), shape=A_0.shape).tocsr()
        unit_walls = unit_laplacian(wall_unit) if varying_sigma else None
        balance = m_flat / dt + (source_term if source_term is not None else 0.0)

    def solved(d_field: Any, c: np.ndarray | None = None) -> tuple[Any, ...]:
        """The step with the diffusion Laplacian(D m + c), D = ``d_field`` in the Ito rows: the density without the flux,
        the flux's part or None, the capped nodes, and the wall rows with their balance."""
        A_matrix = with_ito(A_0, unit_kept, d_field)
        walls = None if walls_0 is None else with_ito(walls_0, unit_walls, d_field)
        b_kept, held = b_rhs, None if walls_0 is None else balance
        if c is not None:
            b_kept = b_rhs + unit_kept @ c.ravel()
            held = None if walls_0 is None else balance + unit_walls @ c.ravel()
        A_step, b_step = A_matrix, b_kept
        capped: list[int] = []
        m_next_flat = m_flux = None
        # Each pass solves the step without the flux and, with a FLUX wall, the flux's part apart, as the flux's gate below
        # reads them: one solve a pass, two with a FLUX wall, and the last pass's are the step's.
        while capped_exits:
            A_step, b_step = _with_capped_rows(A_matrix, b_kept, walls, held, capped, capped_exits)
            m_next_flat = linear_solve(A_step, b_step, m_flat)
            m_flux = linear_solve(A_step, flux_sources, np.zeros(N_total)) if has_flux else None
            m_full = m_next_flat + m_flux if has_flux else m_next_flat
            through = (held - walls @ m_full) * weights  # mass per unit time through each Dirichlet node's walls
            # The switch is part of the step. Its outflow at a capped node reads that node's wall row (sigma, U or the face
            # velocities), m and the balance with the source, and `> cap` would read a NaN there as under the cap, keeping
            # the Dirichlet row with the step finite. Such a node's entry of the result takes the NaN, so the step's failure
            # path names the read it came from, as it names any read that enters the result.
            unread_caps = [i for i in capped_exits if not np.isfinite(through[i])]
            if unread_caps:
                m_next_flat = np.array(m_next_flat, dtype=float, copy=True)
                m_next_flat[unread_caps] = np.nan
                break
            over = [
                i
                for i, (segment, half) in capped_exits.items()
                if i not in capped and through[i] > segment.flux_capacity * weights[i] / half
            ]
            if not over:
                break
            capped.extend(over)

        if m_next_flat is None:
            m_next_flat = linear_solve(A_step, b_step, m_flat)
        if has_flux and m_flux is None:
            m_flux = linear_solve(A_step, flux_sources, np.zeros(N_total))
        return m_next_flat, m_flux, capped, walls, held

    if own_density is None:
        step = solved(diffusion_from_volatility(np.asarray(volatility), kind="field") if varying_sigma else None)
    else:
        step = ()

        def linear_step(e: np.ndarray, c: np.ndarray) -> np.ndarray:
            nonlocal step
            step = solved(e, c)
            return step[0] if step[1] is None else step[0] + step[1]

        # A capped exit's wall row decides its switch. Another Dirichlet node's serves the outflow record alone.
        rows_read = unit_kept
        if capped_exits:
            row, column, value = map(np.asarray, wall_unit)
            cap = np.isin(row, list(capped_exits))
            rows_read = unit_kept + unit_laplacian((row[cap], column[cap], value[cap]))
        own_density(linear_step, rows_read)
    m_next_flat, m_flux, capped, walls, balance = step

    if has_flux and not judge:
        m_next_flat = m_next_flat + m_flux
    elif has_flux:
        m_next_flat = refuse_what_a_flux_takes_negative(
            m_next_flat,
            m_flux,
            context="FP-FDM",
            time=time,
            unit="node",
            locate=lambda i: f"node {tuple(int(j) for j in grid.get_multi_index(i))}",
            remedy=(
                "Lower |q|, or end the outflow before the mass runs out."
                if advection_scheme == "divergence_upwind"
                else "'divergence_centered' is not monotone, so the flux's part of the step can be negative away from "
                "the wall: for an inflow, use advection_scheme='divergence_upwind', whose step is monotone; for an "
                "outflow, lower |q| or end it before the mass runs out."
            ),
            # the guard reads the step on these weights, and at this step's q = 0 the step is m0, whose clip is past the
            # gate here; q = 0 on every step is another run, whose state the flux never touched
            remedy_past_gate=(
                "A q on this step with which the flux takes no node negative past the threshold hands the step to "
                "FP-FDM's guard, which refuses it unless the step with the flux passes the gate; at q = 0 on this step "
                "it does not. The state this step starts from holds what the flux did on the earlier steps."
            ),
        )

    if walls is not None:
        if capped and judge:
            _refuse_a_capped_node_negative(m_next_flat, capped, capped_exits, weights, grid, time)
        if outflow is not None:
            through = (balance - walls @ m_next_flat) * weights
            for idx in dirichlet_nodes:
                multi_idx = tuple(int(i) for i in grid.get_multi_index(idx))
                name = _segment_at_node(boundary_conditions, multi_idx, shape, grid).name
                outflow[name] = outflow.get(name, 0.0) + float(through[idx]) * dt

    # Reshape back to multi-dimensional array
    m_next = m_next_flat.reshape(shape)

    return m_next
