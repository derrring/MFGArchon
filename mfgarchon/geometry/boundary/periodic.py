"""
Periodic boundary condition utilities (Issue #711).

This module provides utilities for periodic axes, parallel to enforcement.py, which
handles DIRICHLET/NEUMANN/ROBIN. A periodic axis is the domain's, not a boundary
condition: the geometry declares it (`periodic_axes`, #3125).

Architecture:
    BCType.DIRICHLET/NEUMANN/ROBIN → enforcement.py (value-based)
    a periodic axis                → periodic.py (topology-based)

The key difference is that a periodic axis works at the TOPOLOGY level
(index wrapping, ghost point augmentation) rather than computing
ghost cell VALUES like a boundary condition.

Functions:
    wrap_positions: Wrap particle positions to fundamental domain
    wrap_displacement: Wrap a displacement vector to the minimum image
    create_periodic_ghost_points: Augment point cloud for KD-tree search

Reference:
    - Issue #711: Periodic BC support for GFDM
    - geometry/protocols/topology.py: SupportsPeriodic protocol

Created: 2026-01-29 (Issue #711 refactor)
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.geometry.boundary.types import PeriodicGridConvention, repeated_endpoint_count

if TYPE_CHECKING:
    from numpy.typing import NDArray


def wrap_positions(
    positions: NDArray[np.floating],
    bounds: list[tuple[float, float]] | NDArray[np.floating],
    periodic_dims: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    """
    Wrap positions around domain boundaries (periodic BC, n-D).

    For periodic dimension i with period L_i = xmax_i - xmin_i:
        x_wrapped = xmin + (x - xmin) mod L

    through `wrap_axis`, which takes a result rounding left at or past xmax to the largest value below it.

    Args:
        positions: Particle positions, shape (N, d) or (d,) for single point
        bounds: Domain bounds as [(xmin, xmax), (ymin, ymax), ...] or (d, 2) array
        periodic_dims: Dimensions to wrap. If None, all dimensions are wrapped.

    Returns:
        Wrapped positions in [xmin, xmax), same shape as input

    Examples:
        >>> positions = np.array([[1.5, 0.5], [-0.3, 0.5]])
        >>> bounds = [(0, 1), (0, 1)]
        >>> wrapped = wrap_positions(positions, bounds)
        >>> # (1.5, 0.5) -> (0.5, 0.5), (-0.3, 0.5) -> (0.7, 0.5)

        >>> # Cylinder: periodic in x only
        >>> wrapped = wrap_positions(positions, bounds, periodic_dims=(0,))

    Note:
        This is the canonical utility for particle position wrapping.
        Used by MeshfreeApplicator._apply_periodic_bc() and others.
    """
    # A (d,) point comes back as (d,), and a (1, d) array as (1, d): the shape the input had, not the row count (#2691).
    was_1d = np.ndim(positions) == 1
    positions = np.atleast_2d(positions)
    result = positions.copy()

    bounds = np.asarray(bounds)
    if bounds.ndim == 1:
        bounds = bounds.reshape(1, 2)

    ndim = result.shape[1]
    if bounds.shape[0] != ndim:
        raise ValueError(f"Bounds dimension {bounds.shape[0]} != positions dimension {ndim}")

    # Default: all dimensions periodic
    if periodic_dims is None:
        periodic_dims = tuple(range(ndim))

    for d in periodic_dims:
        xmin, xmax = bounds[d, 0], bounds[d, 1]
        Lx = xmax - xmin
        if Lx > 1e-14:
            result[:, d] = wrap_axis(result[:, d], xmin, xmax, dtype=result.dtype if result.dtype.kind == "f" else None)

    if was_1d:
        return result[0]
    return result


def wrap_axis(x: Any, lo: float, hi: float, xp: Any = np, dtype: Any = None) -> Any:
    """
    One axis of the wrap: positions taken into [lo, hi) modulo L = hi - lo, on any array namespace with ``%``,
    ``where``, ``abs``, ``asarray``, ``nextafter`` and ``finfo`` (NumPy, or torch through a backend's
    ``array_module``). It is the one wrap `wrap_positions` and the 1-D GPU helper both read (#2830).

    lo + ((x - lo) % L) leaves [lo, hi) by rounding: it reaches hi when L = fl(hi - lo) rounds above the span, or when
    the remainder of a position just below lo rounds up to L; and it lands below lo where the remainder comes back
    negative, as torch's float32 remainder does on MPS. A result at or past hi is taken to the largest value below hi,
    and one below lo to lo, in its dtype: the nearest points of the half-open interval to the result computed, either
    a move of rounding size on the circle. On a box that is one point in the dtype, every position goes to that point.
    The move is bounded by a refusal, as the fold's is (`corner.fold_axis`): one larger than the wrap's own rounding,
    4 eps (|x - lo| + |lo| + L), raises; the |x - lo| term is the remainder's, which rounds at that scale on MPS.

    ``dtype``, when given, is the dtype the result is returned in: a wider one is computed in (`corner.position._widened`),
    and a narrower one is rounded to afterwards, as by an owner that computes a float32 array in float64 and rounds once
    (C6-3); the half-open mapping runs again after that rounding, under a refusal at one spacing of ``dtype`` at a wall
    (`corner.position._within_a_spacing`).
    """
    from mfgarchon.geometry.boundary.corner.position import _widened

    x = _widened(xp.asarray(x), dtype, xp)
    span = hi - lo
    wrapped = lo + ((x - lo) % span)
    inside = _into_half_open(wrapped, lo, hi, xp)
    moved = xp.abs(wrapped - inside)
    if bool((moved > 0).any()):
        rounding = 4 * float(xp.finfo(wrapped.dtype).eps) * (xp.abs(x - lo) + abs(lo) + span)
        if bool((moved > rounding).any()):
            raise RuntimeError(
                f"wrap_axis: internal error -- the wrap left a position outside [{lo}, {hi}) by "
                f"{float(moved.max())}, more than its own rounding (#2830)."
            )
    if dtype is not None and inside.dtype != dtype:
        from mfgarchon.geometry.boundary.corner.position import _within_a_spacing

        narrowed = xp.asarray(inside, dtype=dtype)
        inside = _into_half_open(narrowed, lo, hi, xp)
        _within_a_spacing(
            narrowed,
            inside,
            xp.asarray(lo, dtype=dtype, device=narrowed.device),
            xp.asarray(hi, dtype=dtype, device=narrowed.device),
            xp,
            "wrap_axis",
        )
    return inside


def _into_half_open(values: Any, lo: float, hi: float, xp: Any) -> Any:
    """``values`` taken into [lo, hi) as their dtype holds the bounds: at or past hi to the largest value below hi, below
    lo to lo; where the dtype holds lo and hi as one value, to it."""
    low = xp.asarray(lo, dtype=values.dtype, device=values.device)
    high = xp.asarray(hi, dtype=values.dtype, device=values.device)
    values = xp.where(
        values >= high, xp.nextafter(high, xp.asarray(-xp.inf, dtype=values.dtype, device=values.device)), values
    )
    # after the upper side, so that on a box that is one point in the dtype, where the value below hi is below lo, every
    # value goes to lo
    return xp.where(values < low, low, values)


# How far L/h may sit from N - 1 or N. The two layouts differ by exactly 1 in L/h, at every N, so the tolerance is a
# fixed fraction of that one step rather than a relative one, which would shrink the gap as 1/N.
_LAYOUT_TOLERANCE = 1e-6


def periodic_layout(axis: int, period: float, n: int, spacing: float) -> PeriodicGridConvention:
    """Where the last node of a periodic axis sits, decided from its period, node count and spacing (#3125, #2910).

    ``period`` is the axis's L, the span of the domain's bounds (``periodic_axes``). ``n`` nodes at ``spacing`` h
    either reach L, so the last node is the first's twin (``ENDPOINT_INCLUSIVE``, L/h = n - 1), or stop one cell short
    of it (``ENDPOINT_EXCLUSIVE``, L/h = n). Anything else is refused: it is a different grid, or an array that
    already holds ghost nodes, and no reading of it is the caller's. The one decider; the grid measures its own axes
    through it.
    """
    ratio = period / spacing if spacing > 0 and np.isfinite(spacing) else float("nan")
    if abs(ratio - (n - 1)) <= _LAYOUT_TOLERANCE:
        return PeriodicGridConvention.ENDPOINT_INCLUSIVE
    if abs(ratio - n) <= _LAYOUT_TOLERANCE:
        return PeriodicGridConvention.ENDPOINT_EXCLUSIVE
    raise ValueError(
        f"Axis {axis} is periodic with period L = {period!r}, and its {n} nodes at spacing h = {spacing!r} give "
        f"L/h = {ratio!r}: neither {n - 1} (the last node the first's twin) nor {n} (the last node one cell short of "
        "the period). Hand over the period of the grid this array lives on, periodic_axes(geometry), and the array "
        "without ghost nodes."
    )


def periodic_spans(
    periods: dict[int, float], shape: tuple[int, ...] | list[int], spacing: tuple[float, ...] | list[float]
) -> tuple[int | None, ...]:
    """How many distinct nodes each axis wraps over, or None for an axis that does not wrap (#2910, #3125).

    An axis in ``periods`` spans ``n - 1`` distinct nodes when its last node is the first's twin and ``n`` when it is
    not, as `periodic_layout` decides from the axis's period, node count ``n`` and spacing.
    """
    return tuple(
        None
        if axis not in periods
        else n - repeated_endpoint_count(periodic_layout(axis, periods[axis], n, spacing[axis]))
        for axis, n in enumerate(shape)
    )


def repeated_endpoint_mirror(spans: tuple[int | None, ...], multi_idx: tuple[int, ...]) -> tuple[int, ...] | None:
    """The node ``multi_idx`` repeats under an inclusive wrap, or ``None`` if it repeats none (#1822, #3125).

    ``spans`` are the axes' periodic spans (`periodic_spans`). On an inclusive periodic axis the last node is not an
    unknown: it is node 0 under another index. An assembly that gives it a stencil row of its own is solving for one
    cell too many, and the duplicated pair then drifts apart because their neighbourhoods differ.
    """
    mirrored = list(multi_idx)
    duplicated = False
    for axis, span in enumerate(spans):
        if span is not None and multi_idx[axis] >= span:
            mirrored[axis] = multi_idx[axis] - span
            duplicated = True
    return tuple(mirrored) if duplicated else None


def shared_at_repeated_endpoints(
    values: NDArray, spans: tuple[int | None, ...], shape: tuple[int, ...]
) -> NDArray[np.floating]:
    """``values`` on the grid (grid axes leading), each repeated endpoint of an inclusive periodic axis given the value
    at the node it repeats (#1822, #2841).

    ``spans`` are the grid's periodic spans (`periodic_axis_spans`, #3125). The node is the same point, so it has one
    value: the first node's is read, and written to both. Where no axis repeats an endpoint ``values`` is returned as
    is.
    """
    if not any(span is not None and span < n for span, n in zip(spans, shape, strict=True)):
        return values
    if np.shape(values)[: len(shape)] != tuple(shape):
        raise ValueError(f"an array of shape {np.shape(values)} does not lead with the grid's shape {tuple(shape)}")
    nodes = (np.arange(n) if span is None else np.arange(n) % span for span, n in zip(spans, shape, strict=True))
    return np.asarray(values, dtype=float)[np.ix_(*nodes)]


def wrap_displacement(
    delta: NDArray[np.floating],
    periods: dict[int, float],
) -> NDArray[np.floating]:
    """
    Wrap a displacement vector to the minimum image, for periodic dimensions only.

    For periodic dimension i with period L_i:
        delta_wrapped[i] = delta[i] - L_i * round(delta[i] / L_i)

    which maps the displacement into [-L_i/2, L_i/2] -- the shortest way round the torus.

    Takes `periods` rather than a geometry, because that dict is exactly what the
    :class:`~mfgarchon.geometry.protocols.topology.SupportsPeriodic` protocol promises
    (``get_periods()``). Consumers can therefore work with ANY geometry satisfying the protocol.
    The previous arrangement -- an identical loop living as ``Hyperrectangle.wrap_displacement`` --
    tied the one caller to the one class that happened to implement it, and `TensorProductGrid`
    satisfies the protocol without it, so a periodic grid passed the `isinstance` guard and then
    raised `AttributeError` (Issue #1841).

    Args:
        delta: Displacement vectors, shape (N, d) or (d,) for a single vector
        periods: Dimension index -> period length, for periodic dimensions only. An empty
            dict means nothing is periodic and the input is returned unchanged.

    Returns:
        Wrapped displacement, same shape as the input.

    Example:
        >>> import numpy as np
        >>> wrap_displacement(np.array([0.9]), {0: 1.0})   # shorter to go backwards
        array([-0.1])
    """
    if delta.ndim > 2:
        # `wrapped[:, dim_idx]` below indexes axis 1, which is the coordinate axis only for
        # rank 1 and 2. Silently wrapping one slab of a rank-3 stack returns a correctly
        # SHAPED array of wrong distances -- the failure mode this function was made the
        # single owner to prevent -- so refuse instead of guessing (Issue #1853).
        raise ValueError(
            f"wrap_displacement expects shape (N, d) or (d,), got ndim={delta.ndim} "
            f"with shape {delta.shape}. Reshape to (N, d) and restore the leading axes afterwards."
        )

    if not periods:
        return delta

    single_vector = delta.ndim == 1
    if single_vector:
        delta = delta.reshape(1, -1)

    # float, not delta.dtype: an integer displacement array would truncate the wrapped value on
    # write-back, so two points half a non-integral period apart report distance 0 (Issue #1853).
    wrapped = np.asarray(delta, dtype=float)
    wrapped = wrapped.copy() if wrapped is delta else wrapped
    for dim_idx, length in periods.items():
        wrapped[:, dim_idx] = wrapped[:, dim_idx] - length * np.round(wrapped[:, dim_idx] / length)

    return wrapped[0] if single_vector else wrapped


def periodic_distance(
    points1: NDArray[np.floating],
    points2: NDArray[np.floating],
    periods: dict[int, float],
) -> NDArray[np.floating]:
    """
    Euclidean distance with periodic axes reduced to the minimum image.

    Single owner of the *distance* form, as :func:`wrap_displacement` is of the displacement
    form. Both ``Hyperrectangle`` and ``TensorProductGrid`` delegate here; keeping a copy of
    this body in each class is what let one rule become three in the first place (Issue #1853).

    Args:
        points1: Shape (N, d) or (d,).
        points2: Same shape as points1, or broadcastable to it.
        periods: Dimension index -> period length, for periodic dimensions only. Empty means
            nothing is periodic and the plain Euclidean distance is returned.

    Returns:
        Distances of shape (N,), or a scalar when ``points1`` is a single (d,) vector.
    """
    diff = np.asarray(points1, dtype=float) - np.asarray(points2, dtype=float)

    # Keyed on points1, not on diff: a (d,) query against a (1, d) reference broadcasts to a
    # rank-2 diff, and the documented contract is that a single query point returns a scalar.
    single_point = np.ndim(points1) == 1
    if diff.ndim == 1:
        diff = diff.reshape(1, -1)

    distances = np.linalg.norm(wrap_displacement(diff, periods), axis=1)
    return distances[0] if single_point and distances.shape == (1,) else distances


def create_periodic_ghost_points(
    points: NDArray[np.floating],
    bounds: list[tuple[float, float]] | NDArray[np.floating],
    periodic_dims: tuple[int, ...] | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.int64]]:
    """
    Create augmented point cloud with ghost copies for periodic neighbor search.

    For meshfree methods (GFDM, RBF) on periodic domains, KD-tree neighbor
    search requires ghost points near domain boundaries to find periodic
    neighbors correctly.

    For d-dimensional domain with |P| periodic dimensions, creates 3^|P|
    copies of the point cloud shifted by +/- L in each periodic direction.

    Args:
        points: Original points, shape (n_points, dimension)
        bounds: Domain bounds as [(xmin, xmax), ...] or (d, 2) array
        periodic_dims: Dimensions with periodic topology. If None, all dims periodic.

    Returns:
        Tuple of (augmented_points, original_indices):
            - augmented_points: Shape (n_augmented, dimension)
            - original_indices: Maps augmented index -> original point index

    Examples:
        >>> # 2D torus - creates 9 copies (3^2)
        >>> points = np.random.rand(100, 2)
        >>> bounds = [(0, 1), (0, 1)]
        >>> aug_pts, orig_idx = create_periodic_ghost_points(points, bounds)
        >>> # aug_pts.shape == (900, 2), orig_idx.shape == (900,)

        >>> # Cylinder - periodic in x only (3 copies)
        >>> aug_pts, orig_idx = create_periodic_ghost_points(
        ...     points, bounds, periodic_dims=(0,)
        ... )
        >>> # aug_pts.shape == (300, 2)

    Note:
        Issue #711: Canonical utility for periodic meshfree methods.
        Used by TaylorOperator for GFDM on periodic domains.
    """
    points = np.atleast_2d(points)
    n_points, ndim = points.shape

    bounds = np.asarray(bounds)
    if bounds.ndim == 1:
        bounds = bounds.reshape(1, 2)

    # Default: all dimensions periodic
    if periodic_dims is None:
        periodic_dims = tuple(range(ndim))

    if not periodic_dims:
        # No periodicity
        return points, np.arange(n_points, dtype=np.int64)

    # Generate shift combinations for periodic dimensions
    shift_options = []
    for d in range(ndim):
        if d in periodic_dims:
            shift_options.append([-1, 0, 1])
        else:
            shift_options.append([0])

    shifts = list(itertools.product(*shift_options))

    # Period lengths
    period_lengths = np.array([bounds[d, 1] - bounds[d, 0] for d in range(ndim)])

    augmented_list = []
    index_list = []

    for shift in shifts:
        shift_vec = np.array(shift) * period_lengths
        shifted_points = points + shift_vec
        augmented_list.append(shifted_points)
        index_list.append(np.arange(n_points, dtype=np.int64))

    return np.vstack(augmented_list), np.concatenate(index_list)


def create_reflection_ghost_points(
    points: NDArray[np.floating],
    bounds: list[tuple[float, float]] | NDArray[np.floating],
    margin: float,
    reflect_dims: tuple[int, ...] | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.int64]]:
    """
    Create augmented point cloud with reflected ghost copies for boundary KDE.

    For KDE at domain boundaries, the kernel extends into "empty" space outside
    the domain, causing ~50% density underestimation. Reflecting particles about
    boundaries fixes this bias for no-flux/Neumann BC (Issue #709).

    Unlike periodic ghost points which create 3^|P| copies, reflection only
    creates copies for particles within `margin` of each boundary face.

    Args:
        points: Original points, shape (n_points, dimension)
        bounds: Domain bounds as [(xmin, xmax), ...] or (d, 2) array
        margin: Distance from boundary to include particles for reflection.
            Typically 3*bandwidth for KDE.
        reflect_dims: Dimensions with reflecting boundaries. If None, all dims.

    Returns:
        Tuple of (augmented_points, original_indices):
            - augmented_points: Shape (n_augmented, dimension)
            - original_indices: Maps augmented index -> original point index

    Examples:
        >>> # 2D domain with reflecting boundaries
        >>> points = np.random.rand(100, 2)
        >>> bounds = [(0, 1), (0, 1)]
        >>> aug_pts, orig_idx = create_reflection_ghost_points(
        ...     points, bounds, margin=0.1
        ... )
        >>> # Only particles near boundaries are reflected

    Note:
        Issue #709: Boundary KDE correction for particle methods.
        For periodic BC, use create_periodic_ghost_points() instead.
    """
    points = np.atleast_2d(points)
    n_points, ndim = points.shape

    bounds = np.asarray(bounds)
    if bounds.ndim == 1:
        bounds = bounds.reshape(1, 2)

    # Default: all dimensions have reflecting boundaries
    if reflect_dims is None:
        reflect_dims = tuple(range(ndim))

    if not reflect_dims:
        # No reflection needed
        return points, np.arange(n_points, dtype=np.int64)

    augmented_list = [points]
    index_list = [np.arange(n_points, dtype=np.int64)]

    for d in reflect_dims:
        xmin, xmax = bounds[d, 0], bounds[d, 1]

        # Find particles near left boundary (within margin of xmin)
        near_left_mask = points[:, d] < xmin + margin
        if np.any(near_left_mask):
            pts_near_left = points[near_left_mask].copy()
            # Reflect about xmin: x_reflected = 2*xmin - x
            pts_near_left[:, d] = 2 * xmin - pts_near_left[:, d]
            augmented_list.append(pts_near_left)
            index_list.append(np.where(near_left_mask)[0].astype(np.int64))

        # Find particles near right boundary (within margin of xmax)
        near_right_mask = points[:, d] > xmax - margin
        if np.any(near_right_mask):
            pts_near_right = points[near_right_mask].copy()
            # Reflect about xmax: x_reflected = 2*xmax - x
            pts_near_right[:, d] = 2 * xmax - pts_near_right[:, d]
            augmented_list.append(pts_near_right)
            index_list.append(np.where(near_right_mask)[0].astype(np.int64))

    return np.vstack(augmented_list), np.concatenate(index_list)


__all__ = [
    "periodic_layout",
    "periodic_spans",
    "repeated_endpoint_mirror",
    "shared_at_repeated_endpoints",
    "wrap_positions",
    "wrap_axis",
    "wrap_displacement",
    "create_periodic_ghost_points",
    "create_reflection_ghost_points",
]
