"""
Visibility queries for meshfree methods in domains with obstacles.

Provides line-of-sight checking between points using signed distance functions (SDF).
Primary use case: filtering GFDM stencil neighbors to prevent "cross-wall" stencils
in narrow channels between obstacles.

The SDF is read along the line segment between two points. If it falls inside an obstacle (SDF < 0), the line of sight is
blocked. Between two samples a distance is at least half their sum less half the gap, so where that bound leaves room for an
obstacle the gap is halved and read again.

SDF Convention (consistent with mfgarchon.geometry.implicit):
    phi(x) < 0  =>  x inside obstacle (blocked)
    phi(x) = 0  =>  x on obstacle boundary
    phi(x) > 0  =>  x outside obstacle (clear)

Note: The obstacle_sdf here should be the SDF of the *obstacle region* (e.g., a
UnionDomain of pillars), NOT the full computational domain. For a DifferenceDomain
(rectangle minus pillars), pass the SDF of the pillars union.

Example:
    >>> from mfgarchon.geometry.implicit import Hypersphere, UnionDomain
    >>> pillars = UnionDomain([
    ...     Hypersphere(center=[6.0, 3.5], radius=1.3),
    ...     Hypersphere(center=[6.0, 6.5], radius=1.3),
    ... ])
    >>> from mfgarchon.geometry.visibility import filter_visible_neighbors
    >>> mask = filter_visible_neighbors(
    ...     center=np.array([5.0, 5.0]),
    ...     candidates=candidate_points,
    ...     obstacle_sdf=pillars.signed_distance,
    ... )
    >>> visible_candidates = candidate_points[mask]
"""

from __future__ import annotations

from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np

from mfgarchon.types.callable_protocols import read_region

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

#: How often the gap between two of the first samples is halved where an obstacle may lie in it. With the default ten
#: samples the last gap is 1/1408 of the segment.
_HALVINGS = 7


def segments_clear(
    p1: NDArray[np.float64],
    p2: NDArray[np.float64],
    obstacle_sdf: Callable[..., NDArray[np.float64]],
    n_samples: int = 10,
    margin: float = 0.0,
) -> NDArray[np.bool_]:
    """Check whether line segments between point pairs avoid obstacles.

    For each pair (p1[i], p2[i]), reads the obstacle SDF at n_samples points along the segment, and then between two of them
    wherever a distance with their values can reach the obstacle there. A crossing that is not seen is shorter than
    1/2^7 of the gap between the first samples.

    Args:
        p1: Start points, shape (N, d) or (d,) for a single point.
        p2: End points, shape (N, d) or (M, d). If p1 is (d,) and p2 is (M, d),
            broadcasts p1 to all segments (1-to-many check).
        obstacle_sdf: Callable reading ``x``, a coordinate tuple, to SDF values.
            Negative values = inside obstacle. Outside it is the distance to the obstacle, or less: a function that
            grows faster, as |x|^2 - r^2 does, can hide an obstacle thinner than the gap between the first samples.
        n_samples: Number of interior samples that every segment is read at, excluding its endpoints, which are
            assumed to be valid collocation points.
        margin: Safety margin. A segment is blocked if any of these samples has
            SDF <= margin. Use margin > 0 for conservative filtering
            (keep stencils away from obstacle surfaces). Between them, an end that is closer than the margin lowers it
            to its own distance.

    Returns:
        Boolean array of shape (N,) or (M,). True = segment is clear (no
        obstacle intersection), False = blocked.

    Raises:
        ValueError: ``n_samples`` is no integer, or less than 1, which samples nothing and finds every segment clear.

    Complexity:
        O(N * n_samples * d) for the first samples, in time and memory, and up to 2^7 times that for a segment whose first
        samples do not show it to be clear: one close to an obstacle, and any one where the function is far below the distance.
    """
    if not (isinstance(n_samples, Integral) and n_samples >= 1):
        raise ValueError(
            f"An obstacle is looked for at {n_samples!r} samples of each line of sight, and their number, visibility_samples "
            "of a GFDM stencil, is an integer of at least 1."
        )
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)

    # Handle broadcasting: single p1 with multiple p2
    if p1.ndim == 1:
        p1 = p1[np.newaxis, :]  # (1, d)
    if p2.ndim == 1:
        p2 = p2[np.newaxis, :]

    p1, p2 = np.broadcast_arrays(p1, p2)

    def distance(segment: NDArray[np.int_], t: NDArray[np.float64]) -> NDArray[np.float64]:
        points = p1[segment] * (1.0 - t)[:, np.newaxis] + p2[segment] * t[:, np.newaxis]
        return np.asarray(read_region(obstacle_sdf, points, role="obstacle_sdf", moving=True), dtype=float).reshape(-1)

    t = np.linspace(0.0, 1.0, n_samples + 2)
    everyone = np.arange(len(p1))
    phi = distance(np.repeat(everyone, len(t)), np.tile(t, len(p1))).reshape(len(p1), len(t))
    # The ends are judged by no sample of their own: a node may lie on the obstacle's surface
    clear = np.all(phi[:, 1:-1] > margin, axis=1)
    level = np.minimum(margin, np.minimum(phi[:, 0], phi[:, -1]))

    # The gaps, one per row: whose they are, where they begin, and the distance at their two ends
    segment, start = np.repeat(everyone, len(t) - 1), np.tile(t[:-1], len(p1))
    left, right = phi[:, :-1].ravel(), phi[:, 1:].ravel()
    length, gap = np.linalg.norm(p2 - p1, axis=1), 1.0 / (n_samples + 1)
    for _ in range(_HALVINGS):
        # A distance changes by at most the way gone, so between the ends it is at least (left + right - way) / 2
        open_ = clear[segment] & ~(left + right - gap * length[segment] > 2.0 * level[segment])
        segment, start, left, right = segment[open_], start[open_], left[open_], right[open_]
        if not len(segment):
            break
        gap /= 2.0
        middle = distance(segment, start + gap)
        clear[segment[~(middle > level[segment])]] = False
        segment = np.concatenate([segment, segment])
        start = np.concatenate([start, start + gap])
        left, right = np.concatenate([left, middle]), np.concatenate([middle, right])
    return clear


def filter_visible_neighbors(
    center: NDArray[np.float64],
    candidates: NDArray[np.float64],
    obstacle_sdf: Callable[..., NDArray[np.float64]],
    n_samples: int = 10,
    margin: float = 0.0,
) -> NDArray[np.bool_]:
    """Filter candidate neighbors by line-of-sight visibility from a center point.

    Returns a boolean mask indicating which candidates are visible (not occluded
    by obstacles) from the center point.

    This is the primary API for GFDM stencil filtering. Typical usage:

        neighbors = tree.query_ball_point(center, delta)
        mask = filter_visible_neighbors(center, points[neighbors], obstacle_sdf)
        visible_neighbors = neighbors[mask]

    Args:
        center: Reference point, shape (d,).
        candidates: Candidate neighbor points, shape (M, d).
        obstacle_sdf: SDF of the obstacle region. See module docstring for convention.
        n_samples, margin: As `segments_clear` reads them.

    Returns:
        Boolean mask of shape (M,). True = visible (line of sight clear).
    """
    if candidates.ndim == 1:
        candidates = candidates[np.newaxis, :]

    if len(candidates) == 0:
        return np.array([], dtype=bool)

    return segments_clear(center, candidates, obstacle_sdf, n_samples, margin)
