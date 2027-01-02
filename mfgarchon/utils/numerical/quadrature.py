"""The measure on a node set. One owner, depending on nothing but numpy.

It lives here and not on the grid because both directions read it and only one of them can own an import:
``geometry.collocation`` imports ``utils.numerical``, so ``utils.numerical`` cannot import ``geometry``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = [
    "beyond_the_allowance",
    "cell_edges_1d",
    "integrate_on_weights",
    "quadrature_weights_1d",
    "quadrature_weights_nd",
    "trailing_axes",
]


def beyond_the_allowance(beyond: Any, wall: float, half_gap: float) -> Any:
    """Whether a coordinate ``beyond`` a wall by that much counts as outside it, and not as on it. On it is at most 1e-3
    of ``2 * half_gap``, the gap between the wall's node and its neighbour, or the single-precision rounding of the
    wall if that is larger, and less than half the gap."""
    return (beyond > max(2e-3 * half_gap, np.spacing(np.float32(abs(wall))) / 2)) | (beyond >= half_gap)


def quadrature_weights_1d(
    coordinates: NDArray, bounds: tuple[float, float] | None = None, periodic: bool = False
) -> NDArray:
    """The part of the domain each node owns along one axis: its control volume.

        w[0] = (x[1] - x[0]) / 2 ;  w[i] = (x[i+1] - x[i-1]) / 2 ;  w[-1] = (x[-1] - x[-2]) / 2

    ``bounds`` is the axis's ``(low, high)``. Each end node also owns the strip between it and its wall, so the
    weights sum to ``high - low``. On a ``periodic`` axis the two end nodes share the gap across the seam instead.
    Without ``bounds`` the domain is the nodes' own span, for a caller that knows no other.

    So an end node ON the wall owns half a cell, as in the trapezoid rule and as on ``TensorProductGrid``'s default
    axes; a cell-centred one owns a full cell, and so does each end of a periodic axis that leaves out its last node.
    A node past the wall is refused, unless it is past by no more than `beyond_the_allowance`: that is a
    rounded node on the wall, and its weight gives up the overhang, so the sum still holds.

    ``sum(f) * dx`` is a different functional: with nodes on the walls it gives each end node a full cell reaching
    outside the bounds and over-counts by ``dx*(f[0]+f[-1])/2``. The same statement holds one dimension down, so a
    boundary FACE uses these weights along the axes it spans.

    Written on coordinates rather than on a single ``dx``, so a graded axis is not a special case.
    """
    x = np.asarray(coordinates, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"coordinates must be 1-D; got shape {x.shape}")
    if x.size < 2:
        raise ValueError(f"axis has {x.size} node(s); a measure needs at least two points")
    w = np.empty_like(x)
    w[0] = (x[1] - x[0]) / 2.0
    w[-1] = (x[-1] - x[-2]) / 2.0
    w[1:-1] = (x[2:] - x[:-2]) / 2.0
    if bounds is None:
        return w
    low, high = bounds
    before, after = float(x[0] - low), float(high - x[-1])
    for strip, end, wall, half_gap in ((before, x[0], low, w[0]), (after, x[-1], high, w[-1])):
        if beyond_the_allowance(-strip, wall, half_gap):
            raise ValueError(
                f"the node at {end} lies outside the domain's bounds ({low}, {high}), {-strip:.3g} past the wall at "
                f"{wall}, so it owns no part of the domain (#2769). Give nodes within the bounds, or bounds that hold "
                "the nodes."
            )
    # Added to the trapezoid weight, so that a node on the wall keeps that weight bit for bit.
    if periodic and before + after > 0:
        before = after = (before + after) / 2.0
    w[0] += before
    w[-1] += after
    return w


def cell_edges_1d(coordinates: NDArray, bounds: tuple[float, float] | None = None, periodic: bool = False) -> NDArray:
    """The ends of the cells whose lengths are `quadrature_weights_1d`: node i owns ``[edges[i], edges[i + 1]]``.

    Two neighbours meet halfway. The first and the last cell end at the walls, or at the end nodes where no ``bounds``
    are given. On a ``periodic`` axis that leaves out its last node they meet halfway across the seam, so one of them
    reaches past the bounds.
    """
    x = np.asarray(coordinates, dtype=float)
    weights = quadrature_weights_1d(x, bounds, periodic)
    halfway = (x[1:] + x[:-1]) / 2.0
    low, high = (x[0], x[-1]) if bounds is None else bounds
    if periodic:
        low, high = halfway[0] - weights[0], halfway[-1] + weights[-1]
    return np.concatenate([[low], halfway, [high]])


def quadrature_weights_nd(
    coordinates: Sequence[NDArray], bounds: Sequence[tuple[float, float]] | None = None, periodic: Sequence[int] = ()
) -> NDArray:
    """The control volume each node owns on a tensor-product grid: the outer product of the axes.

    With the end nodes on the walls, a corner node owns ``prod(h_d / 2)``, an edge node one half-factor per axis it is
    a wall of, an interior node ``prod(h_d)``. Shape is ``tuple(len(c) for c in coordinates)``, so it
    broadcasts against a field laid out like the grid, and ``(w * field).sum()`` is the integral.

    ``bounds`` holds each axis's ``(low, high)`` and ``periodic`` the axes that wrap, as `quadrature_weights_1d` reads
    them; without ``bounds`` the domain is the box the nodes span.

    ``d = 1`` is not a special case -- it returns `quadrature_weights_1d` of the single axis, so the two helpers are
    one implementation.
    """
    axes = list(coordinates)
    if not axes:
        raise ValueError("quadrature_weights_nd needs at least one axis")
    per_axis = [
        quadrature_weights_1d(axis, None if bounds is None else bounds[i], i in periodic) for i, axis in enumerate(axes)
    ]
    weights = per_axis[0]
    for w in per_axis[1:]:
        weights = np.multiply.outer(weights, w)
    return weights


def trailing_axes(field: NDArray, weights: NDArray, what: str = "the weights") -> tuple[int, ...]:
    """The trailing axes of ``field`` that are shaped like ``weights``, which a reduction over the weights' nodes
    reduces, so that a ``(time, *spatial)`` history gives one value per time row.

    A field whose trailing axes are not shaped like ``weights`` is refused rather than broadcast; ``what`` names the
    weights in that message.
    """
    arr = np.asarray(field)
    w = np.asarray(weights)
    nd = w.ndim
    if arr.ndim < nd or tuple(arr.shape[-nd:]) != w.shape:
        raise ValueError(
            f"field trailing axes {tuple(arr.shape[-nd:]) if arr.ndim >= nd else arr.shape} do not match {what} "
            f"{w.shape}; integration reduces the TRAILING axes so that a (time, *spatial) history returns one value "
            "per time row"
        )
    return tuple(range(arr.ndim - nd, arr.ndim))


def integrate_on_weights(field: NDArray, weights: NDArray, what: str = "the weights") -> NDArray | float:
    """``sum(field * weights)`` over the trailing axes: the one expression of an integral on node weights.

    ``weights`` is shaped like the spatial field, so a ``(time, *spatial)`` history integrates to one value per time
    row. A field whose trailing axes are not shaped like ``weights`` is refused (`trailing_axes`).
    """
    arr = np.asarray(field, dtype=float)
    w = np.asarray(weights, dtype=float)
    # Refuse before the product: a shape that cannot broadcast against the weights would otherwise raise numpy's
    # broadcast error, and the refusal below it would never be reached.
    axes = trailing_axes(arr, w, what)
    return (arr * w).sum(axis=axes)
