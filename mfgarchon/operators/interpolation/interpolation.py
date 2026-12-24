"""Linear interpolation of a grid field at arbitrary points, as a matrix (#3128)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator

from mfgarchon.geometry.base import CartesianGrid
from mfgarchon.geometry.boundary.periodic import wrap_axis
from mfgarchon.geometry.grids.tensor_grid import periodic_axis_spans
from mfgarchon.geometry.protocols.topology import periodic_axes
from mfgarchon.utils.numerical.quadrature import beyond_the_allowance

if TYPE_CHECKING:
    from numpy.typing import NDArray


class InterpolationOperator(LinearOperator):
    """The values of a field on ``geometry``, a `CartesianGrid`, at ``points``, linear between the nodes on each axis.

    ``points`` has shape (N, dimension), so the operator has shape (N, number of nodes). The spacing may differ from node
    to node. On an axis that is not periodic a point beyond the first or the last node is refused, also where the domain
    reaches further than the nodes. One beyond by at most 1e-3 of the gap to the next node, or the single-precision
    rounding of the coordinate if that is larger, takes the end node's value (`beyond_the_allowance`). A periodic axis wraps, across the gap between its last node and the period too, and an axis
    that repeats its first node reads the first.

    Example:
        >>> from mfgarchon.operators import InterpolationOperator
        >>> at_particles = InterpolationOperator(grid, particles)
        >>> u_at_particles = at_particles(u)
    """

    def __init__(self, geometry: CartesianGrid, points: NDArray):
        if not isinstance(geometry, CartesianGrid):
            raise TypeError(
                f"InterpolationOperator needs a CartesianGrid, and got a {type(geometry).__name__}, which has no axes of "
                "nodes to interpolate along."
            )
        self.field_shape = tuple(geometry.get_grid_shape())
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != len(self.field_shape):
            raise ValueError(f"points must have shape (N, {len(self.field_shape)}), got {points.shape}")
        if not np.isfinite(points).all():
            raise ValueError(f"{int((~np.isfinite(points)).any(axis=1).sum())} of {len(points)} points are not finite")

        periods, spans = periodic_axes(geometry), periodic_axis_spans(geometry)
        columns, weights = np.zeros((len(points), 1), dtype=int), np.ones((len(points), 1))
        for axis, coordinates in enumerate(geometry.coordinates):
            along = np.asarray(coordinates, dtype=float)
            node, weight = _between_nodes(along, points[:, axis], axis, periods.get(axis), spans[axis])
            corners = (len(points), 2 * columns.shape[1])
            columns = (columns[:, :, None] * len(along) + node[:, None, :]).reshape(corners)
            weights = (weights[:, :, None] * weight[:, None, :]).reshape(corners)
        row_ends = np.arange(len(points) + 1) * columns.shape[1]
        shape = (len(points), int(np.prod(self.field_shape)))
        self._matrix = sparse.csr_matrix((weights.ravel(), columns.ravel(), row_ends), shape=shape)
        self._matrix.sum_duplicates()
        self._matrix.eliminate_zeros()
        super().__init__(shape=shape, dtype=np.float64)

    def _matvec(self, u_flat: NDArray) -> NDArray:
        return self._matrix @ u_flat

    def _rmatvec(self, values: NDArray) -> NDArray:
        return self._matrix.T @ values

    def as_scipy_sparse(self) -> sparse.csr_matrix:
        """The matrix of ``@``."""
        return self._matrix.copy()

    def __call__(self, u: NDArray) -> NDArray:
        """The values at the points, shape (N,), of a field of the grid's shape or flattened."""
        u = np.asarray(u)
        if u.shape not in (self.field_shape, (self.shape[1],)):
            raise ValueError(f"The field has shape {u.shape}, and the grid {self.field_shape}")
        return self._matrix @ u.ravel()


def _between_nodes(
    nodes: NDArray, x: NDArray, axis: int, period: float | None, span: int | None
) -> tuple[NDArray[Any], NDArray[Any]]:
    """The two nodes around each ``x`` on one axis, and the weight of each: arrays of shape (N, 2)."""
    if period is not None:
        x = wrap_axis(x, nodes[0], nodes[0] + period)
        nodes = np.append(nodes[:span], nodes[0] + period)
    elif len(x):
        for end, neighbour, beyond, which in (
            (nodes[0], nodes[1:2], nodes[0] - x, "before the first"),
            (nodes[-1], nodes[-2:-1], x - nodes[-1], "beyond the last"),
        ):
            half_gap = float(abs(neighbour[0] - end)) / 2 if len(neighbour) else 0.0
            outside = (beyond > 0) & beyond_the_allowance(beyond, end, half_gap)
            if outside.any():
                raise ValueError(
                    f"{int(outside.sum())} of {len(x)} points lie {which} node of axis {axis}, at {end}, by up to "
                    f"{float(beyond.max()):.3g}, where 1e-3 of the gap to the next node, or single-precision rounding, is "
                    "allowed. A field on the grid has no value there. Drop those points, or use a grid whose nodes reach them."
                )
        x = np.clip(x, nodes[0], nodes[-1])
        if len(nodes) == 1:
            return np.zeros((len(x), 2), dtype=int), np.tile([1.0, 0.0], (len(x), 1))
    left = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, len(nodes) - 2)
    share = (x - nodes[left]) / (nodes[left + 1] - nodes[left])
    right = left + 1 if span is None else (left + 1) % span
    return np.stack([left, right], axis=1), np.stack([1 - share, share], axis=1)
