"""What the two solvers of the Eikonal equation share: the grid, its neighbours, and the interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from mfgarchon.geometry.boundary.periodic import shared_at_repeated_endpoints
from mfgarchon.geometry.grids.tensor_grid import periodic_axis_spans
from mfgarchon.operators.level_set.eikonal.godunov_update import godunov_update_nd

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mfgarchon.geometry.grids.tensor_grid import TensorProductGrid


class EikonalSolver(ABC):
    """
    Solves |grad T| = 1/F, where T is the arrival time (distance) and F the speed.

    The front crosses the seam of a periodic axis. Where that axis's last node repeats the first, every field is read
    at the first node, and T is written to both.

    Attributes:
        geometry: TensorProductGrid providing grid structure and spacing.
    """

    def __init__(self, geometry: TensorProductGrid) -> None:
        self.geometry = geometry
        self._spacing = tuple(geometry.spacing)
        self._shape = tuple(geometry.Nx_points)
        self._ndim = len(self._shape)
        self._spans = periodic_axis_spans(geometry)

    @abstractmethod
    def _solve_in(
        self,
        region: NDArray[np.bool_],
        speed: NDArray[np.float64],
        frozen: NDArray[np.bool_],
        T: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Fill ``T`` over ``region`` from its values at the ``frozen`` nodes; it is inf elsewhere."""

    def solve(
        self,
        speed: NDArray[np.float64] | float,
        frozen_mask: NDArray[np.bool_],
        frozen_values: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Solve the Eikonal equation |grad T| = 1/F.

        Args:
            speed: Speed function F(x) > 0. Scalar or array matching grid shape.
            frozen_mask: Boolean mask of points with known values (boundary conditions).
            frozen_values: Values at frozen points. Others are ignored.

        Returns:
            Solution T with |grad T| = 1/F.
        """
        speed = np.full(self._shape, float(speed)) if np.isscalar(speed) else np.asarray(speed, dtype=np.float64)
        frozen = self._shared(np.asarray(frozen_mask, dtype=bool)).astype(bool)
        T = np.where(frozen, self._shared(np.asarray(frozen_values, dtype=np.float64)), np.inf)
        return self._shared(self._solve_in(np.ones(self._shape, dtype=bool), self._shared(speed), frozen, T))

    def compute_signed_distance(
        self,
        phi_initial: NDArray[np.float64],
        subcell_accuracy: bool = True,
    ) -> NDArray[np.float64]:
        """
        Compute signed distance function from initial level set.

        The zero level set of phi_initial is preserved, and the result
        satisfies |grad phi| = 1.

        Args:
            phi_initial: Initial level set. Zero level set is the interface.
            subcell_accuracy: If True, use linear interpolation to locate
                             interface with subcell precision.

        Returns:
            Signed distance function with |grad phi| = 1.
        """
        phi = self._shared(phi_initial)
        frozen, distance = self._initialize_interface(phi, subcell_accuracy)

        # Points with phi = 0 exactly are on the interface
        exact_zeros = np.abs(phi) < 1e-14
        frozen = frozen | exact_zeros
        distance[exact_zeros] = 0.0

        # Each side is solved on its own, zeros included
        start, speed = np.where(frozen, distance, np.inf), np.ones(self._shape)
        T_positive = self._solve_in(phi >= 0, speed, frozen, start.copy())
        T_negative = self._solve_in(phi <= 0, speed, frozen, start.copy())
        return self._shared(np.where(phi >= 0, T_positive, -T_negative))

    def _shared(self, values: NDArray) -> NDArray:
        """The first node's value at the node that repeats it. A solver visits that node too, so a field is shared before
        the solve, and T after it, since no node hands its T on to a repeat (`_neighbor`)."""
        return shared_at_repeated_endpoints(values, self._spans, self._shape)

    def _neighbor(self, idx: tuple[int, ...], dim: int, direction: int) -> tuple[int, ...] | None:
        """The node one step along ``dim``: across the seam of a periodic axis, None beyond a wall."""
        i, span = idx[dim] + direction, self._spans[dim]
        if span is not None:
            i %= span
        elif not 0 <= i < self._shape[dim]:
            return None
        return (*idx[:dim], i, *idx[dim + 1 :])

    def _compute_update(self, T: NDArray[np.float64], idx: tuple[int, ...], speed: float) -> float:
        """Compute Godunov update at a grid point."""
        T_neighbors = []
        for dim in range(self._ndim):
            minus, plus = self._neighbor(idx, dim, -1), self._neighbor(idx, dim, 1)
            T_neighbors.append((np.inf if minus is None else T[minus], np.inf if plus is None else T[plus]))
        return godunov_update_nd(T_neighbors, self._spacing, speed)

    def _initialize_interface(
        self, phi: NDArray[np.float64], subcell_accuracy: bool
    ) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
        """The nodes with a change of sign to a neighbour, and their distance to it along the nearest such axis."""
        distance = np.full(self._shape, np.inf)
        for idx in np.ndindex(*self._shape):
            for dim in range(self._ndim):
                for direction in (-1, 1):
                    neighbor = self._neighbor(idx, dim, direction)
                    if neighbor is None or not phi[idx] * phi[neighbor] < 0:
                        continue
                    # Linear interpolation: the interface lies this fraction of the spacing from idx
                    theta = phi[idx] / (phi[idx] - phi[neighbor]) if subcell_accuracy else 0.5
                    distance[idx] = min(distance[idx], theta * self._spacing[dim])
        return np.isfinite(distance), distance
