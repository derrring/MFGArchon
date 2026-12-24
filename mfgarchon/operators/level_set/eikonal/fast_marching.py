"""
Fast Marching Method (FMM) for the Eikonal Equation.

The Fast Marching Method solves the Eikonal equation |grad T| = 1/F using a
heap-based algorithm with O(N log N) complexity. It processes grid points
in order of increasing arrival time, ensuring causality (information flows
from smaller to larger T).

Algorithm Overview:
    1. Initialize: Frozen points (known T), Trial points (adjacent to Frozen)
    2. Loop until all points processed:
       a. Extract minimum T from Trial heap
       b. Move point from Trial to Frozen
       c. Update neighbors: recompute T, add to Trial if not Frozen
    3. Return T array

Point States:
    - FROZEN: T is finalized (will not change)
    - TRIAL: T is tentative (in the heap, may be updated)
    - FAR: T is unknown (not yet reached by the front)

Complexity Analysis:
    - Each point enters/exits heap once: O(N) heap operations
    - Each heap operation: O(log N)
    - Total: O(N log N)

Compared to PDE-based reinitialization O(N * iterations), FMM is dramatically
faster for large grids.

References:
- Sethian (1996): A fast marching level set method, PNAS
- Sethian (1999): Level Set Methods and Fast Marching Methods (book)
- Adalsteinsson & Sethian (1995): A fast level set method for propagating interfaces

Created: 2026-02-06 (Issue #664)
"""

from __future__ import annotations

import heapq
from enum import IntEnum
from typing import TYPE_CHECKING

import numpy as np

from mfgarchon.operators.level_set.eikonal.solver import EikonalSolver

if TYPE_CHECKING:
    from numpy.typing import NDArray


class PointState(IntEnum):
    """State of a grid point in FMM."""

    FAR = 0  # Unknown T
    TRIAL = 1  # Tentative T (in heap)
    FROZEN = 2  # Final T


class FastMarchingMethod(EikonalSolver):
    """
    Fast Marching Method for solving the Eikonal equation.

    Solves |grad T| = 1/F where T is arrival time (or distance) and F is speed.

    Attributes:
        geometry: TensorProductGrid providing grid structure and spacing.

    Example:
        >>> from mfgarchon.geometry.grids import TensorProductGrid
        >>> from mfgarchon.geometry.boundary import no_flux_bc
        >>> grid = TensorProductGrid(
        ...     bounds=[(0, 1), (0, 1)], Nx=[100, 100],
        ...     boundary_conditions=no_flux_bc(dimension=2)
        ... )
        >>> fmm = FastMarchingMethod(grid)
        >>> # Point source: T(x) = |x - x0|
        >>> phi = fmm.compute_signed_distance(phi_initial)
    """

    def _solve_in(
        self,
        region: NDArray[np.bool_],
        speed: NDArray[np.float64],
        frozen: NDArray[np.bool_],
        T: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        state = np.where(frozen, PointState.FROZEN, PointState.FAR).astype(np.int8)

        # Heap entries: (T_value, flat_index) for O(1) comparison
        trial_heap: list[tuple[float, int]] = []

        def update_neighbors(idx: tuple[int, ...]) -> None:
            for dim in range(self._ndim):
                for direction in (-1, 1):
                    neighbor = self._neighbor(idx, dim, direction)
                    if neighbor is None or state[neighbor] == PointState.FROZEN or not region[neighbor]:
                        continue
                    T_new = self._compute_update(T, neighbor, speed[neighbor])
                    if T_new < T[neighbor]:
                        T[neighbor] = T_new
                        state[neighbor] = PointState.TRIAL
                        heapq.heappush(trial_heap, (T_new, np.ravel_multi_index(neighbor, self._shape)))

        for idx in np.argwhere(frozen):
            update_neighbors(tuple(idx))

        # Main loop: process trial points in order of increasing T
        while trial_heap:
            _, flat_idx = heapq.heappop(trial_heap)
            idx = np.unravel_index(flat_idx, self._shape)

            # Skip if already frozen (heap may contain stale entries)
            if state[idx] != PointState.FROZEN:
                state[idx] = PointState.FROZEN
                update_neighbors(idx)

        return T
