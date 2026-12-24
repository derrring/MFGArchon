"""
Fast Sweeping Method (FSM) for the Eikonal Equation.

The Fast Sweeping Method solves the Eikonal equation |grad T| = 1/F using
Gauss-Seidel iterations with alternating sweep directions. It has O(N)
complexity per sweep and typically converges in a small number of iterations.

Algorithm Overview:
    1. Initialize T = inf everywhere except frozen points
    2. Repeat until convergence:
       - Sweep in all 2^d directions (++, +-, -+, -- in 2D)
       - For each point, compute Godunov update using current T values
       - Update T if new value is smaller (monotonicity)
    3. Return T array

Compared to FMM:
    - FSM: O(N) per sweep, but may need multiple iterations
    - FMM: O(N log N) total, single pass
    - FSM is often faster for simple domains, FMM for complex geometries

Sweep Directions:
    In 2D, the 4 sweeps are:
    - (1,1): i = 0..N-1, j = 0..M-1
    - (1,-1): i = 0..N-1, j = M-1..0
    - (-1,1): i = N-1..0, j = 0..M-1
    - (-1,-1): i = N-1..0, j = M-1..0

    In nD, there are 2^n sweep directions.

Convergence:
    For simple domains (convex obstacles), FSM converges in 2^d iterations.
    For complex domains, more iterations may be needed.

References:
- Zhao (2005): A fast sweeping method for Eikonal equations, Math. Comp.
- Tsai et al. (2003): Fast sweeping algorithms for a class of HJ equations

Created: 2026-02-06 (Issue #664)
"""

from __future__ import annotations

from itertools import product
from typing import TYPE_CHECKING

import numpy as np

from mfgarchon.operators.level_set.eikonal.solver import EikonalSolver
from mfgarchon.utils.exceptions import ConvergenceError
from mfgarchon.utils.mfg_logging import get_logger

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mfgarchon.geometry.grids.tensor_grid import TensorProductGrid

logger = get_logger(__name__)


class FastSweepingMethod(EikonalSolver):
    """
    Fast Sweeping Method for solving the Eikonal equation.

    Solves |grad T| = 1/F using Gauss-Seidel iterations with alternating sweeps.

    Attributes:
        geometry: TensorProductGrid providing grid structure and spacing.
        max_iterations: Maximum number of full sweep cycles. ConvergenceError if they end before the tolerance is met.
        tolerance: Convergence tolerance for max change in T.

    Example:
        >>> from mfgarchon.geometry.grids import TensorProductGrid
        >>> from mfgarchon.geometry.boundary import no_flux_bc
        >>> grid = TensorProductGrid(
        ...     bounds=[(0, 1), (0, 1)], Nx=[100, 100],
        ...     boundary_conditions=no_flux_bc(dimension=2)
        ... )
        >>> fsm = FastSweepingMethod(grid)
        >>> phi_sdf = fsm.compute_signed_distance(phi_initial)
    """

    def __init__(
        self,
        geometry: TensorProductGrid,
        max_iterations: int = 10,
        tolerance: float = 1e-10,
    ) -> None:
        """
        Initialize FSM solver.

        Args:
            geometry: Grid providing spacing and structure.
            max_iterations: Max sweep cycles (default: 10, usually 2-3 suffice).
            tolerance: Stop when max(|T_new - T_old|) <= tolerance.
        """
        super().__init__(geometry)
        self.max_iterations = max_iterations
        self.tolerance = tolerance

        # Precompute sweep directions: all combinations of +1 and -1
        self._sweep_directions = list(product([-1, 1], repeat=self._ndim))

    def _solve_in(
        self,
        region: NDArray[np.bool_],
        speed: NDArray[np.float64],
        frozen: NDArray[np.bool_],
        T: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        open_nodes = region & ~frozen
        max_change = np.inf
        for iteration in range(self.max_iterations):
            # All 2^d sweeps, each through every point
            max_change = max(self._single_sweep(T, speed, open_nodes, d) for d in self._sweep_directions)
            logger.debug(f"FSM iteration {iteration}: max change = {max_change:.2e}")
            if max_change <= self.tolerance:
                return T
        raise ConvergenceError(
            "fast sweeping",
            self.max_iterations,
            max_change,
            f"Fast sweeping still changed a distance by {max_change:.2e} in cycle {self.max_iterations}, the last that "
            f"max_iterations allows; the tolerance is {self.tolerance:.2e}. Allow more cycles, or use fast marching, "
            "which needs none.",
        )

    def _single_sweep(
        self,
        T: NDArray[np.float64],
        speed: NDArray[np.float64],
        open_nodes: NDArray[np.bool_],
        direction: tuple[int, ...],
    ) -> float:
        """Perform one sweep in a given direction over the open nodes, and return the largest change."""
        max_change = 0.0
        for idx in product(*(range(n)[::step] for n, step in zip(self._shape, direction, strict=True))):
            if not open_nodes[idx]:
                continue
            T_new = self._compute_update(T, idx, speed[idx])
            if T_new < T[idx]:
                max_change = max(max_change, T[idx] - T_new)
                T[idx] = T_new
        return max_change
