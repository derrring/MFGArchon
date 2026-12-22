"""
Divergence operator for tensor product grids.

This module provides LinearOperator implementation of the discrete divergence
for structured grids, using finite difference stencils.

Mathematical Background:
    Divergence operator: div(F) = ∇·F = ∑ᵢ ∂Fᵢ/∂xᵢ

    For vector field F = (Fx, Fy, Fz):
        div(F) = ∂Fx/∂x + ∂Fy/∂y + ∂Fz/∂z

    Discretization (2nd-order central differences):
        ∂F/∂x ≈ (F[i+1] - F[i-1]) / (2h)

    Conservative form (for flux):
        ∇·F conserves total mass when integrated over domain

References:
    - LeVeque (2002): Finite Volume Methods for Hyperbolic Problems
    - Toro (2009): Riemann Solvers and Numerical Methods for Fluid Dynamics

Created: 2026-01-17 (Issue #595 Phase 2 - Operator Refactoring)
Part of: Geometry Operator LinearOperator Migration
Migrated: 2026-01-25 (Issue #625 - tensor_calculus → stencils migration)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse.linalg import LinearOperator

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from mfgarchon.geometry.boundary import BoundaryConditions


class DivergenceOperator(LinearOperator):
    """
    Discrete divergence operator ∇·F for tensor product grids.

    Implements scipy.sparse.linalg.LinearOperator interface for compatibility
    with iterative solvers and operator composition.

    Uses finite difference stencils with grid-specific parameters (spacings, BC)
    curried into the operator object.

    **Mathematical Context**:
        Divergence measures the "outflow" of a vector field:
            - div(F) > 0: Source (net outflow)
            - div(F) < 0: Sink (net inflow)
            - div(F) = 0: Divergence-free (incompressible flow)

    **Operator Shape**:
        Input:  Vector field F flattened to shape (dimension × N,)
        Output: Scalar field div(F) flattened to shape (N,)
        Operator shape: (N, dimension × N)

        where N = ∏field_shape (total number of grid points)

    Attributes:
        spacings: Grid spacing per dimension [h₀, h₁, ..., hd₋₁]
        field_shape: Shape of scalar fields (Nx, Ny, ...) or (Nx,) for 1D
        bc: Boundary conditions of the faces of the axes that do not wrap (None governs no face)
        time: Time for time-dependent BCs
        periods: The periodic axes, each with its period L (#3125)
        dimension: Number of spatial dimensions
        shape: Operator shape (N, dimension × N)
        dtype: Data type (float64)

    Usage:
        >>> # Create operator
        >>> div_op = DivergenceOperator(spacings=[0.1, 0.1], field_shape=(50, 50), bc=bc)
        >>>
        >>> # Apply via matrix-vector product (scipy-compatible)
        >>> F_flat = F.ravel()  # Vector field (2, 50, 50) → (5000,)
        >>> div_F_flat = div_op @ F_flat  # Shape: (2500,)
        >>>
        >>> # Apply via callable (preserves field shape)
        >>> div_F = div_op(F)  # Input: (2, 50, 50) → Output: (50, 50)

    Example:
        >>> import numpy as np
        >>> from mfgarchon.geometry.boundary import neumann_bc
        >>>
        >>> # 2D vector field F = (x, y)
        >>> # Analytical: div(F) = ∂x/∂x + ∂y/∂y = 1 + 1 = 2
        >>> Nx, Ny = 100, 100
        >>> x = np.linspace(0, 1, Nx)
        >>> y = np.linspace(0, 1, Ny)
        >>> X, Y = np.meshgrid(x, y, indexing='ij')
        >>> F = np.stack([X, Y], axis=0)  # Shape: (2, 100, 100)
        >>>
        >>> bc = neumann_bc(dimension=2)
        >>> div_op = DivergenceOperator(spacings=[0.01, 0.01], field_shape=(Nx, Ny), bc=bc)
        >>>
        >>> div_F = div_op(F)  # Should be ≈ 2.0 everywhere
        >>> print(f"Mean divergence: {np.mean(div_F):.3f}")  # ~2.0
    """

    def __init__(
        self,
        spacings: Sequence[float],
        field_shape: tuple[int, ...] | int,
        bc: BoundaryConditions | None = None,
        time: float | None = None,
        periods: dict[int, float] | None = None,
    ):
        """
        Initialize divergence operator.

        Args:
            spacings: Grid spacing per dimension [h₀, h₁, ..., hd₋₁]
            field_shape: Shape of scalar field arrays (Nx, Ny, ...) or Nx for 1D
            bc: Boundary conditions of the faces of the axes that do not wrap. None governs no face, so every axis
                must then be in ``periods``.
            time: Time for time-dependent BCs (None, the default, reads a constant or g(x) value and refuses one that declares t (#2512))
            periods: The periodic axes of the grid the field lives on, each with its period L, as
                ``periodic_axes(geometry)`` gives them (#3125); `wrapped_axes` states what None and ``{}`` mean. A
                ``bc`` that names a face of such an axis, or carries any condition when every axis wraps, is refused.

        Note:
            The vector field input has shape (dimension, Nx, Ny, ...).
            The divergence output has shape (Nx, Ny, ...).
        """
        # Handle 1D shape
        if isinstance(field_shape, int):
            field_shape = (field_shape,)
        else:
            field_shape = tuple(field_shape)

        self.spacings = list(spacings)
        self.field_shape = field_shape
        self.bc = bc
        self.time = time
        from mfgarchon.geometry.boundary.conditions import wrapped_axes

        self.periods = wrapped_axes(bc, periods=periods, dimension=len(field_shape))
        self.dimension = len(field_shape)

        # Validate
        if len(self.spacings) != self.dimension:
            raise ValueError(f"spacings length {len(self.spacings)} != field_shape dimensions {self.dimension}")

        # Compute operator shape
        # Input: vector field (dimension, Nx, Ny, ...) → flattened (dimension × N,)
        # Output: scalar field (Nx, Ny, ...) → flattened (N,)
        N = int(np.prod(field_shape))
        super().__init__(shape=(N, self.dimension * N), dtype=np.float64)

    def _matvec(self, F_flat: NDArray) -> NDArray:
        """
        Apply divergence to flattened vector field.

        This is the core LinearOperator method required by scipy.

        Args:
            F_flat: Flattened vector field, shape (dimension × N,)

        Returns:
            Divergence of F, flattened, shape (N,)

        Example:
            >>> # 2D case: F.shape = (2, 50, 50) → F_flat.shape = (5000,)
            >>> # Output: div_F_flat.shape = (2500,)

        Note:
            Issue #625: Migrated from tensor_calculus to stencils module.
        """
        from mfgarchon.operators.stencils.finite_difference import gradient_central

        # Reshape to vector field (dimension, Nx, Ny, ...)
        F = F_flat.reshape((self.dimension, *self.field_shape))

        # The ghosts wrap a periodic axis and carry the BC on the others (#3125); each component is padded separately.
        from mfgarchon.geometry.boundary import pad_array_with_ghosts

        F_work = np.stack(
            [
                pad_array_with_ghosts(
                    F[d], self.bc, ghost_depth=1, time=self.time, spacing=self.spacings, periods=self.periods
                )
                for d in range(self.dimension)
            ],
            axis=0,
        )

        # Compute divergence: sum of ∂Fᵢ/∂xᵢ for each component
        div_F = np.zeros(F_work[0].shape, dtype=F.dtype)
        for d in range(self.dimension):
            h = self.spacings[d]
            div_F += gradient_central(F_work[d], axis=d, h=h)

        # Extract the interior, flattened
        return div_F[(slice(1, -1),) * len(self.field_shape)].ravel()

    def __call__(self, F: NDArray) -> NDArray:
        """
        Apply divergence to vector field (convenience method).

        This preserves the field shape, unlike matrix-vector product which
        operates on flattened arrays.

        Args:
            F: Vector field, shape (dimension, Nx, Ny, ...)

        Returns:
            Divergence of F, shape (Nx, Ny, ...)

        Example:
            >>> div_op = DivergenceOperator(spacings=[0.1, 0.1], field_shape=(50, 50))
            >>> F = np.random.rand(2, 50, 50)
            >>> div_F = div_op(F)  # Shape: (50, 50)
        """
        # Validate input shape
        expected_shape = (self.dimension, *self.field_shape)
        if F.shape != expected_shape:
            raise ValueError(f"Vector field shape {F.shape} doesn't match expected {expected_shape}")

        # Apply via _matvec
        div_F_flat = self._matvec(F.ravel())
        return div_F_flat.reshape(self.field_shape)

    def __repr__(self) -> str:
        """String representation of operator."""
        return (
            f"DivergenceOperator(\n"
            f"  dimension={self.dimension},\n"
            f"  field_shape={self.field_shape},\n"
            f"  spacings={self.spacings},\n"
            f"  bc={'None' if self.bc is None else type(self.bc).__name__},\n"
            f"  periods={self.periods},\n"
            f"  operator_shape={self.shape}\n"
            f")"
        )
