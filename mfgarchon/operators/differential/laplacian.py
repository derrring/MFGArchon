"""
Laplacian operator for tensor product grids.

This module provides LinearOperator implementation of the discrete Laplacian
for structured grids, wrapping the tensor_calculus infrastructure.

Mathematical Background:
    Laplacian operator: Δu = ∇²u = ∑ᵢ ∂²u/∂xᵢ²

    Discretization (2nd-order central differences):
        ∂²u/∂x² ≈ (u[i+1] - 2u[i] + u[i-1]) / h²

    For multi-dimensional grids:
        Δu = Δₓu + Δᵧu + Δᵧu + ...

References:
    - LeVeque (2007): Finite Difference Methods for ODEs and PDEs
    - Strang (2007): Computational Science and Engineering

Created: 2026-01-17 (Issue #595 - Operator Refactoring)
Part of: Issue #590 Phase 1.2 - TensorProductGrid Operator Traits
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sparse

from mfgarchon.operators.differential.affine import AffineOperator

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from mfgarchon.geometry.boundary import BoundaryConditions


class LaplacianOperator(AffineOperator):
    """
    Discrete Laplacian operator Δu = ∇²u for tensor product grids.

    Implements scipy.sparse.linalg.LinearOperator interface for compatibility
    with iterative solvers (gmres, cg, etc.) and operator composition.

    The operator wraps mfgarchon.utils.numerical.tensor_calculus.laplacian with
    grid-specific parameters (spacings, BC) curried into the operator object.

    Attributes:
        spacings: Grid spacing per dimension [h₀, h₁, ..., hd₋₁]
        field_shape: Shape of input field (Nx, Ny, ...) or (Nx,) for 1D
        bc: Boundary conditions of the faces of the axes that do not wrap (None governs no face)
        periods: The periodic axes, each with its period L (#3125)
        order: Discretization order (2, 4, 6, ...)
        shape: Operator shape (N, N) where N = ∏field_shape
        dtype: Data type (float64)

    Usage:
        >>> # Create operator
        >>> L = LaplacianOperator(spacings=[0.1, 0.1], field_shape=(50, 50), bc=bc)
        >>>
        >>> # Apply via matrix-vector product (scipy-compatible)
        >>> u_flat = u.ravel()
        >>> Lu_flat = L @ u_flat
        >>>
        >>> # Apply via callable (preserves field shape)
        >>> Lu = L(u)  # (L @ u.ravel() + L.boundary_term).reshape(u.shape)
        >>>
        >>> # Use with iterative solvers
        >>> from scipy.sparse.linalg import gmres
        >>> u_solution, info = gmres(L, b)

    Example:
        >>> import numpy as np
        >>> from mfgarchon.geometry.boundary import neumann_bc
        >>>
        >>> # 2D Poisson problem: Δu = f with Neumann BC
        >>> bc = neumann_bc(dimension=2)
        >>> L = LaplacianOperator(spacings=[0.01, 0.01], field_shape=(100, 100), bc=bc)
        >>>
        >>> # Right-hand side
        >>> f = np.ones((100, 100))
        >>>
        >>> # Solve Δu = f
        >>> u_flat, info = gmres(L, f.ravel(), tol=1e-6)
        >>> u = u_flat.reshape(100, 100)
    """

    def __init__(
        self,
        spacings: Sequence[float],
        field_shape: tuple[int, ...] | int,
        bc: BoundaryConditions | None = None,
        order: int = 2,
        time: float | None = None,
        periods: dict[int, float] | None = None,
    ):
        """
        Initialize Laplacian operator.

        Args:
            spacings: Grid spacing per dimension [h₀, h₁, ..., hd₋₁]
            field_shape: Shape of field arrays (Nx, Ny, ...) or Nx for 1D
            bc: Boundary conditions of the faces of the axes that do not wrap. None governs no face, so every axis
                must then be in ``periods``.
            order: Discretization order (currently only order=2 supported)
            time: Time for time-dependent BCs (None, the default, reads a constant or g(x) value and refuses one that declares t (#2512))
            periods: The periodic axes of the grid the field lives on, each with its period L, as
                ``periodic_axes(geometry)`` gives them (#3125). Such an axis wraps, over ``n - 1`` distinct nodes when
                its last node is the first's twin and ``n`` otherwise (``periodic_layout``); `wrapped_axes` states what
                None and ``{}`` mean. A ``bc`` that names a face of such an axis, or carries any condition when every
                axis wraps, is refused.

        Raises:
            ValueError: If order != 2 (higher orders not yet implemented)
        """
        # Handle 1D shape
        if isinstance(field_shape, int):
            field_shape = (field_shape,)
        else:
            field_shape = tuple(field_shape)

        self.spacings = list(spacings)
        self.field_shape = field_shape
        self.bc = bc
        from mfgarchon.geometry.boundary.conditions import wrapped_axes

        self.periods = wrapped_axes(bc, periods=periods, dimension=len(field_shape))
        self.order = order
        self.time = time

        # Validate
        if len(self.spacings) != len(self.field_shape):
            raise ValueError(f"spacings length {len(self.spacings)} != field_shape dimensions {len(self.field_shape)}")

        if order != 2:
            raise ValueError(f"Only order=2 currently supported, got {order}")

        # Compute operator shape
        N = int(np.prod(field_shape))
        super().__init__(shape=(N, N), dtype=np.float64)

    def _apply(self, u_flat: NDArray, bc: BoundaryConditions | None) -> NDArray:
        """
        Apply Laplacian to flattened field.

        Args:
            u_flat: Flattened field array, shape (N,)

        Returns:
            Laplacian of u, flattened, shape (N,)
        """
        # Issue #625: Migrated from tensor_calculus to stencils
        from mfgarchon.operators.stencils.finite_difference import laplacian_with_bc

        # Reshape to field
        u = u_flat.reshape(self.field_shape)

        # Apply Laplacian using stencil with BC handling
        Lu = laplacian_with_bc(u, self.spacings, bc=bc, time=self.time, periods=self.periods)

        # Return flattened
        return Lu.ravel()

    def __call__(self, u: NDArray) -> NDArray:
        """
        Apply Laplacian to field (preserves shape).

        The walls' values are included; L @ u.ravel() is the linear part alone (`AffineOperator`).
        Automatically handles reshaping.

        Args:
            u: Field array, shape field_shape or (N,)

        Returns:
            Laplacian of u, same shape as input

        Example:
            >>> L = LaplacianOperator(spacings=[0.1, 0.1], field_shape=(50, 50), periods={0: 5.0, 1: 5.0})
            >>> u = np.random.rand(50, 50)
            >>> Lu = L(u)  # Returns (50, 50) array
        """
        # Handle already-flattened input
        if u.ndim == 1:
            return self._apply(u, self.bc)

        # Handle field input
        if u.shape != self.field_shape:
            raise ValueError(f"Input shape {u.shape} doesn't match field_shape {self.field_shape}")

        Lu_flat = self._apply(u.ravel(), self.bc)
        return Lu_flat.reshape(self.field_shape)

    def _matrix(self) -> sparse.csr_matrix:
        """Assembled directly for periodic axes and for walls of one type, Neumann, no-flux or Dirichlet. For other walls
        the base class goes column by column. On a periodic axis whose last node repeats the first, the matrix reads the
        first, so it agrees with ``@`` on the fields that have the same value at both."""
        from mfgarchon.geometry.boundary.periodic import periodic_spans

        N = self.shape[1]
        ndim = len(self.field_shape)
        # How many distinct nodes each periodic axis wraps over, the layout decided by its one owner (#3125).
        spans = periodic_spans(self.periods, self.field_shape, self.spacings)
        walls = [d for d in range(ndim) if spans[d] is None]

        segment = self.bc.uniform_segment if walls and self.bc is not None else None  # faces that all agree are uniform
        bc_type = segment.bc_type.value if segment is not None else None
        if walls and bc_type not in ("neumann", "no_flux", "dirichlet"):
            return super()._matrix()

        # All flat indices
        all_idx = np.arange(N)
        # Multi-index array: (N, ndim)
        multi_indices = np.array(np.unravel_index(all_idx, self.field_shape)).T

        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []

        for d in range(ndim):
            h = self.spacings[d]
            h2 = h**2
            n_d = self.field_shape[d]
            i_d = multi_indices[:, d]  # (N,) index in dimension d

            # Compute strides: flat index offset for +-1 in dimension d
            stride = int(np.prod(self.field_shape[d + 1 :])) if d < ndim - 1 else 1

            # Boundary masks
            at_min = i_d == 0
            at_max = i_d == n_d - 1
            interior = ~at_min & ~at_max

            if spans[d] is not None:
                # ALL points: diagonal -2/h²
                rows_list.append(all_idx)
                cols_list.append(all_idx)
                vals_list.append(np.full(N, -2.0 / h2))

                # The wrap uses the same node layout as `__call__`, whose ghost padding wraps over the same span
                # (#1822). On an inclusive axis node n-1 IS node 0, so the wrap skips it: the left neighbour of node 0
                # is n-2 and the right neighbour of node n-1 is 1.
                span = spans[d]

                # Left neighbor (wrapped)
                left_idx = multi_indices.copy()
                left_idx[:, d] = (i_d - 1 + span) % span
                left_flat = np.ravel_multi_index(left_idx.T, self.field_shape)
                rows_list.append(all_idx)
                cols_list.append(left_flat)
                vals_list.append(np.full(N, 1.0 / h2))

                # Right neighbor (wrapped)
                right_idx = multi_indices.copy()
                right_idx[:, d] = (i_d + 1) % span
                right_flat = np.ravel_multi_index(right_idx.T, self.field_shape)
                rows_list.append(all_idx)
                cols_list.append(right_flat)
                vals_list.append(np.full(N, 1.0 / h2))

            elif bc_type in ("neumann", "no_flux"):
                # ALL points get diagonal -2/h² (interior and boundary)
                rows_list.append(all_idx)
                cols_list.append(all_idx)
                vals_list.append(np.full(N, -2.0 / h2))

                # Interior: left and right neighbors, each +1/h²
                rows_list.append(all_idx[interior])
                cols_list.append(all_idx[interior] - stride)
                vals_list.append(np.full(int(interior.sum()), 1.0 / h2))

                rows_list.append(all_idx[interior])
                cols_list.append(all_idx[interior] + stride)
                vals_list.append(np.full(int(interior.sum()), 1.0 / h2))

                # Neumann boundary: mirror ghost → neighbor gets +2/h² (Issue #668 fix). So wᵀL = 0 for the trapezoid
                # weights w, and an implicit step conserves mass (#2145)
                rows_list.append(all_idx[at_min])
                cols_list.append(all_idx[at_min] + stride)
                vals_list.append(np.full(int(at_min.sum()), 2.0 / h2))

                rows_list.append(all_idx[at_max])
                cols_list.append(all_idx[at_max] - stride)
                vals_list.append(np.full(int(at_max.sum()), 2.0 / h2))

            elif bc_type == "dirichlet":
                # ALL points: diagonal -2/h²
                rows_list.append(all_idx)
                cols_list.append(all_idx)
                vals_list.append(np.full(N, -2.0 / h2))

                # Interior: both neighbors +1/h²
                rows_list.append(all_idx[interior])
                cols_list.append(all_idx[interior] - stride)
                vals_list.append(np.full(int(interior.sum()), 1.0 / h2))

                rows_list.append(all_idx[interior])
                cols_list.append(all_idx[interior] + stride)
                vals_list.append(np.full(int(interior.sum()), 1.0 / h2))

                # A wall row is -2/h² alone: the ghost is 2v - u_inner, so u_inner cancels and 2v/h² is the boundary term

        # Single concatenation + single sparse construction
        rows = np.concatenate(rows_list)
        cols = np.concatenate(cols_list)
        vals = np.concatenate(vals_list)

        return sparse.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()

    def __repr__(self) -> str:
        """String representation for debugging."""
        bc_str = "bc=None" if self.bc is None else f"bc={self.bc}"
        return (
            f"LaplacianOperator(\n"
            f"  field_shape={self.field_shape},\n"
            f"  spacings={self.spacings},\n"
            f"  {bc_str},\n"
            f"  periods={self.periods},\n"
            f"  order={self.order},\n"
            f"  shape={self.shape}\n"
            f")"
        )
