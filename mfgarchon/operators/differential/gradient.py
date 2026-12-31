"""
Partial derivative operators for tensor product grids.

This module provides LinearOperator implementation of discrete partial derivatives
for structured grids, using finite difference stencils.

Mathematical Background:
    Partial derivative: ∂u/∂xᵢ

    Discretization (2nd-order central differences):
        ∂u/∂x ≈ (u[i+1] - u[i-1]) / (2h)

    The full gradient ∇u = (∂u/∂x₁, ..., ∂u/∂xd) is a tuple of PartialDerivOperators.

Relationship to DirectDerivOperator:
    Mathematically, ∂u/∂xᵢ = eᵢ·∇u where eᵢ is the unit vector along axis i.
    Thus PartialDerivOperator is a special case of DirectDerivOperator.

    However, PartialDerivOperator is implemented independently for efficiency:
    - Computes only ONE partial derivative directly
    - DirectDerivOperator computes ALL partials and combines them

    For general directional derivatives v·∇u, use DirectDerivOperator.
    For boundary normal derivatives ∂u/∂n, use NormalDerivOperator.

References:
    - LeVeque (2007): Finite Difference Methods for ODEs and PDEs
    - Strang (2007): Computational Science and Engineering
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import scipy.sparse as sparse

from mfgarchon.operators.differential.affine import AffineOperator

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from mfgarchon.geometry.boundary import BoundaryConditions


# WENO5 scheme support
from mfgarchon.operators.reconstruction.weno import compute_weno5_derivative_1d


class PartialDerivOperator(AffineOperator):
    """
    Partial derivative operator: ∂u/∂xᵢ.

    Computes the partial derivative of a scalar field with respect to
    one spatial direction. The full gradient is a tuple of these operators.

    Attributes:
        direction: Spatial direction (0=x, 1=y, 2=z, ...)
        spacings: Grid spacing per dimension [h₀, h₁, ..., hd₋₁]
        field_shape: Shape of input field (Nx, Ny, ...)
        scheme: Difference scheme ("central", "upwind", "backward", "forward", "one_sided", "weno5").
            "upwind" is the Rouy-Tourin HJB momentum; "backward" and "forward" are the one-sided differences the
            numerical-Hamiltonian owner combines (#2313).
        bc: Boundary conditions
        shape: Operator shape (N, N) where N = prod(field_shape)
        dtype: Data type (float64)

    Example:
        >>> # Single partial derivative
        >>> d_dx = PartialDerivOperator(direction=0, spacings=[0.1, 0.1],
        ...                             field_shape=(50, 50))
        >>> du_dx = d_dx(u)
        >>>
        >>> # All gradient components
        >>> grad_ops = tuple(PartialDerivOperator(d, spacings, shape) for d in range(ndim))
    """

    def __init__(
        self,
        direction: int,
        spacings: Sequence[float],
        field_shape: tuple[int, ...],
        scheme: Literal["central", "upwind", "backward", "forward", "one_sided", "weno5"] = "central",
        bc: BoundaryConditions | None = None,
        time: float | None = None,
        periods: dict[int, float] | None = None,
    ):
        """
        Initialize partial derivative operator.

        Args:
            direction: Spatial direction (0=x, 1=y, 2=z, ...)
            spacings: Grid spacing per dimension [h₀, h₁, ..., hd₋₁]
            field_shape: Shape of field arrays (Nx, Ny, ...)
            scheme: Difference scheme
                - "central": 2nd-order central differences (default)
                - "upwind": the Rouy-Tourin HJB momentum (monotone, 1st-order; #2313)
                - "one_sided": 2nd-order one-sided at edges (forward at left, backward at right)
                - "weno5": 5th-order WENO reconstruction (high-order, shock-capturing)
            bc: Boundary conditions of the faces of the axes that do not wrap. None governs no face, so every axis
                must then be in ``periods``.
            time: Time for time-dependent BCs (None, the default, reads a constant or g(x) value and refuses one that declares t (#2512))
            periods: The periodic axes of the grid the field lives on, each with its period L, as
                ``periodic_axes(geometry)`` gives them (#3125); `wrapped_axes` states what None and ``{}`` mean. A
                ``bc`` that names a face of such an axis, or carries any condition when every axis wraps, is refused.

        Raises:
            ValueError: If direction >= len(field_shape)
        """
        self.direction = direction
        self.spacings = list(spacings)
        self.field_shape = tuple(field_shape)
        self.scheme = scheme
        self.bc = bc
        self.time = time
        from mfgarchon.geometry.boundary.conditions import wrapped_axes

        self.periods = wrapped_axes(bc, periods=periods, dimension=len(self.field_shape))

        # Validate
        if direction >= len(field_shape):
            raise ValueError(f"direction {direction} >= dimension {len(field_shape)}")

        if len(spacings) != len(field_shape):
            raise ValueError(f"spacings length {len(spacings)} != field_shape dimensions {len(field_shape)}")

        # Compute operator shape
        N = int(np.prod(field_shape))
        super().__init__(shape=(N, N), dtype=np.float64)

    @property
    def _is_affine(self) -> bool:
        return self.scheme not in ("upwind", "weno5")

    def _apply(self, u_flat: NDArray, bc: BoundaryConditions | None) -> NDArray:
        """
        Apply ∂u/∂xᵢ to flattened field.

        Args:
            u_flat: Flattened field array, shape (N,)

        Returns:
            Directional derivative, flattened, shape (N,)
        """
        # Reshape to field
        u = u_flat.reshape(self.field_shape)

        # WENO5 scheme: use dedicated implementation
        if self.scheme == "weno5":
            # Currently only 1D supported
            if len(self.field_shape) != 1:
                raise NotImplementedError(f"WENO5 not yet implemented for {len(self.field_shape)}D")

            # Compute WENO5 derivative (left-biased for now)
            du_dxi = compute_weno5_derivative_1d(u, spacing=self.spacings[self.direction], bias="left")

            return du_dxi.ravel()

        # Standard schemes: use stencils module directly
        from mfgarchon.operators.stencils.finite_difference import (
            fix_boundaries_one_sided,
            gradient_backward,
            gradient_central,
            gradient_forward,
            gradient_upwind,
        )

        h = self.spacings[self.direction]
        axis = self.direction

        # The ghosts wrap a periodic axis and carry the BC on the others (#3125).
        from mfgarchon.geometry.boundary import pad_array_with_ghosts

        u_work = pad_array_with_ghosts(
            u, bc, ghost_depth=1, time=self.time, spacing=self.spacings, periods=self.periods
        )

        # Compute gradient based on scheme
        if self.scheme == "central":
            du_dxi = gradient_central(u_work, axis=axis, h=h)
        elif self.scheme == "upwind":
            du_dxi = gradient_upwind(u_work, axis=axis, h=h)
        elif self.scheme == "backward":
            du_dxi = gradient_backward(u_work, axis=axis, h=h)
        elif self.scheme == "forward":
            du_dxi = gradient_forward(u_work, axis=axis, h=h)
        elif self.scheme == "one_sided":
            # Central interior, one-sided at boundaries
            du_dxi = gradient_central(u_work, axis=axis, h=h)
            du_dxi = fix_boundaries_one_sided(du_dxi, u_work, axis=axis, h=h)
        else:
            raise ValueError(f"Unknown scheme: {self.scheme}")

        # Extract the interior
        return du_dxi[(slice(1, -1),) * len(self.field_shape)].ravel()

    def _matrix(self) -> sparse.csr_matrix:
        """One application per node of the axis, not per column: a derivative along an axis reads only its own grid line, so
        one field that is 1 on a plane across the axis gives that column of every line."""
        nodes = np.arange(self.shape[1]).reshape(self.field_shape)
        bc = self._bc_at_zero
        rows, cols, vals = [], [], []
        for j in range(self.field_shape[self.direction]):
            plane = np.take(nodes, [j], axis=self.direction)
            unit = np.zeros(self.shape[1])
            unit[plane.ravel()] = 1.0
            values = self._apply(unit, bc)
            nonzero = np.flatnonzero(values)
            rows.append(nonzero)
            cols.append(np.broadcast_to(plane, self.field_shape).ravel()[nonzero])
            vals.append(values[nonzero])
        return sparse.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), self.shape
        ).tocsr()

    def __call__(self, u: NDArray) -> NDArray:
        """
        Apply ∂u/∂xᵢ to field (preserves shape).

        Args:
            u: Field array, shape field_shape or (N,)

        Returns:
            Directional derivative, same shape as input
        """
        # Handle already-flattened input
        if u.ndim == 1:
            return self._apply(u, self.bc)

        # Handle field input
        if u.shape != self.field_shape:
            raise ValueError(f"Input shape {u.shape} doesn't match field_shape {self.field_shape}")

        du_flat = self._apply(u.ravel(), self.bc)
        return du_flat.reshape(self.field_shape)

    def __repr__(self) -> str:
        """String representation for debugging."""
        dim_names = ["x", "y", "z", "w"]
        dim_name = dim_names[self.direction] if self.direction < len(dim_names) else f"x{self.direction}"
        bc_str = "bc=None" if self.bc is None else f"bc={self.bc}"

        return (
            f"PartialDerivOperator(d/d{dim_name},\n"
            f"  field_shape={self.field_shape},\n"
            f"  spacings={self.spacings},\n"
            f"  scheme='{self.scheme}',\n"
            f"  {bc_str},\n"
            f"  shape={self.shape}\n"
            f")"
        )


# =============================================================================
# Gradient Operator
# =============================================================================


class GradientOperator:
    """
    Full gradient operator: ∇u = (∂u/∂x₁, ..., ∂u/∂xd).

    Computes the gradient of a scalar field, returning a vector field.
    This is NOT a scipy LinearOperator because it changes dimensionality:
    maps scalar field (N,) to vector field (N, d).

    Mathematical Definition:
        For scalar field u: Ω ⊂ ℝ^d → ℝ
        ∇u = (∂u/∂x₁, ∂u/∂x₂, ..., ∂u/∂xd)

    Attributes:
        spacings: Grid spacing per dimension [h₀, h₁, ..., hd₋₁]
        field_shape: Shape of input scalar field (N₁, N₂, ...)
        scheme: Difference scheme for all components ("central", "upwind", "backward", "forward",
            "one_sided", "weno5")
        components: Tuple of PartialDerivOperator for each dimension

    Example:
        >>> grad = GradientOperator(spacings=[dx, dy], field_shape=(Nx, Ny), bc=no_flux_bc(dimension=2))
        >>> gradient_field = grad(u)  # Shape: (Nx, Ny, 2)
        >>>
        >>> # Access individual components
        >>> du_dx = grad.components[0](u)  # Just ∂u/∂x
        >>> du_dy = grad.components[1](u)  # Just ∂u/∂y

    Note:
        For scalar output like v·∇u, use DirectDerivOperator instead.
        For boundary normal derivative ∂u/∂n, use NormalDerivOperator.
    """

    def __init__(
        self,
        spacings: Sequence[float],
        field_shape: tuple[int, ...],
        scheme: Literal["central", "upwind", "backward", "forward", "one_sided", "weno5"] = "central",
        bc: BoundaryConditions | None = None,
        time: float | None = None,
        periods: dict[int, float] | None = None,
    ):
        """
        Initialize gradient operator.

        Args:
            spacings: Grid spacing per dimension [h₀, h₁, ..., hd₋₁]
            field_shape: Shape of scalar field arrays (N₁, N₂, ...)
            scheme: Difference scheme for all components ("central", "upwind", "backward", "forward",
            "one_sided", "weno5")
                - "central": 2nd-order central differences (default)
                - "upwind": the Rouy-Tourin HJB momentum (monotone, 1st-order; #2313)
                - "one_sided": 2nd-order one-sided at edges (forward at left, backward at right)
                - "weno5": 5th-order WENO reconstruction
            bc: Boundary conditions of the faces of the axes that do not wrap. None governs no face, so every axis
                must then be in ``periods``.
            time: Time for time-dependent BCs (None, the default, reads a constant or g(x) value and refuses one that declares t (#2512))
            periods: The periodic axes of the grid the field lives on, each with its period L, as
                ``periodic_axes(geometry)`` gives them (#3125); `wrapped_axes` states what None and ``{}`` mean.
        """
        self.spacings = list(spacings)
        self.field_shape = tuple(field_shape)
        self.scheme = scheme
        self.bc = bc
        self.time = time
        self.ndim = len(field_shape)

        # Validate
        if len(spacings) != len(field_shape):
            raise ValueError(f"spacings length {len(spacings)} != field_shape dimensions {len(field_shape)}")

        # Create partial derivative operators for each dimension
        self.components: tuple[PartialDerivOperator, ...] = tuple(
            PartialDerivOperator(
                direction=d,
                spacings=spacings,
                field_shape=field_shape,
                scheme=scheme,
                bc=bc,
                time=time,
                periods=periods,
            )
            for d in range(self.ndim)
        )

    def __call__(self, u: NDArray) -> NDArray:
        """
        Compute gradient of scalar field.

        Args:
            u: Scalar field, shape field_shape or flattened (N,)

        Returns:
            Gradient vector field, shape (*field_shape, ndim)
            Each point has ndim gradient components.

        Example:
            >>> u = np.sin(X) + np.cos(Y)  # Shape (50, 50)
            >>> grad_u = grad(u)            # Shape (50, 50, 2)
            >>> du_dx = grad_u[..., 0]      # ∂u/∂x
            >>> du_dy = grad_u[..., 1]      # ∂u/∂y
        """
        # Handle flattened input
        if u.ndim == 1:
            u = u.reshape(self.field_shape)

        if u.shape != self.field_shape:
            raise ValueError(f"Input shape {u.shape} doesn't match field_shape {self.field_shape}")

        # Stack gradient components along new last axis
        components = [comp(u) for comp in self.components]
        return np.stack(components, axis=-1)

    def magnitude(self, u: NDArray) -> NDArray:
        """
        Compute gradient magnitude |∇u|.

        Args:
            u: Scalar field, shape field_shape

        Returns:
            Gradient magnitude, shape field_shape
        """
        grad_u = self(u)
        return np.linalg.norm(grad_u, axis=-1)

    def __repr__(self) -> str:
        """String representation for debugging."""
        bc_str = "bc=None" if self.bc is None else f"bc={self.bc}"
        return (
            f"GradientOperator(\n"
            f"  ndim={self.ndim},\n"
            f"  field_shape={self.field_shape},\n"
            f"  spacings={self.spacings},\n"
            f"  scheme='{self.scheme}',\n"
            f"  {bc_str}\n"
            f")"
        )


def wall_gradient_from_values(
    values: np.ndarray, gradient: Sequence[np.ndarray], spacings: Sequence[float], axes: Sequence[int]
) -> tuple[np.ndarray, ...]:
    """``gradient`` with the wall slices of each axis in ``axes`` replaced by a one-sided difference of ``values``.

    The geometry's central operator reads a wall node's value from the FDM ghost, which imposes the boundary
    condition: what an FD residual needs, and not a property of U. A velocity taken from U needs U's slope there. The
    cell-centred no-flux ghost gives half of it; the node-centred mirror gives the boundary datum whatever U is, which
    freezes a characteristic at the wall (#2467) and stalls particles there (#2470).

    The difference is second order on an axis of 3 or more points. A 2-point axis holds one difference,
    (u_1 - u_0) / h, and both walls take it. A 1-point axis holds none and is left as the operator gave it.
    Interior values, and every axis not in ``axes``, are returned unchanged.
    """
    closed = [np.array(component, dtype=float) for component in gradient]
    for axis in axes:
        n, h = values.shape[axis], spacings[axis]
        if n < 2:
            continue
        low: list[slice | int] = [slice(None)] * values.ndim
        high: list[slice | int] = [slice(None)] * values.ndim
        low[axis], high[axis] = 0, -1

        def at(i: int, ax: int = axis) -> np.ndarray:
            return np.take(values, i, axis=ax)

        if n == 2:
            closed[axis][tuple(low)] = closed[axis][tuple(high)] = (at(1) - at(0)) / h
        else:
            closed[axis][tuple(low)] = (-3.0 * at(0) + 4.0 * at(1) - at(2)) / (2.0 * h)
            closed[axis][tuple(high)] = (3.0 * at(-1) - 4.0 * at(-2) + at(-3)) / (2.0 * h)
    return tuple(closed)


def value_gradient(geometry: Any, values: np.ndarray, time: float) -> tuple[np.ndarray, ...]:
    """The gradient of data, for a consumer that takes a velocity from U rather than imposing a condition on it.

    The SL pair's control and drift (#2467, through `reflected_value_gradient`) and the particle FP drift (#2470). An
    FD residual -- HJB-FDM's H(grad u), the Laplacian -- wants the ghost instead, and keeps the operator.

    The geometry's central operator, which wraps each axis the geometry declares periodic (`periodic_axes`, #3125);
    every other axis has its wall nodes replaced by the one-sided difference of ``values``
    (`wall_gradient_from_values`). No boundary condition is read: periodicity is the geometry's, and on a closed axis
    the wall values the ghosts produced are discarded, so the operator gets a no-flux ghost there and ``time`` reaches
    nothing; it is passed for the operator's reads, whose clock #2453 pins. A geometry periodic on every axis has no
    wall, and ``value_gradient`` hands no BC.
    """
    from mfgarchon.geometry.boundary import no_flux_bc
    from mfgarchon.geometry.protocols.topology import periodic_axes
    from mfgarchon.operators.differential.constructors import gradient_operator

    periods = periodic_axes(geometry)
    closed_axes = [axis for axis in range(values.ndim) if axis not in periods]
    walls = no_flux_bc(dimension=values.ndim) if closed_axes else None
    ops = gradient_operator(geometry, bc=walls, time=time)
    components = tuple(op(values) for op in ops)
    return wall_gradient_from_values(values, components, geometry.get_grid_spacing(), closed_axes)


def reflected_value_gradient(
    geometry: Any,
    values: np.ndarray,
    time: float,
    hamiltonian: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, ...]:
    """`value_gradient` with 0 at a wall node where staying at the wall is better than the control that the one-sided
    slope gives: what both halves of the semi-Lagrangian pair take their control from.

    A reflecting wall holds the state, so a control that points out goes nowhere and pays for it. Followed instead, its
    foot is mirrored into the domain, and the value at the wall rises above its neighbour's by the control's cost, more
    at each sub-step. Slope 0 gives the control of least cost. It replaces, along each axis:

    - a slope that points out, which a Hamiltonian least at p = 0 turns into a control that points out;
    - with ``hamiltonian(p, nodes)``, its values at rows of momenta and the flat indices of their nodes, a slope that
      points in where the Hamiltonian is larger at slope 0: a drift out through the wall, against which moving in costs
      more than it gains.
    """
    from mfgarchon.geometry.protocols.topology import periodic_axes

    gradient = value_gradient(geometry, values, time)
    periods = periodic_axes(geometry)
    index = np.arange(np.size(values)).reshape(np.shape(values))
    for axis, component in enumerate(gradient):
        if axis in periods:
            continue
        along = np.moveaxis(component, axis, 0)
        along[0] = np.minimum(along[0], 0.0)
        along[-1] = np.maximum(along[-1], 0.0)
        if hamiltonian is None:
            continue
        nodes = np.moveaxis(index, axis, 0)[[0, -1]].ravel()
        moving = np.stack([np.ravel(c)[nodes] for c in gradient], axis=-1)
        staying = moving.copy()
        staying[:, axis] = 0.0
        stays = hamiltonian(staying, nodes) > hamiltonian(moving, nodes)
        along[[0, -1]] = np.where(stays.reshape(along[[0, -1]].shape), 0.0, along[[0, -1]])
    return gradient
