"""
Splatting Methods for Adjoint Semi-Lagrangian FP Solver.

This module provides splatting routines (adjoint of interpolation) for the Forward Semi-Lagrangian method. Each
splatting scheme is the exact transpose of the corresponding interpolation scheme used in HJB-SL.

Supported methods, each the transpose of an interpolation:
- linear: 2-point stencil, linear interpolation's, preserves positivity
- cubic: 4-point stencil, Catmull-Rom interpolation's, may produce negative values
- quintic: 6-point stencil, 6-point Lagrange interpolation's, may produce negative values

No order is stated for the density. At σ = 0 the solver's density converges in W₁, and not pointwise where a component
of the drift changes sign (`FPSLSolver`, Convergence).

Mathematical Foundation:
    If HJB uses interpolation matrix P with row sums = 1,
    then FP uses splatting matrix P^T with column sums = 1.
    This ensures sum(P^T @ m) = sum(m) exactly.

Which mass the kernels conserve, and why the dispatchers reweight:
    `TensorProductGrid` puts the wall on the end node, which owns h/2, so the mass is the trapezoid integral `w^T m`
    and not `sum(m)`. The kernels are exact transposes of interpolation and conserve `sum(m)`. So `splat_1d` and
    `splat_nd` transport `w * m` and divide the deposit back by `w`: the step then conserves the integral.

What the reweighting costs:
    `W^-1 P^T W` is the adjoint of interpolation in the grid measure, and at the node next to a wall it is not
    consistent pointwise. With the linear splat a shift by `a*h`, 0 < a < 1, away from the wall leaves an error of
    `-a*m0/2` there in one substep, to leading order, `m0` the wall node's density, and refinement does not reduce it.
    The wall node owns h/2, so a deposit that crosses between it and a full cell cannot be both mass-exact and
    pointwise consistent.

The splat and the diffusion's wall are one choice:
    One measure is conserved exactly only where both halves conserve it: the weighted splat with the `mirror` wall,
    for the trapezoid mass. The weighted splat with `half_wall`, or the unweighted one with `mirror`, conserves
    neither. Do not change one half without the other.

At a periodic seam:
    `enforce_periodic_value_nd` folds the two coincident endpoints by their mean. The weighted splat deposits into
    each as the half cell it owns; the unweighted one deposits as if each owned a full cell, and the fold would then
    halve the density at the seam.

Functions:
    splat_linear_1d: Linear (2-point) splatting
    splat_cubic_1d: Cubic (4-point) splatting
    splat_quintic_1d: Quintic (6-point) splatting
    compute_cubic_weights: Catmull-Rom cubic kernel weights
    compute_quintic_weights: Quintic kernel weights
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from mfgarchon.utils.numerical.quadrature import quadrature_weights_nd

if TYPE_CHECKING:
    from numpy.typing import NDArray


def compute_cubic_weights(t: float) -> tuple[float, float, float, float]:
    """
    Compute Catmull-Rom cubic interpolation weights.

    The Catmull-Rom spline uses 4 points with C¹ continuity.
    Weights satisfy partition of unity: sum(w) = 1.

    Args:
        t: Fractional position in [0, 1]

    Returns:
        Tuple of weights (w_{-1}, w_0, w_1, w_2) for points j-1, j, j+1, j+2
    """
    t2 = t * t
    t3 = t2 * t

    # Catmull-Rom kernel coefficients
    w_m1 = -0.5 * t3 + t2 - 0.5 * t
    w_0 = 1.5 * t3 - 2.5 * t2 + 1.0
    w_1 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
    w_2 = 0.5 * t3 - 0.5 * t2

    return w_m1, w_0, w_1, w_2


def compute_quintic_weights(t: float) -> tuple[float, float, float, float, float, float]:
    """
    Compute quintic interpolation weights.

    The degree-5 Lagrange polynomial through the 6 nearest nodes.
    Weights satisfy partition of unity: sum(w) = 1.

    Args:
        t: Fractional position in [0, 1]

    Returns:
        Tuple of weights (w_{-2}, w_{-1}, w_0, w_1, w_2, w_3)
    """
    t2 = t * t
    t3 = t2 * t
    t4 = t3 * t
    t5 = t4 * t

    # Quintic Lagrange weights for 6-point stencil
    # Based on Lagrange polynomial through points at -2, -1, 0, 1, 2, 3
    w_m2 = (t5 - 5 * t4 + 5 * t3 + 5 * t2 - 6 * t) / (-120)
    w_m1 = (t5 - 4 * t4 - t3 + 16 * t2 - 12 * t) / 24
    w_0 = (t5 - 3 * t4 - 5 * t3 + 15 * t2 + 4 * t - 12) / (-12)
    w_1 = (t5 - 2 * t4 - 7 * t3 + 8 * t2 + 12 * t) / 12
    w_2 = (t5 - t4 - 7 * t3 + t2 + 6 * t) / (-24)
    w_3 = (t5 - 5 * t3 + 4 * t) / 120

    return w_m2, w_m1, w_0, w_1, w_2, w_3


def splat_linear_1d(
    m: NDArray[np.floating],
    x_dest: NDArray[np.floating],
    x_grid: NDArray[np.floating],
    dx: float,
    xmin: float,
    xmax: float,
) -> NDArray[np.floating]:
    """
    Linear (2-point) splatting - adjoint of linear interpolation.

    Each particle at position x_dest scatters its density to two neighboring
    grid points with weights (1-w, w) where w is the fractional position.

    This is the transpose of linear interpolation:
    - Interpolation (gather): φ[i] = (1-w)·φ[j] + w·φ[j+1]
    - Splatting (scatter): m[j] += (1-w)·m[i]; m[j+1] += w·m[i]

    Args:
        m: Source density array, shape (Nx,)
        x_dest: Destination positions, shape (Nx,)
        x_grid: Grid coordinates, shape (Nx,)
        dx: Grid spacing
        xmin, xmax: Domain bounds

    Returns:
        Splat result, shape (Nx,)
    """
    Nx = len(m)
    m_star = np.zeros(Nx)

    # Convert to continuous indices
    pos_cont = (x_dest - xmin) / dx

    # Lower neighbor index
    j = np.floor(pos_cont).astype(int)
    j = np.clip(j, 0, Nx - 2)

    # Weight for upper neighbor
    w = pos_cont - j
    w = np.clip(w, 0, 1)

    # Scatter with atomic accumulation
    np.add.at(m_star, j, m * (1 - w))
    np.add.at(m_star, j + 1, m * w)

    return m_star


def splat_cubic_1d(
    m: NDArray[np.floating],
    x_dest: NDArray[np.floating],
    x_grid: NDArray[np.floating],
    dx: float,
    xmin: float,
    xmax: float,
) -> NDArray[np.floating]:
    """
    Cubic (4-point) splatting - adjoint of Catmull-Rom cubic interpolation.

    Each particle scatters to 4 neighboring grid points using Catmull-Rom
    cubic kernel weights.

    This is the transpose of cubic interpolation:
    - Interpolation: φ[i] = Σ_{k=-1}^{2} w_k · φ[j+k]
    - Splatting: m[j+k] += w_k · m[i] for k = -1, 0, 1, 2

    Note: May produce negative values due to oscillatory cubic kernel.

    Args:
        m: Source density array, shape (Nx,)
        x_dest: Destination positions, shape (Nx,)
        x_grid: Grid coordinates, shape (Nx,)
        dx: Grid spacing
        xmin, xmax: Domain bounds

    Returns:
        Splat result, shape (Nx,)
    """
    Nx = len(m)
    m_star = np.zeros(Nx)

    # Convert to continuous indices
    pos_cont = (x_dest - xmin) / dx

    for i in range(Nx):
        # Base index (floor of position)
        j = int(np.floor(pos_cont[i]))

        # Fractional position
        t = pos_cont[i] - j

        # Compute cubic weights
        w_m1, w_0, w_1, w_2 = compute_cubic_weights(t)
        weights = [w_m1, w_0, w_1, w_2]
        indices = [j - 1, j, j + 1, j + 2]

        # Scatter to 4 neighbors
        for idx, wk in zip(indices, weights, strict=True):
            if 0 <= idx < Nx:
                m_star[idx] += wk * m[i]
            elif idx < 0:
                # Reflect mass back into domain (Neumann BC)
                m_star[0] += wk * m[i]
            else:  # idx >= Nx
                m_star[Nx - 1] += wk * m[i]

    return m_star


def splat_quintic_1d(
    m: NDArray[np.floating],
    x_dest: NDArray[np.floating],
    x_grid: NDArray[np.floating],
    dx: float,
    xmin: float,
    xmax: float,
) -> NDArray[np.floating]:
    """
    Quintic (6-point) splatting - adjoint of quintic interpolation.

    Each particle scatters to 6 neighboring grid points using quintic
    Lagrange weights.

    This is the transpose of quintic interpolation:
    - Interpolation: φ[i] = Σ_{k=-2}^{3} w_k · φ[j+k]
    - Splatting: m[j+k] += w_k · m[i] for k = -2, -1, 0, 1, 2, 3

    Note: May produce negative values due to oscillatory kernel.

    Args:
        m: Source density array, shape (Nx,)
        x_dest: Destination positions, shape (Nx,)
        x_grid: Grid coordinates, shape (Nx,)
        dx: Grid spacing
        xmin, xmax: Domain bounds

    Returns:
        Splat result, shape (Nx,)
    """
    Nx = len(m)
    m_star = np.zeros(Nx)

    # Convert to continuous indices
    pos_cont = (x_dest - xmin) / dx

    for i in range(Nx):
        # Base index (floor of position)
        j = int(np.floor(pos_cont[i]))

        # Fractional position
        t = pos_cont[i] - j

        # Compute quintic weights
        w_m2, w_m1, w_0, w_1, w_2, w_3 = compute_quintic_weights(t)
        weights = [w_m2, w_m1, w_0, w_1, w_2, w_3]
        indices = [j - 2, j - 1, j, j + 1, j + 2, j + 3]

        # Scatter to 6 neighbors
        for idx, wk in zip(indices, weights, strict=True):
            if 0 <= idx < Nx:
                m_star[idx] += wk * m[i]
            elif idx < 0:
                # Reflect mass back into domain (Neumann BC)
                m_star[0] += wk * m[i]
            else:  # idx >= Nx
                m_star[Nx - 1] += wk * m[i]

    return m_star


def splat_1d(
    m: NDArray[np.floating],
    x_dest: NDArray[np.floating],
    x_grid: NDArray[np.floating],
    dx: float,
    xmin: float,
    xmax: float,
    method: str = "linear",
) -> NDArray[np.floating]:
    """
    Dispatch to appropriate splatting method.

    Args:
        m: Source density array
        x_dest: Destination positions
        x_grid: Grid coordinates
        dx: Grid spacing
        xmin, xmax: Domain bounds
        method: Splatting method ('linear', 'cubic', 'quintic')

    Returns:
        Splat result

    Note:
        Transports the MASS ``w * m`` and divides the deposit back by ``w``. The kernels below are pure transposes of
        interpolation and conserve ``sum(m)``; this wrapper is what makes the step conserve the integral. See the
        module docstring for why the two differ.
    """
    measure = quadrature_weights_nd((x_grid,))
    weighted = np.asarray(m, dtype=float) * measure
    if method == "linear":
        deposited = splat_linear_1d(weighted, x_dest, x_grid, dx, xmin, xmax)
    elif method == "cubic":
        deposited = splat_cubic_1d(weighted, x_dest, x_grid, dx, xmin, xmax)
    elif method == "quintic":
        deposited = splat_quintic_1d(weighted, x_dest, x_grid, dx, xmin, xmax)
    else:
        raise ValueError(f"Unknown splatting method: {method}. Use 'linear', 'cubic', or 'quintic'.")
    return deposited / measure


# =============================================================================
# nD Splatting Functions
# =============================================================================


def splat_linear_nd(
    m: NDArray[np.floating],
    x_dest: NDArray[np.floating],
    grid_coordinates: tuple[NDArray[np.floating], ...],
    grid_shape: tuple[int, ...],
    bounds: list[tuple[float, float]],
) -> NDArray[np.floating]:
    """
    Linear (2^d point) splatting for nD problems - adjoint of multilinear interpolation.

    For nD, linear interpolation uses 2^d corner points of the hypercube containing
    the query point. The weights are tensor products of 1D weights.

    Example (2D):
        Interpolation at (x, y) in cell [i,i+1] x [j,j+1]:
        φ(x,y) = (1-wx)(1-wy)·φ[i,j] + wx(1-wy)·φ[i+1,j]
               + (1-wx)wy·φ[i,j+1] + wx·wy·φ[i+1,j+1]

        Splatting (adjoint):
        m[i,j] += (1-wx)(1-wy)·m_src; m[i+1,j] += wx(1-wy)·m_src; etc.

    Args:
        m: Source density array, shape grid_shape (flattened or shaped)
        x_dest: Destination positions, shape (N_points, dimension)
        grid_coordinates: Tuple of 1D coordinate arrays for each dimension
        grid_shape: Shape of the grid (N1, N2, ..., Nd)
        bounds: List of (min, max) tuples for each dimension

    Returns:
        Splat result, same shape as m
    """
    dimension = len(grid_shape)
    N_points = np.prod(grid_shape)

    # Ensure m is flattened for indexing
    m_flat = m.ravel()
    m_star = np.zeros(N_points)

    # Grid spacings
    dx = np.array([(grid_coordinates[d][1] - grid_coordinates[d][0]) for d in range(dimension)])
    xmin = np.array([bounds[d][0] for d in range(dimension)])

    # Reshape x_dest if needed: (N_points,) for 1D -> (N_points, 1)
    if x_dest.ndim == 1 and dimension == 1:
        x_dest = x_dest.reshape(-1, 1)

    # Compute cell indices and weights for all points at once.
    # pos_cont[i, d] = (x_dest[i, d] - xmin[d]) / dx[d]
    pos_cont = (x_dest - xmin) / dx  # (N_points, dimension)

    # Lower corner indices, clamped to valid range
    j_base = np.floor(pos_cont).astype(int)  # (N_points, dimension)
    for d in range(dimension):
        j_base[:, d] = np.clip(j_base[:, d], 0, grid_shape[d] - 2)

    # Interpolation weights, clamped to [0, 1]
    w = np.clip(pos_cont - j_base, 0.0, 1.0)  # (N_points, dimension)

    # Scatter to 2^d corners (loop over corners, not over points)
    for corner in range(1 << dimension):
        # Compute corner indices and weight for all points at once
        corner_indices = j_base.copy()  # (N_points, dimension)
        weight = np.ones(N_points)

        for d in range(dimension):
            if corner & (1 << d):  # Upper corner in dimension d
                corner_indices[:, d] += 1
                weight *= w[:, d]
            else:  # Lower corner
                weight *= 1.0 - w[:, d]

        # Clamp to grid bounds
        for d in range(dimension):
            corner_indices[:, d] = np.clip(corner_indices[:, d], 0, grid_shape[d] - 1)

        # Convert to flat indices and accumulate
        flat_indices = np.ravel_multi_index(corner_indices.T, grid_shape)
        np.add.at(m_star, flat_indices, weight * m_flat)

    return m_star.reshape(grid_shape)


def splat_nd(
    m: NDArray[np.floating],
    x_dest: NDArray[np.floating],
    grid_coordinates: tuple[NDArray[np.floating], ...],
    grid_shape: tuple[int, ...],
    bounds: list[tuple[float, float]],
    method: str = "linear",
) -> NDArray[np.floating]:
    """
    Dispatch to appropriate nD splatting method.

    Args:
        m: Source density array
        x_dest: Destination positions, shape (N_points, dimension)
        grid_coordinates: Tuple of 1D coordinate arrays for each dimension
        grid_shape: Shape of the grid
        bounds: List of (min, max) tuples for each dimension
        method: Splatting method ('linear' only for nD currently)

    Returns:
        Splat result

    Note:
        Cubic and quintic splatting for nD would require tensor products of 1D kernels.
        Currently only linear is supported for nD.

        Transports the MASS ``w * m`` and divides back, exactly as `splat_1d` does; here ``w`` is the outer product of
        the per-axis trapezoid weights, so a corner node owns ``h_x h_y / 4``.
    """
    measure = quadrature_weights_nd(grid_coordinates)
    if method == "linear":
        weighted = np.asarray(m, dtype=float).reshape(grid_shape) * measure
        return splat_linear_nd(weighted, x_dest, grid_coordinates, grid_shape, bounds) / measure
    elif method in ("cubic", "quintic"):
        raise NotImplementedError(
            f"'{method}' splatting not yet implemented for nD. Use 'linear' or implement tensor-product splatting."
        )
    else:
        raise ValueError(f"Unknown splatting method: {method}.")
