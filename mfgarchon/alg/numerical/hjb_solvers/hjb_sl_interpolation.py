"""
Interpolation of the value function at the feet of the semi-Lagrangian HJB steps.

`sl_backend` names the interpolant for a method:
- 1D: linear, or the monotone cubic Hermite interpolant (PCHIP) for "cubic", which is C¹ and not a C² spline
- nD: ``scipy.interpolate.RegularGridInterpolator`` (linear, slinear, nearest, cubic, quintic)

Functions:
    interpolate_value_1d, interpolate_value_nd: one query point
    interpolate_value_rbf_fallback, interpolate_nearest_neighbor: what the solver falls back on, in this order, where
    interpolate_value_nd raises
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator, interp1d

from mfgarchon.utils.mfg_logging import get_logger

logger = get_logger(__name__)


def interpolate_value_1d(
    U_values: np.ndarray,
    x_query: float,
    x_grid: np.ndarray,
    method: str = "linear",
    xmin: float | None = None,
    xmax: float | None = None,
    use_jax: bool = False,
    jax_interpolate_fn: Any | None = None,
) -> float:
    """
    Interpolate value function at query point for 1D problems.

    Args:
        U_values: Value function on grid, shape (Nx,)
        x_query: Query point for interpolation (scalar)
        x_grid: 1D spatial grid points
        method: Interpolation method: 'cubic' for PCHIP; any other is linear
        xmin: Domain minimum. At or below it the value is the first node's.
        xmax: Domain maximum. At or above it the value is the last node's.
        use_jax: Whether to use JAX acceleration
        jax_interpolate_fn: JAX interpolation function if available

    Returns:
        Interpolated value at query point, or the nearest node's where the interpolant raises
    """
    x_query_scalar = float(x_query) if np.ndim(x_query) > 0 else x_query

    if use_jax and jax_interpolate_fn is not None and method == "linear":
        return float(jax_interpolate_fn(x_grid, U_values, x_query_scalar))

    if xmin is None:
        xmin = x_grid[0]
    if xmax is None:
        xmax = x_grid[-1]

    if x_query_scalar <= xmin:
        return float(U_values[0])
    if x_query_scalar >= xmax:
        return float(U_values[-1])

    try:
        if sl_backend(method, 1, monotone_required=False) == "pchip":
            interpolator = PchipInterpolator(
                x_grid,
                U_values,
                extrapolate=False,  # the guard above has returned outside the bounds
            )
        else:
            interpolator = interp1d(
                x_grid,
                U_values,
                kind="linear",
                bounds_error=False,
                fill_value="extrapolate",
            )

        return float(interpolator(x_query_scalar))

    except Exception as e:
        logger.debug(f"1D interpolation failed at x={x_query_scalar}: {e}")
        idx = np.argmin(np.abs(x_grid - x_query_scalar))
        return float(U_values[idx])


def interpolate_value_nd(
    U_values: np.ndarray,
    x_query: np.ndarray,
    grid_coordinates: tuple[np.ndarray, ...],
    grid_shape: tuple[int, ...],
    method: str = "linear",
) -> float:
    """
    Interpolate value function at query point for nD problems.

    A query point outside the grid is extrapolated.

    Args:
        U_values: Value function on grid, shape matching grid_shape
        x_query: Query point, shape (dimension,)
        grid_coordinates: Tuple of 1D coordinate arrays for each dimension
        grid_shape: Shape of the grid (N1, N2, ..., Nd)
        method: Interpolation method ('linear', 'cubic', 'quintic', 'nearest', 'slinear')

    Returns:
        Interpolated value at query point

    Raises:
        ValueError: If the query point has the wrong length, or an axis has too few points for the method
    """
    dimension = len(grid_shape)
    x_query_vec = np.atleast_1d(x_query)

    if len(x_query_vec) != dimension:
        raise ValueError(f"Query point must have {dimension} coordinates, got {len(x_query_vec)}")

    if U_values.ndim == 1:
        U_values_reshaped = U_values.reshape(grid_shape)
    else:
        U_values_reshaped = U_values

    interp_method = sl_backend(method, len(grid_shape), monotone_required=False)

    interpolator = RegularGridInterpolator(
        grid_coordinates,
        U_values_reshaped,
        method=interp_method,
        bounds_error=False,
        fill_value=None,  # extrapolate outside the grid
    )

    result = interpolator(x_query_vec.reshape(1, -1))
    return float(result[0])


# The methods each dimension implements. The two paths of this module differ:
#
#   1D  `interpolate_value_1d` recognises "linear" and "cubic", and returns linear for any other name.
#   nD  `interpolate_value_nd` hands the name to RegularGridInterpolator, which raises on an axis with too few points.
#
# A caller asks `honoured_methods` first, so that no name is accepted and replaced.
HONOURED_METHODS_1D = frozenset({"linear", "cubic"})
HONOURED_METHODS_ND = frozenset({"linear", "slinear", "nearest", "cubic", "quintic"})

# The fewest points per axis at which each method is what it names.
#
#   nD: RegularGridInterpolator raises below these. They hold for ``bounds_error=False, fill_value=None``, which this
#   module passes.
#   1D: PchipInterpolator does not raise on 2 points: it returns the linear value, so "cubic" needs 3.
MIN_POINTS_PER_AXIS_ND = {"linear": 1, "slinear": 2, "nearest": 1, "cubic": 4, "quintic": 6}
MIN_POINTS_PER_AXIS_1D = {"linear": 2, "cubic": 3}


def sl_backend(method: str, dimension: int, *, monotone_required: bool) -> str:
    """The interpolant ``method`` means at ``dimension``.

    One solve can interpolate on two paths, since an unsplit step sweeps in one batch and a sub-step node by node,
    so both ask here.

    ``monotone_required``: the caller's scheme needs an interpolant that keeps the data's monotonicity, as
    ``diffusion_method='stochastic'`` does. Then, in nD, "cubic" and "quintic" are PCHIP and every other method is
    linear.

    In 1D "cubic" is always PCHIP, since a cubic spline overshoots at a steep front and the solve can blow up on it, and
    every other method is linear.

    Returns ``"linear"``, ``"pchip"``, or a ``RegularGridInterpolator`` method name. It names the interpolant and
    not what happens outside the grid, where the callers differ: they fold a foot into the domain first.
    """
    if dimension == 1:
        return "pchip" if method == "cubic" else "linear"
    if monotone_required:
        # "nearest" and "slinear" become linear here, which the caller has to disclose
        return "pchip" if method in ("cubic", "quintic") else "linear"
    return method


def honoured_methods(dimension: int) -> frozenset[str]:
    """The interpolation methods this module honours at ``dimension``."""
    return HONOURED_METHODS_1D if dimension == 1 else HONOURED_METHODS_ND


def min_points_per_axis(method: str, dimension: int) -> int:
    """Smallest per-axis point count at which ``method`` is honoured at ``dimension``."""
    table = MIN_POINTS_PER_AXIS_1D if dimension == 1 else MIN_POINTS_PER_AXIS_ND
    return table.get(method, 1)


def interpolate_value_rbf_fallback(
    U_values: np.ndarray,
    x_query: np.ndarray,
    grid_coordinates: tuple[np.ndarray, ...],
    grid_shape: tuple[int, ...],
    rbf_kernel: str = "thin_plate_spline",
) -> float:
    """
    RBF interpolation through every node of the grid.

    Args:
        U_values: Value function on grid
        x_query: Query point, shape (dimension,)
        grid_coordinates: Tuple of 1D coordinate arrays for each dimension
        grid_shape: Shape of the grid
        rbf_kernel: A kernel of scipy's RBFInterpolator that needs no shape parameter, such as 'thin_plate_spline'.
        'multiquadric' and 'gaussian' need one, which is not passed, and raise.

    Returns:
        Interpolated value at query point

    Raises:
        Whatever RBFInterpolator raises
    """
    from scipy.interpolate import RBFInterpolator

    x_query_vec = np.atleast_1d(x_query)

    mesh_grids = np.meshgrid(*grid_coordinates, indexing="ij")
    grid_points = np.stack([g.ravel() for g in mesh_grids], axis=1)

    if U_values.ndim == 1:
        U_flat = U_values
    else:
        U_flat = U_values.ravel()

    rbf = RBFInterpolator(grid_points, U_flat, kernel=rbf_kernel)
    result = rbf(x_query_vec.reshape(1, -1))

    logger.debug(f"RBF fallback successful at x={x_query}")
    return float(result[0])


def interpolate_nearest_neighbor(
    U_values: np.ndarray,
    x_query: np.ndarray,
    grid_coordinates: tuple[np.ndarray, ...],
    grid_shape: tuple[int, ...],
) -> float:
    """
    The value at the nearest grid point.

    Args:
        U_values: Value function on grid
        x_query: Query point, shape (dimension,)
        grid_coordinates: Tuple of 1D coordinate arrays for each dimension
        grid_shape: Shape of the grid

    Returns:
        Value at nearest grid point
    """
    dimension = len(grid_shape)
    x_query_vec = np.atleast_1d(x_query)

    multi_idx = []
    for d in range(dimension):
        distances = np.abs(grid_coordinates[d] - x_query_vec[d])
        nearest_idx = np.argmin(distances)
        multi_idx.append(nearest_idx)

    if U_values.ndim == 1:
        flat_idx = 0
        stride = 1
        for d in range(dimension - 1, -1, -1):
            flat_idx += multi_idx[d] * stride
            stride *= grid_shape[d]
        return float(U_values[flat_idx])
    else:
        return float(U_values[tuple(multi_idx)])
