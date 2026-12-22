"""
Pointwise gradient of a callable by central differences: df/dx_i = (f(x + e e_i) - f(x - e e_i)) / (2 e).

It differentiates a function at given points, where the operators in ``mfgarchon.operators`` differentiate a field on a
grid. It knows no geometry; the normals of a signed distance function are ``mfgarchon.geometry.sdf_gradient``'s (#662).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


def function_gradient(
    func: Callable[[NDArray], NDArray | float],
    points: NDArray,
    eps: float = 1e-6,
    adaptive_eps: bool = False,
) -> NDArray:
    """
    Compute gradient of scalar function at given points via central differences.

    This is the canonical implementation for pointwise function gradient,
    consolidating previous duplicates in boundary/types.py, collocation.py,
    and applicator_implicit.py.

    Args:
        func: Scalar function f: R^d -> R
            - Single point: func(x) -> float, where x has shape (d,)
            - Batch: func(points) -> array, where points has shape (n, d)
        points: Evaluation points
            - Single point: shape (d,)
            - Batch: shape (n, d)
        eps: Base finite difference step size (default 1e-6)
        adaptive_eps: If True, scale eps by coordinate magnitude for
            numerical stability across different scales

    Returns:
        Gradient vectors, same shape as points:
            - Single point: shape (d,)
            - Batch: shape (n, d)

    Example:
        >>> # Single point
        >>> def sphere_sdf(x):
        ...     return np.linalg.norm(x) - 1.0
        >>> grad = function_gradient(sphere_sdf, np.array([1.0, 0.0, 0.0]))
        >>> print(grad)  # [1, 0, 0] (outward normal)

        >>> # Batch of points
        >>> points = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        >>> grads = function_gradient(sphere_sdf, points)

    Note:
        For SDF functions, the gradient points in the direction of steepest
        increase (outward from the surface). Use outward_normal_from_sdf()
        to get unit normals.
    """
    points = np.asarray(points, dtype=np.float64)
    is_single_point = points.ndim == 1

    # Ensure 2D for uniform processing
    if is_single_point:
        points = points.reshape(1, -1)

    n_points, dim = points.shape
    grad = np.zeros((n_points, dim), dtype=np.float64)

    for d in range(dim):
        # Compute epsilon for this dimension
        if adaptive_eps:
            # Scale by coordinate magnitude (from boundary/types.py)
            coord_scale = np.abs(points[:, d])
            eps_d = eps * np.maximum(coord_scale, 1.0)
        else:
            eps_d = eps

        # Perturb in dimension d
        points_plus = points.copy()
        points_minus = points.copy()

        if adaptive_eps:
            points_plus[:, d] += eps_d
            points_minus[:, d] -= eps_d
            # Central difference with varying step
            f_plus = _eval_func(func, points_plus)
            f_minus = _eval_func(func, points_minus)
            grad[:, d] = (f_plus - f_minus) / (2 * eps_d)
        else:
            points_plus[:, d] += eps
            points_minus[:, d] -= eps
            f_plus = _eval_func(func, points_plus)
            f_minus = _eval_func(func, points_minus)
            grad[:, d] = (f_plus - f_minus) / (2 * eps)

    # Validate output
    if not np.all(np.isfinite(grad)):
        raise ValueError("Function returned non-finite values during gradient computation")

    # Return in original shape
    if is_single_point:
        return grad[0]
    return grad


def _eval_func(
    func: Callable[[NDArray], NDArray | float],
    points: NDArray,
) -> NDArray:
    """
    Evaluate function, handling both single-point and batch interfaces.

    Args:
        func: Function to evaluate
        points: Points array, shape (n, d)

    Returns:
        Function values, shape (n,)
    """
    result = func(points)
    result = np.asarray(result, dtype=np.float64)

    # Handle scalar return from batch input
    if result.ndim == 0:
        result = result.reshape(1)

    return result.ravel()
