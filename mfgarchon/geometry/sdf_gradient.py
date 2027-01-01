"""
Gradient and outward unit normal of a signed distance function, by the central differences of
``mfgarchon.utils.numerical.function_gradient`` or by the geometry's own analytical gradient.

The convention is phi > 0 outside the domain, so grad(phi) points outward and the normal is n = grad(phi) /
|grad(phi)|.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from mfgarchon.types.callable_protocols import read_region
from mfgarchon.utils.numerical.function_gradient import function_gradient

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


@runtime_checkable
class HasAnalyticalGradient(Protocol):
    """Protocol for objects that can provide analytical SDF gradient."""

    def signed_distance_gradient(self, points: NDArray) -> NDArray:
        """Analytical gradient of signed distance function."""
        ...


def outward_normal_from_sdf(
    sdf: Callable[..., NDArray | float],
    points: NDArray,
    eps: float = 1e-6,
    adaptive_eps: bool = False,
) -> NDArray:
    """
    Compute outward unit normal from SDF gradient.

    The SDF convention is phi > 0 outside the domain, so grad(phi)
    points outward. This function normalizes the gradient to unit length.

    Args:
        sdf: Signed distance function
            Convention: phi < 0 inside, phi > 0 outside, phi = 0 on boundary
        points: Evaluation points, shape (d,) or (n, d)
        eps: Finite difference step size
        adaptive_eps: Scale eps by coordinate magnitude

    Returns:
        Unit outward normal vectors, same shape as points

    Example:
        >>> # Circle SDF: x is a coordinate tuple
        >>> def circle_sdf(x):
        ...     return np.sqrt(x[0] ** 2 + x[1] ** 2) - 1.0
        >>> normals = outward_normal_from_sdf(circle_sdf, boundary_points)
    """
    return _unit_normal(
        function_gradient(_region_at_rows(sdf, points, "sdf"), points, eps=eps, adaptive_eps=adaptive_eps), points
    )


def _region_at_rows(sdf: Callable[..., NDArray | float], points: NDArray, role: str) -> Callable[[NDArray], NDArray]:
    """``sdf`` as `function_gradient` evaluates it, on the ``(n, d)`` rows it builds: at one point where ``points`` is
    one, of shape ``(d,)``, so a body is handed a point as a tuple of scalars (#2875)."""
    if np.ndim(points) == 1:
        return lambda rows: read_region(sdf, rows[0], role=role, one_point=True)
    return lambda rows: read_region(sdf, rows, role=role, moving=True)


def geometry_outward_normal(signed_distance: Callable[..., NDArray], points: NDArray, eps: float = 1e-6) -> NDArray:
    """The outward normal from a geometry's own ``signed_distance`` method, which takes points as an array by the
    ``ImplicitGeometry`` contract, on a subclass a user wrote as well as on the library's."""
    return _unit_normal(function_gradient(signed_distance, points, eps=eps), points)


def _unit_normal(grad: NDArray, points: NDArray) -> NDArray:
    """``grad`` at unit length. Where it vanishes, one point is refused, and a row among others keeps the normal 0."""
    if grad.ndim == 1:
        norm = np.linalg.norm(grad)
        if norm < 1e-12:
            raise ValueError(
                f"no outward normal at {np.asarray(points).tolist()}: the gradient of the signed distance is zero there, "
                "as where several boundary points are equally near (the centre of a ball, the middle of a strip) or where "
                "two bodies touch."
            )
        return grad / norm
    else:
        norms = np.linalg.norm(grad, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)  # Avoid division by zero
        return grad / norms


def sdf_gradient_with_analytical_fallback(
    geometry: HasAnalyticalGradient | object,
    points: NDArray,
    sdf_func: Callable[..., NDArray] | None = None,
    eps: float = 1e-6,
) -> NDArray:
    """
    Compute SDF gradient, preferring analytical method if available.

    This function first tries to use the geometry's analytical gradient
    method (if it exists), falling back to numerical finite differences.

    Args:
        geometry: Geometry object, may have signed_distance_gradient method
        points: Evaluation points, shape (n, d)
        sdf_func: SDF function for numerical fallback, reading x as a coordinate tuple
            (if None, uses geometry.signed_distance, which takes points as an array)
        eps: Finite difference step size for fallback

    Returns:
        Gradient vectors, shape (n, d)

    Example:
        >>> grad = sdf_gradient_with_analytical_fallback(
        ...     geometry=my_implicit_domain,
        ...     points=boundary_points,
        ... )
    """
    # Try analytical gradient first (from collocation.py pattern)
    if isinstance(geometry, HasAnalyticalGradient):
        try:
            return geometry.signed_distance_gradient(points)
        except (AttributeError, NotImplementedError):
            pass

    # Fallback to numerical
    if sdf_func is not None:
        return function_gradient(_region_at_rows(sdf_func, points, "sdf_func"), points, eps=eps)
    else:
        # ImplicitGeometry guarantees signed_distance(); getattr serves a geometry that is not one
        from mfgarchon.geometry.base import ImplicitGeometry

        if isinstance(geometry, ImplicitGeometry):
            sdf_func = geometry.signed_distance
        else:
            # A geometry that carries its SDF as an attribute
            sdf_candidate = getattr(geometry, "signed_distance", None)
            if not callable(sdf_candidate):
                sdf_candidate = getattr(geometry, "sdf", None)
            if callable(sdf_candidate):
                sdf_func = sdf_candidate
            else:
                raise ValueError(
                    f"No SDF function provided and {type(geometry).__name__} "
                    f"does not implement ImplicitGeometry or have signed_distance/sdf method"
                )

    return function_gradient(sdf_func, points, eps=eps)
