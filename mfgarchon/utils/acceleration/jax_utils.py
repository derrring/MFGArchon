"""
JAX utility functions for MFGarchon accelerated solvers.

This module provides common utilities for JAX-based implementations,
including numerical operations and the transfer of an array back to numpy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from . import HAS_JAX

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.types.solver_types import JAXArray
else:
    pass

if HAS_JAX:
    import jax
    import jax.numpy as jnp
    from jax import grad, jacfwd, jacrev, jit
    from jax.lax import cond, scan

    # Through the single owner
    from mfgarchon.utils.acceleration.jax_precision import require_x64

    require_x64("jax_utils (Newton's method needs float64 for tight tolerances)")

else:
    # Dummy implementations for graceful fallback
    jax = None
    jnp = np  # type: ignore[misc]

    def grad(f: Any) -> Any:  # type: ignore[misc]
        return lambda x: x

    def jacfwd(f: Any) -> Any:  # type: ignore[misc]
        return lambda x: x

    def jacrev(f: Any) -> Any:
        return lambda x: x

    def jit(f: Any) -> Any:  # type: ignore[misc]
        return f  # Identity decorator when JAX not available

    def cond(pred: Any, true_fn: Any, false_fn: Any, operand: Any) -> Any:  # type: ignore[misc]
        return true_fn(operand) if pred else false_fn(operand)

    def scan(f: Any, init: Any, xs: Any) -> Any:  # type: ignore[misc]
        return (init, xs)


def ensure_jax_available():
    """Ensure JAX is available, raise error if not."""
    if not HAS_JAX:
        raise ImportError("JAX is required for accelerated solvers. Install with: pip install jax jaxlib")


def from_device(array: Any) -> np.ndarray:
    """Move array from device to numpy."""
    ensure_jax_available()

    if hasattr(array, "__array__"):
        return np.asarray(array)
    return array


def compute_jacobian(
    F: Callable,
    x: np.ndarray,
    original_shape: tuple | None = None,
    mode: str = "forward",
) -> np.ndarray:
    """
    Compute Jacobian of F at x using JAX automatic differentiation.

    This function provides O(1) Jacobian computation via reverse-mode AD,
    replacing the O(N) finite-difference approach.

    Args:
        F: Function F: R^n -> R^m (accepts array, returns array)
        x: Point at which to compute Jacobian (any shape)
        original_shape: Original shape of x (for reshaping)
        mode: 'forward' (jacfwd) or 'reverse' (jacrev)
            - forward: efficient when m >> n (outputs >> inputs)
            - reverse: efficient when n >> m (inputs >> outputs)

    Returns:
        Jacobian matrix J[i,j] = dF_i/dx_j as numpy array

    Example:
        >>> def F(x):
        ...     return x**2 - 2.0
        >>> J = compute_jacobian(F, np.array([1.5]))
        >>> print(J)  # [[3.0]]

    Note:
        For Newton's method solving F(x)=0 with N unknowns,
        this provides O(1) complexity vs O(N) for finite differences.

        The function F must be JAX-compatible (use jax.numpy operations).
        For numpy-based functions, the finite-difference fallback is used.
    """
    ensure_jax_available()

    if original_shape is None:
        original_shape = x.shape

    x_flat = x.flatten()

    # Wrap F to handle flat input/output for JAX
    # Important: Keep everything as JAX arrays inside the tracer
    def F_flat(x_in: JAXArray) -> JAXArray:
        x_reshaped = x_in.reshape(original_shape)
        # Call F with JAX array - F must be JAX-compatible
        result = F(x_reshaped)
        return jnp.asarray(result).flatten()

    # Convert input to JAX array
    x_jax = jnp.asarray(x_flat)

    # Compute Jacobian using JAX autodiff
    if mode == "forward":
        # Forward-mode AD: efficient when outputs >> inputs
        jac_fn = jacfwd(F_flat)
    else:
        # Reverse-mode AD: efficient when inputs >> outputs
        jac_fn = jacrev(F_flat)

    # Compute Jacobian matrix
    J = jac_fn(x_jax)

    # Convert back to numpy
    return np.asarray(J)


def tridiagonal_solve(a: JAXArray, b: JAXArray, c: JAXArray, d: JAXArray) -> JAXArray:
    """
    Solve tridiagonal system using Thomas algorithm.

    Args:
        a: Lower diagonal (size n-1)
        b: Main diagonal (size n)
        c: Upper diagonal (size n-1)
        d: Right-hand side (size n)

    Returns:
        Solution vector
    """
    if HAS_JAX and hasattr(a, "at"):
        # JAX implementation with scan and immutable updates
        return _tridiagonal_solve_jax(a, b, c, d)
    else:
        # Numpy implementation with simple loops
        return _tridiagonal_solve_numpy(a, b, c, d)


@jit
def _tridiagonal_solve_jax(a: JAXArray, b: JAXArray, c: JAXArray, d: JAXArray) -> JAXArray:
    """JAX-specific tridiagonal solver using scan."""
    n = len(b)

    # Pad arrays to same size for vectorization
    a_pad = jnp.concatenate([jnp.array([0.0]), a])
    c_pad = jnp.concatenate([c, jnp.array([0.0])])

    # Forward elimination
    def forward_step(carry, i):
        c_mod, d_mod = carry
        w = a_pad[i] / b[i - 1] if i > 0 else 0.0
        c_new = c_mod.at[i].set(c_pad[i] / (b[i] - w * c_mod[i - 1]) if i > 0 else c_pad[i] / b[i])
        d_new = d_mod.at[i].set((d[i] - w * d_mod[i - 1]) / (b[i] - w * c_mod[i - 1]) if i > 0 else d[i] / b[i])
        return (c_new, d_new), None

    c_mod = jnp.zeros_like(c_pad)
    d_mod = jnp.zeros_like(d)
    (c_mod, d_mod), _ = scan(forward_step, (c_mod, d_mod), jnp.arange(n))

    # Back substitution
    def backward_step(carry, i):
        x = carry
        i_actual = n - 1 - i
        x_new = d_mod[i_actual] - c_mod[i_actual] * x[i_actual + 1] if i_actual < n - 1 else d_mod[i_actual]
        x = x.at[i_actual].set(x_new)
        return x, None

    x = jnp.zeros(n)
    x, _ = scan(backward_step, x, jnp.arange(n))

    return x


def _tridiagonal_solve_numpy(a: JAXArray, b: JAXArray, c: JAXArray, d: JAXArray) -> JAXArray:
    """Numpy-compatible tridiagonal solver using simple loops."""
    n = len(b)

    # Convert to numpy arrays and make copies
    a = np.asarray(a)
    b = np.asarray(b).copy()
    c = np.asarray(c).copy()
    d = np.asarray(d).copy()

    # Forward elimination
    for i in range(1, n):
        w = a[i - 1] / b[i - 1]
        b[i] = b[i] - w * c[i - 1]
        d[i] = d[i] - w * d[i - 1]

    # Back substitution
    x = np.zeros(n)
    x[n - 1] = d[n - 1] / b[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]

    return x


@jit
def compute_hamiltonian(u_x: JAXArray, m: JAXArray, volatility: float) -> JAXArray:
    """
    Compute Hamiltonian for HJB equation.

    Args:
        u_x: Spatial derivative of value function
        m: Density function
        volatility: SDE volatility σ; not read by this function

    Returns:
        Hamiltonian value
    """
    # H(x, p, m) = (1/2) * p^2 + interaction_term(x, m)
    kinetic_term = 0.5 * u_x**2

    # Simple interaction term (can be customized)
    interaction_term = jnp.log(m + 1e-8)  # Logarithmic interaction

    return kinetic_term + interaction_term


@jit
def compute_optimal_control(u_x: JAXArray) -> JAXArray:
    """
    Compute optimal control from value function gradient.

    Args:
        u_x: Spatial derivative of value function

    Returns:
        Optimal control
    """
    return -u_x  # For quadratic cost


@jit
def adaptive_time_step(
    error: float,
    dt: float,
    tolerance: float = 1e-6,
    safety_factor: float = 0.9,
    max_factor: float = 2.0,
    min_factor: float = 0.1,
) -> float:
    """
    Compute adaptive time step based on error estimate.

    Args:
        error: Current error estimate
        dt: Current time step
        tolerance: Target tolerance
        safety_factor: Safety factor for step size adjustment
        max_factor: Maximum increase factor
        min_factor: Minimum decrease factor

    Returns:
        New time step
    """
    if error == 0:
        factor: Any = max_factor
    else:
        factor = safety_factor * jnp.power(tolerance / error, 0.2)

    factor = jnp.clip(factor, min_factor, max_factor)
    return float(dt * factor)


# Export utility functions
__all__ = [
    "adaptive_time_step",
    "compute_hamiltonian",
    "compute_jacobian",
    "compute_optimal_control",
    "ensure_jax_available",
    "from_device",
    "tridiagonal_solve",
]
