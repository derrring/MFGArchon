"""
Implicit diffusion steps of the semi-Lagrangian solvers.

The diffusion equation solved is:
    ∂u/∂t = σ²/2 Δu

by an implicit theta-step along each axis, one after the other (`adi_diffusion_step`), Crank-Nicolson unless the solver's
``diffusion_theta`` says otherwise.

For a full tensor volatility S, with covariance C = S Sᵀ and D = C/2, the diagonal terms are implicit and the cross
terms explicit:
    u^{n+1} = ADI_solve(u^n + dt * Σ_{i<j} C_ij ∂²u/∂x_i∂x_j)
so with theta below 1 the cross terms put a limit on dt that the diagonal ones do not have. Nothing here checks it.
"""

from __future__ import annotations

import numbers

import numpy as np
from scipy.linalg import solve_banded

from mfgarchon.geometry.boundary.enforcement import enforce_periodic_value_nd
from mfgarchon.utils.numerical.implicit_diffusion import cn_alpha, neumann_cn_step
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility, validate_symmetric_psd

#: The theta both halves of the SL pair take unless asked otherwise: Crank-Nicolson. It is second order in time, and
#: keeps a non-negative field non-negative only up to a diffusion number (``positivity_edge``: 3/2 here, further on
#: small grids). Backward Euler, theta = 1, keeps it at every step and is first order. No linear scheme does both
#: (Bolley & Crouzeix, RAIRO Anal. Numer. 12(3), 1978, Theorems 1 and 3). Which matters more is the user's choice:
#: ``HJBSemiLagrangianSolver(diffusion_theta=...)``, which the pair factory hands to the FP half.
DEFAULT_DIFFUSION_THETA = 0.5


def positivity_edge(theta: float) -> float:
    """The diffusion number D dt / dx^2 up to which a theta-step keeps every non-negative field non-negative.

    On an infinite grid the step's interior diagonal entry is non-negative exactly when sqrt(1 + 4 theta alpha) <= 1
    / (1 - theta), so the edge is (2 - theta) / (4 (1 - theta)^2): 3/2 for Crank-Nicolson, none for backward Euler. A
    small grid holds longer, the more so as theta approaches 1. Bolley & Crouzeix's Theorem 2 guarantees 1 / (2 (1 -
    theta)), a sufficient bound for every M-matrix.
    """
    if theta >= 1.0:
        return float("inf")
    return (2.0 - theta) / (4.0 * (1.0 - theta) ** 2)


def check_diffusion_theta(theta: float) -> float:
    """Return ``theta`` if it is in [1/2, 1]; below 1/2 the theta-step is not unconditionally stable."""
    if isinstance(theta, bool) or not isinstance(theta, numbers.Real):
        raise TypeError(f"diffusion_theta must be a real number in [0.5, 1]; got {theta!r}")
    theta = float(theta)
    if not 0.5 <= theta <= 1.0:
        raise ValueError(
            f"diffusion_theta must be in [0.5, 1] (0.5 Crank-Nicolson, 1 backward Euler); got {theta}. Below 0.5 "
            "the diffusion step is not unconditionally stable."
        )
    return theta


def adi_diffusion_step(
    u: np.ndarray,
    dt: float,
    volatility: float | np.ndarray,
    spacing: np.ndarray,
    bc_types: tuple[str, ...],
    theta: float,
) -> np.ndarray:
    """One diffusion step of length ``dt`` on a grid of any dimension, for both halves of the semi-Lagrangian pair.

    Each axis runs its own theta-step over the whole dt, one after the other. The second differences along the axes
    commute where the coefficients are constant, so this splits a diagonal diffusion without an error of its own; dt/d
    an axis would apply 1/d of the diffusion. The cross terms of a full tensor are added first, explicitly.

    Args:
        u: The field, of the grid's shape
        dt: Length of the step
        volatility: sigma, one number, or a constant (d, d) tensor S: the symmetric positive semidefinite
            standard-deviation matrix, and neither the covariance nor a Cholesky factor
        spacing: The grid's spacing on each axis
        bc_types: 'neumann' or 'periodic' on each axis. On a periodic axis the last entry is the first node again
        theta: 0.5 is Crank-Nicolson, 1 backward Euler (see ``DEFAULT_DIFFUSION_THETA``)

    Returns:
        The field at the other end of the step, of the same shape
    """
    if "periodic" in bc_types:
        # The two ends of a periodic axis are one value, which a caller may have computed twice
        u = u.copy()
        for axis, bc_type in enumerate(bc_types):
            if bc_type == "periodic":
                enforce_periodic_value_nd(u, axis=axis)

    if np.ndim(volatility) == 2:
        validate_symmetric_psd(volatility, name="adi_diffusion_step sigma tensor")
        covariance = 2.0 * diffusion_from_volatility(volatility, kind="tensor")  # C = S S^T = 2D
        u = apply_cross_diffusion_explicit(u, covariance, dt, spacing)
        sigma = np.sqrt(np.diag(covariance))
    else:
        sigma = np.full(u.ndim, float(volatility))

    for axis, bc_type in enumerate(bc_types):
        lines = np.moveaxis(u, axis, 0)
        columns = lines.reshape(len(lines), -1)
        # A theta-step is a backward Euler step w of length theta dt, and u + (w - u) / theta
        if bc_type == "periodic":
            solved = _periodic_backward_euler(columns[:-1], cn_alpha(theta * dt, sigma[axis], spacing[axis]))
            solved = np.concatenate([solved, solved[:1]])
        else:
            # A mirrored wall: second order, and it keeps the trapezoid mass of a density
            solved = neumann_cn_step(columns, theta * dt, sigma[axis], spacing[axis], treatment="mirror", theta=1.0)
        u = np.moveaxis((columns + (solved - columns) / theta).reshape(lines.shape), 0, axis)
    return u


def _periodic_backward_euler(u: np.ndarray, alpha: float) -> np.ndarray:
    """A backward Euler step of each column at the diffusion number ``alpha``, the last row's neighbour being the first.

    The matrix is tridiagonal with two corner entries, which Sherman-Morrison turns into tridiagonal solves.
    """
    main, off, n = 1.0 + 2.0 * alpha, -alpha, len(u)
    if n == 1:  # the node is its own neighbour
        return u
    # A = T + a b^T with a = (-main, 0, ..., 0, off) and b = (1, 0, ..., 0, -off / main)
    bands = np.array([np.full(n, off), np.full(n, main), np.full(n, off)])
    bands[1, 0] += main
    bands[1, -1] += off**2 / main
    a = np.zeros((n, 1))
    a[0], a[-1] = -main, off
    solved = solve_banded((1, 1), bands, np.hstack([u, a]), check_finite=False)  # as in `neumann_cn_step`
    along_b = solved[0] - off / main * solved[-1]
    return solved[:, :-1] - solved[:, -1:] * (along_b[:-1] / (1.0 + along_b[-1]))


def apply_cross_diffusion_explicit(
    U: np.ndarray,
    sigma_tensor: np.ndarray,
    dt: float,
    spacing: np.ndarray,
) -> np.ndarray:
    """
    Add the cross-derivative diffusion terms, explicitly.

    With C = S Sᵀ = 2D the operator is

        sum_{i,j} D_ij d^2u/dx_i dx_j = sum_i (C_ii/2) d^2u/dx_i^2 + sum_{i<j} C_ij d^2u/dx_i dx_j

    whose first sum is the axis sweeps' and whose second is added here, as dt * C_ij * d^2u/dx_i dx_j per pair i < j.
    The symmetry's factor 2 cancels the 1/2 in D_ij.

    Args:
        U: Solution array, shape (N1, N2, ..., Nd)
        sigma_tensor: The covariance C, shape (d, d)
        dt: Time step size
        spacing: Grid spacing in each dimension

    Returns:
        Updated solution with cross-diffusion terms added
    """
    U_new = U.copy()
    d = U.ndim

    for i in range(d):
        for j in range(i + 1, d):
            sigma_ij = sigma_tensor[i, j]
            if abs(sigma_ij) < 1e-14:
                continue

            dx_i = spacing[i]
            dx_j = spacing[j]

            mixed_deriv = compute_mixed_derivative(U, i, j, dx_i, dx_j)

            U_new += dt * sigma_ij * mixed_deriv

    return U_new


def compute_mixed_derivative(
    U: np.ndarray,
    axis_i: int,
    axis_j: int,
    dx_i: float,
    dx_j: float,
) -> np.ndarray:
    """
    Mixed partial derivative ∂²u/∂x_i∂x_j, by central differences:
        ∂²u/∂x_i∂x_j ≈ (u_{+i,+j} - u_{+i,-j} - u_{-i,+j} + u_{-i,-j}) / (4*dx_i*dx_j)

    It is zero at the first and last node of either axis: the value a no-flux wall gives where the normal derivative
    vanishes all along it, and not a periodic axis's (#2504).

    Args:
        U: Solution array
        axis_i, axis_j: Axes for the mixed derivative
        dx_i, dx_j: Grid spacings

    Returns:
        Mixed derivative array, same shape as U
    """
    ndim = U.ndim
    result = np.zeros_like(U)

    interior_slice = [slice(None)] * ndim
    interior_slice[axis_i] = slice(1, -1)
    interior_slice[axis_j] = slice(1, -1)

    # u_{+i, +j}
    slice_pp = [slice(None)] * ndim
    slice_pp[axis_i] = slice(2, None)
    slice_pp[axis_j] = slice(2, None)

    # u_{+i, -j}
    slice_pm = [slice(None)] * ndim
    slice_pm[axis_i] = slice(2, None)
    slice_pm[axis_j] = slice(None, -2)

    # u_{-i, +j}
    slice_mp = [slice(None)] * ndim
    slice_mp[axis_i] = slice(None, -2)
    slice_mp[axis_j] = slice(2, None)

    # u_{-i, -j}
    slice_mm = [slice(None)] * ndim
    slice_mm[axis_i] = slice(None, -2)
    slice_mm[axis_j] = slice(None, -2)

    result[tuple(interior_slice)] = (
        U[tuple(slice_pp)] - U[tuple(slice_pm)] - U[tuple(slice_mp)] + U[tuple(slice_mm)]
    ) / (4.0 * dx_i * dx_j)

    return result
