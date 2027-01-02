"""
The diffusion step of the semi-Lagrangian solvers.

It solves, on a grid and over one step,
    ∂u/∂t = σ²/2 Δu,
by an `ImplicitDiffusion` scheme along each axis, one after the other (`adi_diffusion_step`).

For a full tensor volatility S, with covariance C = S Sᵀ and D = C/2, the diagonal terms are implicit and the cross
terms explicit:
    u^{n+1} = (the axes' steps)(u^n + dt * Σ_{i<j} C_ij ∂²u/∂x_i∂x_j)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import factorial, isclose, sqrt

import numpy as np
from scipy.linalg import solve_banded

from mfgarchon.geometry.boundary.enforcement import enforce_periodic_value_nd
from mfgarchon.utils.numerical.implicit_diffusion import cn_alpha, neumann_cn_step
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility, validate_symmetric_psd
from mfgarchon.utils.validation.functions import LIBRARY


@dataclass(frozen=True, repr=False)
class ImplicitDiffusion:
    """A scheme for the diffusion step of the semi-Lagrangian solvers, by its numbers.

    One step of length dt for u' = A u, with A the second difference along an axis times D = σ²/2, is

        w_0 = u,    (I - γ_i dt A) w_i = w_{i-1},    u(t + dt) = Σ c_i w_i,

    with ``solves`` = (γ_1, ..., γ_s) and ``weights`` = (c_0, ..., c_s). It multiplies an eigenvector of A by R(z), z being
    dt times the eigenvalue, and every R with poles 1/γ_i and a numerator of degree s or less is one of these. A
    diagonally implicit Runge-Kutta scheme without a zero on its diagonal is one too, by its R.

    Refused are weights that do not add up to 1, which would move a constant, and numbers with Σ c_i (γ_1 + ... + γ_i) ≠ 1,
    which would solve another diffusion. Nothing is refused for its stability: the solvers warn of a step past the largest
    diffusion number at which no wave grows. ``repr`` says that number, the order in time, and R(-∞), what a long step
    leaves of the grid's shortest wave.

    Attributes:
        solves: γ_1, ..., γ_s
        weights: c_0, ..., c_s, one more than ``solves``
    """

    solves: tuple[float, ...]
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        solves, weights = np.asarray(self.solves, dtype=float), np.asarray(self.weights, dtype=float)
        if solves.ndim != 1 or len(solves) == 0 or weights.shape != (len(solves) + 1,):
            raise ValueError(
                f"ImplicitDiffusion takes solves=(g_1, ..., g_s) and one more weight, weights=(c_0, ..., c_s); got "
                f"solves={self.solves!r} and weights={self.weights!r}"
            )
        object.__setattr__(self, "solves", tuple(solves.tolist()))
        object.__setattr__(self, "weights", tuple(weights.tolist()))
        typed = 1e-9 * (1 + np.abs(weights).sum()) * (1 + np.abs(solves).sum())  # numbers of ten digits pass
        total, rate = self._series[:2]
        if not isclose(total, 1, rel_tol=0, abs_tol=typed):  # refuses NaN too
            raise ValueError(
                f"ImplicitDiffusion: the weights add up to {total:.12g}, not to 1, so a constant would move"
            )
        if not isclose(rate, 1, rel_tol=0, abs_tol=typed):
            raise ValueError(
                f"ImplicitDiffusion: with these solves and weights the sum of c_i (g_1 + ... + g_i) is {rate:.12g}, not 1, "
                f"so the step would diffuse {rate:.12g} times as much as the volatility says"
            )

    @classmethod
    def theta(cls, theta: float) -> ImplicitDiffusion:
        """The theta scheme (I - θ dt A) u(t + dt) = (I + (1 - θ) dt A) u, for θ ≠ 0. Crank-Nicolson is 1/2, and backward
        Euler 1. Below 1/2 waves grow past D dt / h² = 1 / (2 (1 - 2θ))."""
        if theta == 0:
            raise ValueError("ImplicitDiffusion.theta takes theta != 0: at 0 the step is explicit, and solves nothing")
        theta = float(theta)
        return cls(solves=(theta,), weights=(1 - 1 / theta, 1 / theta))

    def factor(self, z: np.ndarray) -> np.ndarray:
        """R(z)."""
        term = np.ones_like(z, dtype=float)
        total = self.weights[0] * term
        for g, c in zip(self.solves, self.weights[1:], strict=True):
            term = term / (1 - g * z)
            total = total + c * term
        return total

    @property
    def _series(self) -> list[float]:
        """The coefficients of R's power series at 0, two more than there are solves: the order is at most one more."""
        term = [1.0] + [0.0] * (len(self.solves) + 2)
        total = [self.weights[0] * a for a in term]
        for g, c in zip(self.solves, self.weights[1:], strict=True):
            for k in range(1, len(term)):  # over 1 - g z
                term[k] += g * term[k - 1]
            total = [a + c * b for a, b in zip(total, term, strict=True)]
        return total

    @cached_property
    def largest_number(self) -> float:
        """The largest diffusion number D dt / h² at which no wave grows: |R| ≤ 1 from 0 down to -4 D dt / h², which is the
        shortest wave's z. Infinite for a scheme that is stable at every step."""
        p, q = np.poly1d([self.weights[0]]), np.poly1d([1.0])  # R = p / q
        for g, c in zip(self.solves, self.weights[1:], strict=True):
            p, q = p * np.poly1d([-g, 1.0]) + c, q * np.poly1d([-g, 1.0])
        # |R| passes 1 at a real root of p - q or p + q only. The first has the root 0, which is divided out.
        roots = np.concatenate([np.roots((p - q).coeffs[:-1]), (p + q).roots])
        ones = np.sort(roots[(roots.imag == 0) & (roots.real < 0)].real)[::-1]
        between = np.append((ones[:-1] + ones[1:]) / 2, 2 * ones[-1:])
        grows = np.abs(self.factor(between)) > 1 + 1e-12
        return float(-ones[np.argmax(grows)] / 4) if grows.any() else float("inf")

    def __repr__(self) -> str:
        order = (
            next(k for k, a in enumerate([*self._series, np.inf]) if not isclose(a, 1 / factorial(k), abs_tol=1e-9)) - 1
        )
        left = sum(c for i, c in enumerate(self.weights) if not any(self.solves[:i]))
        up_to = self.largest_number
        return (
            f"ImplicitDiffusion(solves={self.solves}, weights={self.weights}, order {order}, leaves {left:.3g} of the "
            f"shortest wave, no wave grows {'at any step' if up_to == float('inf') else f'up to D dt / h^2 = {up_to:.4g}'})"
        )


_G = 1 - 1 / sqrt(2)
#: The schemes that have a name. "sdirk2" is of second order and, like backward Euler, damps the short waves of a long step.
DIFFUSIONS = {
    "backward_euler": ImplicitDiffusion.theta(1.0),
    "crank_nicolson": ImplicitDiffusion.theta(0.5),
    "sdirk2": ImplicitDiffusion(solves=(_G, _G), weights=(0.0, -sqrt(2), 1 + sqrt(2))),
}


def adi_diffusion_step(
    u: np.ndarray,
    dt: float,
    volatility: float | np.ndarray,
    spacing: np.ndarray,
    bc_types: tuple[str, ...],
    scheme: ImplicitDiffusion,
    warned_of: set[str],
) -> np.ndarray:
    """One diffusion step of length ``dt`` on a grid of any dimension, for both halves of the semi-Lagrangian pair.

    Each axis runs the whole scheme over the whole dt, one after the other. The second differences along the axes commute
    where the coefficients are constant, so this splits a diagonal diffusion without an error of its own; dt/d an axis
    would apply 1/d of the diffusion. The cross terms of a full tensor are added first, explicitly.

    Args:
        u: The field, of the grid's shape
        dt: Length of the step
        volatility: sigma, one number, or a constant (d, d) tensor S: the symmetric positive semidefinite
            standard-deviation matrix, and neither the covariance nor a Cholesky factor
        spacing: The grid's spacing on each axis
        bc_types: 'neumann' or 'periodic' on each axis. On a periodic axis the last entry is the first node again
        scheme: The scheme along an axis
        warned_of: What the solver has warned of: a step at which waves grow is warned of once for a solver

    Returns:
        The field at the other end of the step, of the same shape
    """
    if "periodic" in bc_types:
        # The two ends of a periodic axis are one value, which a caller may have computed twice
        u = u.copy()
        for axis, bc_type in enumerate(bc_types):
            if bc_type == "periodic":
                enforce_periodic_value_nd(u, axis=axis)

    if isinstance(volatility, np.ndarray) and volatility.ndim == 2:
        validate_symmetric_psd(volatility, name="adi_diffusion_step sigma tensor")
        covariance = 2.0 * diffusion_from_volatility(volatility, kind="tensor")  # C = S S^T = 2D
        u = apply_cross_diffusion_explicit(u, covariance, dt, spacing)
        sigma = np.sqrt(np.diag(covariance))
    else:
        covariance = None
        sigma = np.full(u.ndim, float(volatility))

    if "a growing wave" not in warned_of:
        numbers = tuple(float(cn_alpha(dt, s, h)) for s, h in zip(sigma, spacing, strict=True))
        cross = None if covariance is None else tuple(map(tuple, dt * covariance / np.outer(spacing, spacing)))
        why = _why_a_wave_grows(scheme, numbers, cross)
        if why is not None:
            warned_of.add("a growing wave")
            warnings.warn(
                f"The diffusion step of a semi-Lagrangian solver is longer than its scheme keeps stable: {why}. The step is "
                f"taken, and the solution can oscillate from node to node with a growing amplitude. A larger Nt shortens it; "
                f"'backward_euler' and 'sdirk2' have no such limit.",
                RuntimeWarning,
                skip_file_prefixes=(LIBRARY,),  # at a line of the library's own Python would show it once a process
            )

    for axis, bc_type in enumerate(bc_types):
        lines = np.moveaxis(u, axis, 0)
        columns = lines.reshape(len(lines), -1)
        total = scheme.weights[0] * columns
        for g, c in zip(scheme.solves, scheme.weights[1:], strict=True):
            if bc_type == "periodic":
                columns = _periodic_backward_euler(columns[:-1], cn_alpha(g * dt, sigma[axis], spacing[axis]))
                columns = np.concatenate([columns, columns[:1]])
            else:
                # A mirrored wall: second order, and it keeps the trapezoid mass of a density
                columns = neumann_cn_step(columns, g * dt, sigma[axis], spacing[axis], treatment="mirror", theta=1.0)
            total = total + c * columns
        u = np.moveaxis(total.reshape(lines.shape), 0, axis)
    return u


@lru_cache(maxsize=256)
def _why_a_wave_grows(
    scheme: ImplicitDiffusion, numbers: tuple[float, ...], cross: tuple[tuple[float, ...], ...] | None
) -> str | None:
    """Why a wave grows in a step at the diffusion ``numbers`` D_i dt / h_i² of the axes, or None where none does.

    ``cross`` is C dt / (h_i h_j), for a full tensor. Beside its explicit cross terms a wave of angles a is multiplied by
    (1 + X) Π R(z_i), X = -Σ_{i<j} cross_ij sin a_i sin a_j and z_i = -2 numbers_i (1 - cos a_i), which is read at about
    20,000 waves."""
    axis = int(np.argmax(numbers))
    limit = scheme.largest_number
    if numbers[axis] > limit * (1 + 1e-12):
        return f"D dt / h^2 = {numbers[axis]:.4g} on axis {axis}, and waves grow past {limit:.4g} under {scheme!r}"
    if cross is None or not np.any(np.triu(cross, 1)):
        return None
    d = len(numbers)
    angles = np.meshgrid(*[np.linspace(-np.pi, np.pi, 2 * int(2e4 ** (1 / d) / 2) + 1)] * d, sparse=True)
    size = 1 - sum(cross[i][j] * np.sin(angles[i]) * np.sin(angles[j]) for i in range(d) for j in range(i + 1, d))
    for r, a in zip(numbers, angles, strict=True):
        size = size * scheme.factor(-2 * r * (1 - np.cos(a)))
    largest = float(np.max(np.abs(size)))
    if largest <= 1 + 1e-9:
        return None
    return (
        f"beside the explicit cross terms of the volatility tensor a wave grows {largest:.4g} times in a step under "
        f"{scheme!r}"
    )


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
