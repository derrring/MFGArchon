"""
Implicit diffusion steps of the semi-Lagrangian solvers.

The diffusion equation solved is:
    ∂u/∂t = σ²/2 Δu

- 1D: an implicit theta-scheme, Crank-Nicolson unless the solver's ``diffusion_theta`` says otherwise
- nD: sequential (Lie) splitting, the same implicit solve along each axis over the full dt

For a full tensor volatility S, with covariance C = S Sᵀ and D = C/2, the diagonal terms are implicit and the cross
terms explicit:
    u^{n+1} = ADI_solve(u^n + dt * Σ_{i<j} C_ij ∂²u/∂x_i∂x_j)
so with theta below 1 the cross terms put a limit on dt that the diagonal ones do not have. Nothing here checks it.
"""

from __future__ import annotations

import numbers

import numpy as np
from scipy.linalg import solve_banded

from mfgarchon.utils.numerical.implicit_diffusion import NeumannCNStencil, neumann_cn_stencil, neumann_cn_step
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


def solve_implicit_diffusion_1d(
    U_star: np.ndarray,
    dt: float,
    volatility: float,
    x_grid: np.ndarray,
    bc_type: str = "neumann",
    theta: float = DEFAULT_DIFFUSION_THETA,
) -> np.ndarray:
    """
    Solve the 1D diffusion step with an implicit theta-scheme, Crank-Nicolson by default.

    Solves: (I - theta*alpha*L) u^n = (I + (1-theta)*alpha*L) u*, alpha = (sigma^2/2) dt / dx^2,
    with L the 1D Laplacian operator.

    Args:
        U_star: Intermediate solution after advection step, shape (Nx,)
        dt: Time step size
        volatility: SDE volatility σ (the diffusion is D = σ²/2)
        x_grid: 1D spatial grid points
        bc_type: Boundary condition type for diffusion step.
            'neumann' (default): du/dx = 0 at boundaries.
            'periodic': u(x_min) = u(x_max), wrap-around Laplacian.
        theta: 0.5 Crank-Nicolson, 1 backward Euler (see ``DEFAULT_DIFFUSION_THETA``).

    Returns:
        Solution after implicit diffusion step, shape (Nx,)
    """
    dx = x_grid[1] - x_grid[0]

    # alpha = D * dt/dx^2, D = sigma^2/2
    alpha = diffusion_from_volatility(volatility) * dt / dx**2

    if bc_type == "periodic":
        return _implicit_diffusion_periodic_1d(U_star, alpha, theta)

    # Neumann: a mirrored wall, which is second order there. A value function has no mass to conserve, so the half-cell
    # wall, first order, would buy nothing.
    return neumann_cn_step(U_star, dt, volatility, dx, treatment="mirror", theta=theta)


def _implicit_diffusion_periodic_1d(
    U_star: np.ndarray,
    alpha: float,
    theta: float,
) -> np.ndarray:
    """Theta-scheme diffusion on a periodic endpoint-inclusive grid.

    ``U_star`` lives on an endpoint-inclusive grid (``np.linspace(x_min, x_max, N)``), so its
    first and last entries are the SAME physical point and it carries ``N - 1`` distinct degrees
    of freedom. The solve therefore runs on ``U_star[:-1]`` and the duplicate is restored after.

    Wrapping all ``N`` instead would give node 0 a neighbour at distance 0 rather than ``dx``, and lose an order.
    """
    if len(U_star) < 3:
        raise ValueError(f"periodic implicit diffusion needs at least 3 nodes, got {len(U_star)}")

    # The last entry is dropped as a repeat of the first, so a field where it is not one is refused: dropping it would
    # delete what it carries. Which identification is right is the caller's to decide: a density folds by the mean, and
    # deposited mass by a sum.
    gap = abs(float(U_star[0]) - float(U_star[-1]))
    scale = max(1.0, float(np.max(np.abs(U_star))))
    if gap > 1e-12 * scale:
        raise ValueError(
            f"periodic implicit diffusion received a field whose endpoints differ by {gap:.3e} "
            f"(relative {gap / scale:.3e}). On an endpoint-inclusive grid those entries are the "
            "same physical point; identify them before calling (enforce_periodic_value_nd folds "
            "a density by the mean, which is what preserves its trapezoid mass)."
        )

    interior = _implicit_diffusion_periodic_distinct(U_star[:-1], alpha, theta)
    return np.append(interior, interior[0])


def _implicit_diffusion_periodic_distinct(
    U_star: np.ndarray,
    alpha: float,
    theta: float,
) -> np.ndarray:
    """The same solve on ``N`` distinct periodic nodes, the last one's right neighbour being the first.

    The matrix is tridiagonal with two corner entries, which Sherman-Morrison turns into two tridiagonal solves.
    """
    N = len(U_star)
    off_rhs = (1.0 - theta) * alpha
    main_rhs = 1.0 - 2.0 * (1.0 - theta) * alpha

    b = np.zeros(N)
    b[0] = main_rhs * U_star[0] + off_rhs * (U_star[N - 1] + U_star[1])
    for i in range(1, N - 1):
        b[i] = main_rhs * U_star[i] + off_rhs * (U_star[i - 1] + U_star[i + 1])
    b[N - 1] = main_rhs * U_star[N - 1] + off_rhs * (U_star[N - 2] + U_star[0])

    # The matrix: tridiagonal, with corner entries c
    c = -theta * alpha  # A[0,N-1] = A[N-1,0] = c
    d = 1.0 + 2.0 * theta * alpha  # main diagonal

    # Sherman-Morrison: A = T + u*v^T, T tridiagonal; gamma keeps T well-conditioned
    gamma = -d
    T_main = np.full(N, d)
    T_main[0] = d - gamma
    T_main[N - 1] = d - c * c / gamma

    T_off = np.full(N - 1, -theta * alpha)

    ab = np.zeros((3, N))
    ab[0, 1:] = T_off
    ab[1, :] = T_main
    ab[2, :-1] = T_off

    u_vec = np.zeros(N)
    u_vec[0] = gamma
    u_vec[N - 1] = c

    v_vec = np.zeros(N)
    v_vec[0] = 1.0
    v_vec[N - 1] = c / gamma

    y = solve_banded((1, 1), ab, b)
    z = solve_banded((1, 1), ab, u_vec)

    # x = y - (v^T y)/(1 + v^T z) * z
    vTy = v_vec @ y
    vTz = v_vec @ z
    return y - (vTy / (1.0 + vTz)) * z


def adi_diffusion_step(
    U_star: np.ndarray,
    dt: float,
    volatility: float | np.ndarray,
    spacing: np.ndarray,
    grid_shape: tuple[int, ...],
    bc_type: str | tuple[str, ...] = "neumann",
    theta: float = DEFAULT_DIFFUSION_THETA,
) -> np.ndarray:
    """
    Apply ADI (Alternating Direction Implicit) diffusion for nD grids.

    Uses sequential (Lie) dimensional splitting with an implicit theta-step (``theta``, Crank-Nicolson by
    default) in each direction, each over the FULL dt:
    - For each dimension d, solve implicit 1D diffusion in that direction over dt
    - Each direction is a set of independent 1D tridiagonal solves (unconditionally
      stable)
    - For full tensor diffusion, cross-derivative terms are added explicitly

    The per-direction Laplacians commute on a tensor grid (constant-coefficient, separable), so a diagonal diffusion
    is split without an error of its own; each directional solve must carry the full dt (NOT dt/dimension, which would
    apply only 1/dimension of the prescribed diffusion).

    For 2D with isotropic σ² (α = (σ²/2) dt / dx²):
        Sweep x: (I - θα L_x) u^{1/2} = (I + (1-θ)α L_x) u^{n}
        Sweep y: (I - θα L_y) u^{n+1} = (I + (1-θ)α L_y) u^{1/2}

    For a full tensor S, with C = S Sᵀ:
    u^{n+1} = ADI_solve(u^n + dt * Σ_{i<j} C_ij ∂²u/∂x_i∂x_j)

    Args:
        U_star: Intermediate solution after advection step, shape (N1, N2, ..., Nd)
        dt: Time step size
        volatility: SDE volatility σ (the diffusion is D = σ²/2) - scalar, 1D array (diagonal), or 2D array: the
        symmetric positive semidefinite standard-deviation matrix S, and not the covariance
        spacing: Grid spacing in each dimension, shape (d,)
        grid_shape: Shape of the grid (N1, N2, ..., Nd)
        bc_type: 'neumann' (default) or 'periodic', or one per axis
        theta: 0.5 Crank-Nicolson, 1 backward Euler (see ``DEFAULT_DIFFUSION_THETA``)

    Returns:
        Solution after ADI diffusion step, same shape as U_star
    """
    dimension = len(grid_shape)

    sigma_tensor = None  # the covariance of a full tensor

    if isinstance(volatility, (int, float)):
        sigma_vec = np.full(dimension, float(volatility))
    elif hasattr(volatility, "ndim") and volatility.ndim == 1 and len(volatility) == dimension:  # Issue #543 acceptable
        sigma_vec = np.asarray(volatility)
    elif hasattr(volatility, "ndim") and volatility.ndim == 2:  # Issue #543 acceptable
        # S is the symmetric standard-deviation matrix: neither the covariance nor a Cholesky factor. The converter
        # gives D = 1/2 S S^T, so C = S S^T = 2D.
        S = np.asarray(volatility, dtype=float)
        validate_symmetric_psd(S, name="adi_diffusion_step sigma tensor")
        sigma_tensor = 2.0 * diffusion_from_volatility(S, kind="tensor")  # C = S S^T = 2D
        sigma_vec = np.sqrt(np.diag(sigma_tensor))  # alpha_d = 1/2 C_dd = D_dd
    else:
        # Another type is refused: a volatility guessed here would solve another equation
        sigma_type = type(volatility).__name__
        sigma_shape = getattr(volatility, "shape", "N/A")
        raise ValueError(
            f"adi_diffusion_step: unsupported sigma type '{sigma_type}' "
            f"(shape={sigma_shape}). "
            f"Expected: scalar (int/float), 1-D array of length {dimension} "
            f"(diagonal per-direction), or 2-D array (full tensor). "
            f"Silently falling back to sigma=0.1 was removed (Issue #1286)."
        )

    if U_star.ndim == 1:
        U_shaped = U_star.reshape(grid_shape)
    else:
        U_shaped = U_star.copy()

    if sigma_tensor is not None:
        U_shaped = apply_cross_diffusion_explicit(U_shaped, sigma_tensor, dt, spacing)

    # Each directional solve carries the full dt: the per-direction Laplacians commute, so exp(dt L_x) exp(dt L_y) =
    # exp(dt (L_x + L_y)), and dt/dimension would apply 1/dimension of the diffusion.
    U_current = U_shaped

    for d in range(dimension):
        # α_d = D_d * dt / dx_d², D_d = σ_d²/2
        dx_d = spacing[d]
        alpha_d = diffusion_from_volatility(sigma_vec[d]) * dt / dx_d**2
        axis_bc = bc_type if isinstance(bc_type, str) else bc_type[d]
        U_current = solve_1d_diffusion_along_axis(U_current, d, alpha_d, theta, axis_bc)

    if U_star.ndim == 1:
        return U_current.ravel()
    else:
        return U_current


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


def solve_1d_diffusion_along_axis(
    U: np.ndarray,
    axis: int,
    alpha: float,
    theta: float,
    bc_type: str = "neumann",
) -> np.ndarray:
    """
    Implicit diffusion along one axis. For each line along it, solve:
        (I - theta*alpha*L) u_new = (I + (1-theta)*alpha*L) u_old

    where L is the 1D Laplacian operator.

    Args:
        U: Solution array, shape (N1, N2, ..., Nd)
        axis: Dimension along which to apply diffusion (0, 1, ..., d-1)
        alpha: Diffusion parameter alpha = (sigma^2/2) * dt / dx^2
        theta: Implicitness parameter (0.5 = Crank-Nicolson, 1 = backward Euler)
        bc_type: 'neumann' (default) or 'periodic'

    Returns:
        Updated solution array; ``U`` is not changed
    """
    U_transposed = np.moveaxis(U, axis, -1)
    original_shape = U_transposed.shape
    n_lines = int(np.prod(original_shape[:-1]))

    U_2d = U_transposed.reshape(n_lines, U.shape[axis])

    if bc_type == "periodic":
        # The grid is endpoint-inclusive, as on the 1D path: the last entry along this axis repeats the first, so it is
        # dropped, and refused where it is not a repeat. The caller identifies the two.
        if U_2d.shape[1] < 3:
            raise ValueError(f"periodic diffusion needs at least 3 nodes on axis {axis}, got {U_2d.shape[1]}")
        gap = float(np.max(np.abs(U_2d[:, 0] - U_2d[:, -1])))
        scale = max(1.0, float(np.max(np.abs(U_2d))))
        if gap > 1e-12 * scale:
            raise ValueError(
                f"periodic diffusion on axis {axis} received a field whose endpoints differ by "
                f"{gap:.3e} (relative {gap / scale:.3e}). Those entries are the same physical "
                "point on an endpoint-inclusive grid; identify them before calling."
            )
        solved = _solve_periodic_lines(U_2d[:, :-1], theta, alpha)
        U_new_2d = np.concatenate([solved, solved[:, :1]], axis=1)
        return np.moveaxis(U_new_2d.reshape(original_shape), -1, axis)

    N_axis = U.shape[axis]

    # The wall is the 1D path's: HJBSemiLagrangianSolver takes that path for d = 1 and this one for d >= 2.
    st = neumann_cn_stencil(alpha, treatment="mirror", theta=theta)

    # b = (I + (1-theta)*alpha*L) * u, shape (n_lines, N_axis)
    b = np.zeros_like(U_2d)
    b[:, 1:-1] = st.explicit_main * U_2d[:, 1:-1] + st.explicit_off * (U_2d[:, :-2] + U_2d[:, 2:])
    b[:, 0] = st.explicit_wall_main * U_2d[:, 0] + st.explicit_wall_off * U_2d[:, 1]
    b[:, -1] = st.explicit_wall_main * U_2d[:, -1] + st.explicit_wall_off * U_2d[:, -2]

    U_new_2d = thomas_solve_batched(st, b, N_axis, bc_type)

    U_new_transposed = U_new_2d.reshape(original_shape)
    return np.moveaxis(U_new_transposed, -1, axis)


def thomas_solve_batched(
    st: NeumannCNStencil,
    b: np.ndarray,
    N: int,
    bc_type: str = "neumann",
) -> np.ndarray:
    """
    Solve A x = b for each row of b, with one tridiagonal matrix A for all (Thomas algorithm).

    For periodic BC the matrix is circulant, over distinct nodes, and solved through Sherman-Morrison.

    Args:
        st: The theta-scheme stencil from `neumann_cn_stencil` -- interior and wall coefficients
        b: Right-hand side, shape (n_lines, N)
        N: Size of each system
        bc_type: 'neumann' (default) or 'periodic'

    Returns:
        Solution x, shape (n_lines, N)
    """
    if bc_type == "periodic":
        return _thomas_solve_batched_periodic(st.implicit_main, st.implicit_off, b, N)

    n_lines = b.shape[0]

    main_diag = np.full(N, st.implicit_main)
    # The wall rows
    main_diag[0] = st.implicit_wall_main
    main_diag[-1] = st.implicit_wall_main

    upper_diag = np.full(N - 1, st.implicit_off)
    lower_diag = np.full(N - 1, st.implicit_off)
    upper_diag[0] = st.implicit_wall_off
    lower_diag[-1] = st.implicit_wall_off

    # Forward elimination, over all lines at once
    c_prime = np.zeros(N - 1)
    d_prime = np.zeros((n_lines, N))

    c_prime[0] = upper_diag[0] / main_diag[0]
    d_prime[:, 0] = b[:, 0] / main_diag[0]

    for i in range(1, N - 1):
        denom = main_diag[i] - lower_diag[i - 1] * c_prime[i - 1]
        c_prime[i] = upper_diag[i] / denom
        d_prime[:, i] = (b[:, i] - lower_diag[i - 1] * d_prime[:, i - 1]) / denom

    denom = main_diag[N - 1] - lower_diag[N - 2] * c_prime[N - 2]
    d_prime[:, N - 1] = (b[:, N - 1] - lower_diag[N - 2] * d_prime[:, N - 2]) / denom

    # Back substitution
    x = np.zeros_like(b)
    x[:, N - 1] = d_prime[:, N - 1]

    for i in range(N - 2, -1, -1):
        x[:, i] = d_prime[:, i] - c_prime[i] * x[:, i + 1]

    return x


def _solve_periodic_lines(
    U_lines: np.ndarray,
    theta: float,
    alpha: float,
) -> np.ndarray:
    """The theta-scheme along the last axis of ``U_lines``, over distinct periodic nodes: the caller has dropped the
    repeated endpoint. The nD twin of :func:`_implicit_diffusion_periodic_distinct`.
    """
    main_coef = 1.0 + 2.0 * theta * alpha
    off_coef = -theta * alpha
    main_rhs = 1.0 - 2.0 * (1.0 - theta) * alpha
    off_rhs = (1.0 - theta) * alpha

    b = np.empty_like(U_lines)
    b[:, 1:-1] = main_rhs * U_lines[:, 1:-1] + off_rhs * (U_lines[:, :-2] + U_lines[:, 2:])
    b[:, 0] = main_rhs * U_lines[:, 0] + off_rhs * (U_lines[:, -1] + U_lines[:, 1])
    b[:, -1] = main_rhs * U_lines[:, -1] + off_rhs * (U_lines[:, -2] + U_lines[:, 0])

    return _thomas_solve_batched_periodic(main_coef, off_coef, b, U_lines.shape[1])


def _thomas_solve_batched_periodic(
    main_coef: float,
    off_coef: float,
    b: np.ndarray,
    N: int,
) -> np.ndarray:
    """Batched Sherman-Morrison solve for periodic tridiagonal systems.

    A = T + u*v^T, with T tridiagonal.
    """
    c = off_coef  # A[0,N-1] = A[N-1,0]
    d = main_coef
    gamma = -d

    T_main = np.full(N, d)
    T_main[0] = d - gamma
    T_main[N - 1] = d - c * c / gamma
    T_upper = np.full(N - 1, off_coef)
    T_lower = np.full(N - 1, off_coef)

    u_vec = np.zeros(N)
    u_vec[0] = gamma
    u_vec[N - 1] = c
    v_vec = np.zeros(N)
    v_vec[0] = 1.0
    v_vec[N - 1] = c / gamma

    y = _thomas_forward_back(T_main, T_upper, T_lower, b, N)

    u_2d = u_vec.reshape(1, N)
    z_2d = _thomas_forward_back(T_main, T_upper, T_lower, u_2d, N)
    z = z_2d[0]

    # x = y - (v^T y)/(1 + v^T z) * z
    vTz = v_vec @ z
    vTy = y @ v_vec
    factor = vTy / (1.0 + vTz)
    return y - factor[:, np.newaxis] * z[np.newaxis, :]


def _thomas_forward_back(
    main_diag: np.ndarray,
    upper_diag: np.ndarray,
    lower_diag: np.ndarray,
    b: np.ndarray,
    N: int,
) -> np.ndarray:
    """Thomas algorithm (forward elimination + back substitution) for batched RHS."""
    c_prime = np.zeros(N - 1)
    d_prime = np.zeros_like(b)

    c_prime[0] = upper_diag[0] / main_diag[0]
    d_prime[:, 0] = b[:, 0] / main_diag[0]

    for i in range(1, N - 1):
        denom = main_diag[i] - lower_diag[i - 1] * c_prime[i - 1]
        c_prime[i] = upper_diag[i] / denom
        d_prime[:, i] = (b[:, i] - lower_diag[i - 1] * d_prime[:, i - 1]) / denom

    denom = main_diag[N - 1] - lower_diag[N - 2] * c_prime[N - 2]
    d_prime[:, N - 1] = (b[:, N - 1] - lower_diag[N - 2] * d_prime[:, N - 2]) / denom

    x = np.zeros_like(b)
    x[:, N - 1] = d_prime[:, N - 1]
    for i in range(N - 2, -1, -1):
        x[:, i] = d_prime[:, i] - c_prime[i] * x[:, i + 1]

    return x
