"""
Adjoint-consistent operator construction utilities.

This module provides tools for constructing discrete operators that satisfy
the adjoint relationship A_FP = A_HJB^T.

Which inner product: at a Neumann wall the diffusion matrix is self-adjoint in the grid measure ``W = diag(w)``, with
``w`` the trapezoid weights of `utils.numerical.quadrature`: ``W A = (W A)^T``, while ``A != A^T``. The grid is
endpoint-inclusive, so the wall lies on the end node, and uniform weights are not the measure it carries.

Key utilities:
- Diffusion operator construction (self-adjoint in the grid measure; see above)
- Advection operator construction (upwind with boundary handling)
- Combined operator for operator-splitting schemes

Operator Splitting Analysis:
---------------------------
For Semi-Lagrangian schemes with operator splitting:

    HJB: U^n = Interp(U^{n+1}, x_dep) then Diffuse(U^n)
    FP:  m^{n+1} = Diffuse(Splat(m^n, x_dest))

Adjoint relationships:
1. **Diffusion**: If both use the same Neumann BC, the diffusion matrices are self-adjoint in the grid measure --
   ``W A = (W A)^T``, not ``A = A^T`` (above).

2. **Advection**: Interpolation and Splatting are adjoint for interior points
   if weights are transposed. Boundary handling must match:
   - HJB uses reflect → FP must use reflect
   - HJB uses clamp → FP must use clamp
   (This is enforced by bc_utils.py)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse

from mfgarchon.geometry.protocols.topology import periodic_axes
from mfgarchon.operators.differential.constructors import require_uniform_grid
from mfgarchon.utils.numerical.implicit_diffusion import cn_alpha, neumann_cn_stencil, wall_factor
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mfgarchon.geometry.base import CartesianGrid


@dataclass
class OperatorConfig:
    """Configuration for discrete operator construction."""

    dimension: int
    """Spatial dimension."""

    grid_size: int | tuple[int, ...]
    """Number of grid points (scalar for 1D, tuple for nD)."""

    dx: float | tuple[float, ...]
    """Grid spacing."""

    volatility: float
    """SDE volatility σ; the diffusion is D = σ²/2 (``diffusion_from_volatility``)."""

    dt: float
    """Time step size."""

    bc_type: str = "neumann"
    """Boundary condition type: 'neumann' or 'dirichlet'."""


def build_diffusion_matrix(
    grid_shape: int | tuple[int, ...],
    dx: float | tuple[float, ...],
    volatility: float,
    dt: float,
    theta: float = 0.5,
    bc_type: str = "neumann",
) -> sparse.csr_matrix:
    """
    Build diffusion matrix for Crank-Nicolson scheme (any dimension).

    Uses Kronecker product construction for arbitrary dimensions:
        L_nD = L_1 ⊗ I_2 ⊗ ... ⊗ I_n + I_1 ⊗ L_2 ⊗ ... ⊗ I_n + ...

    The implicit matrix (I - θ·α·L) is returned for the Crank-Nicolson scheme:
        (I - θ·α·L) u^{n+1} = (I + (1-θ)·α·L) u^n

    Args:
        grid_shape: Number of grid points (int for 1D, tuple for nD)
        dx: Grid spacing (float for uniform, tuple for per-dimension)
        volatility: SDE volatility σ (the diffusion is D = σ²/2)
        dt: Time step
        theta: Crank-Nicolson parameter (0.5=CN, 1.0=implicit Euler)
        bc_type: Boundary condition type ('neumann' or 'dirichlet'). A periodic axis has none here:
            `LaplacianOperator` takes it with ``periods=``.

    Returns:
        Sparse CSR matrix of shape (prod(grid_shape), prod(grid_shape))

    Note:
        For Neumann it is self-adjoint **in the grid measure**, in any dimension: ``W A = (W A)^T``, and ``A != A^T``.
        See the top of this module.
    """
    # Normalize inputs
    if isinstance(grid_shape, int):
        grid_shape = (grid_shape,)
    if isinstance(dx, (int, float)):
        dx = tuple([float(dx)] * len(grid_shape))
    elif len(dx) == 1 and len(grid_shape) > 1:
        dx = tuple([dx[0]] * len(grid_shape))

    ndim = len(grid_shape)

    if ndim == 1:
        # Direct 1D implementation (slightly more efficient)
        return build_diffusion_matrix_1d(grid_shape[0], dx[0], volatility, dt, theta, bc_type)

    # nD: Use Kronecker product construction
    # L_nD = sum_d (I ⊗ ... ⊗ L_d ⊗ ... ⊗ I)
    N_total = int(np.prod(grid_shape))

    # Start with identity (will subtract θ·α·L terms)
    A = sparse.eye(N_total, format="csr")

    for d in range(ndim):
        # Build 1D Laplacian for dimension d
        Nd = grid_shape[d]
        alpha_d = diffusion_from_volatility(volatility) * dt / dx[d] ** 2

        # The negative 1D Laplacian times dx², [-1, 2, -1], so theta * alpha times it is added
        L_1d = _build_1d_laplacian(Nd, bc_type)

        # Kronecker product: I ⊗ ... ⊗ L_d ⊗ ... ⊗ I
        L_nd = _kron_with_identity(L_1d, d, grid_shape)

        A = A + theta * alpha_d * L_nd

    return A.tocsr()


BC_TYPES: tuple[str, ...] = ("neumann", "dirichlet")
"""The boundary conditions this module's operator builders discretise."""


def _checked_bc_type(bc_type: str, builder: str) -> str:
    """Refuse a `bc_type` that no branch below handles, instead of building the matrix of another boundary condition."""
    if bc_type not in BC_TYPES:
        raise ValueError(
            f"{builder}: bc_type must be one of {list(BC_TYPES)}, got {bc_type!r}. It is rejected "
            f"rather than defaulted because the fallthrough returns a valid matrix for a boundary "
            f"condition you did not ask for, and nothing downstream can tell."
        )
    return bc_type


def _refuse_periodic_from_geometry(geometry: object, builder: str) -> None:
    """A builder that holds a geometry takes its periodic axes from it, and this module has no periodic closure
    (`LaplacianOperator` takes one with ``periods=``). So a geometry with a periodic axis is refused."""
    periodic = periodic_axes(geometry)
    if periodic:
        raise NotImplementedError(
            f"{builder}: {type(geometry).__name__} declares axes {sorted(periodic)} periodic, and this builder has no "
            "periodic closure; LaplacianOperator takes one with periods= (#3125)."
        )


def _build_1d_laplacian(N: int, bc_type: str) -> sparse.csr_matrix:
    """
    Build 1D discrete Laplacian operator (negative Laplacian).

    Returns matrix L such that L[i,i] = 2, L[i,i±1] = -1 for interior,
    with boundary modifications for Neumann/Dirichlet.

    The negative Laplacian -Δ has positive diagonal, ensuring the
    diffusion matrix (I + θα(-Δ)) is positive definite.
    """
    _checked_bc_type(bc_type, "_build_1d_laplacian")

    # Main diagonal: 2
    main = np.ones(N) * 2.0
    # Off-diagonals: -1
    off = np.ones(N - 1) * (-1.0)

    diagonals = [off, main, off]
    offsets = [-1, 0, 1]
    L = sparse.diags(diagonals, offsets, shape=(N, N), format="lil")

    if bc_type == "neumann":
        # Ghost-point reflection `u_{-1} = u_1`: the wall row is `[factor, -factor]` against the interior `[-1, 2, -1]`,
        # so `mirror` doubles the off-diagonal. `build_diffusion_matrix_1d` has the same wall.
        factor = wall_factor("mirror")
        L[0, 0] = L[N - 1, N - 1] = factor
        L[0, 1] = L[N - 1, N - 2] = -factor
    elif bc_type == "dirichlet":
        # Dirichlet: boundary values fixed → identity rows
        L[0, :] = 0
        L[0, 0] = 1.0
        L[N - 1, :] = 0
        L[N - 1, N - 1] = 1.0

    return L.tocsr()


def _kron_with_identity(L_1d: sparse.spmatrix, dim: int, grid_shape: tuple[int, ...]) -> sparse.csr_matrix:
    """
    Compute Kronecker product: I_0 ⊗ I_1 ⊗ ... ⊗ L_dim ⊗ ... ⊗ I_{n-1}.

    Args:
        L_1d: 1D operator for dimension `dim`
        dim: Which dimension this operator acts on
        grid_shape: Full grid shape

    Returns:
        Sparse matrix acting on flattened nD array
    """
    ndim = len(grid_shape)
    result = sparse.csr_matrix(L_1d)

    # In C order the last index varies fastest, so the operator on axis `dim` is I_left ⊗ L_dim ⊗ I_right

    # Build from right to left
    # Start with L_1d, then kron with identities

    # Dimensions to the right of dim (faster varying)
    for d in range(ndim - 1, dim, -1):
        I_d = sparse.eye(grid_shape[d], format="csr")
        result = sparse.kron(result, I_d, format="csr")

    # Dimensions to the left of dim (slower varying)
    for d in range(dim - 1, -1, -1):
        I_d = sparse.eye(grid_shape[d], format="csr")
        result = sparse.kron(I_d, result, format="csr")

    return result


def build_diffusion_matrix_1d(
    Nx: int,
    dx: float,
    volatility: float,
    dt: float,
    theta: float = 0.5,
    bc_type: str = "neumann",
) -> sparse.csr_matrix:
    """
    Build 1D diffusion matrix for Crank-Nicolson scheme.

    The matrix A satisfies: (I - θ*α*L) u^{n+1} = (I + (1-θ)*α*L) u^n
    where α = σ²/2 * dt/dx² and L is the discrete Laplacian.

    This function returns the implicit matrix (I - θ*α*L).

    Args:
        Nx: Number of grid points
        dx: Grid spacing
        volatility: SDE volatility σ (the diffusion is D = σ²/2)
        dt: Time step
        theta: Crank-Nicolson parameter (0.5 for CN, 1.0 for implicit Euler)
        bc_type: Boundary condition ('neumann' or 'dirichlet')

    Returns:
        Sparse CSR matrix of shape (Nx, Nx)

    Note:
        For Neumann BC the matrix is self-adjoint **in the grid measure**: ``W A = (W A)^T`` with ``W`` the trapezoid
        weights the endpoint-inclusive grid carries, and ``A != A^T``.
        For Dirichlet it is self-adjoint in neither: the boundary row is the identity while its column keeps the
        interior's ``-theta*alpha``.
    """
    _checked_bc_type(bc_type, "build_diffusion_matrix_1d")

    # The wall's coefficients, from their one owner. `mirror` is the wall whose matrix is self-adjoint in the grid
    # measure.
    st = neumann_cn_stencil(cn_alpha(dt, volatility, dx), treatment="mirror", theta=theta)

    main = np.ones(Nx) * st.implicit_main
    off = np.ones(Nx - 1) * st.implicit_off

    # Build tridiagonal
    diagonals = [off, main, off]
    offsets = [-1, 0, 1]

    A = sparse.diags(diagonals, offsets, shape=(Nx, Nx), format="lil")

    # Apply boundary conditions
    if bc_type == "neumann":
        A[0, 0] = st.implicit_wall_main
        A[0, 1] = st.implicit_wall_off
        A[Nx - 1, Nx - 1] = st.implicit_wall_main
        A[Nx - 1, Nx - 2] = st.implicit_wall_off
    elif bc_type == "dirichlet":
        # Dirichlet: u = 0 at boundary
        # Boundary rows become identity (or handle separately)
        A[0, :] = 0
        A[0, 0] = 1.0
        A[Nx - 1, :] = 0
        A[Nx - 1, Nx - 1] = 1.0

    return A.tocsr()


def build_diffusion_matrix_2d(
    grid_shape: tuple[int, int],
    dx: float | tuple[float, float],
    volatility: float,
    dt: float,
    theta: float = 0.5,
    bc_type: str = "neumann",
) -> sparse.csr_matrix:
    """
    Build 2D diffusion matrix for Crank-Nicolson scheme.

    Uses 5-point stencil for Laplacian with row-major ordering.

    Args:
        grid_shape: (Nx, Ny) grid dimensions
        dx: Grid spacing (scalar for uniform, tuple for non-uniform)
        volatility: SDE volatility σ (the diffusion is D = σ²/2)
        dt: Time step
        theta: Crank-Nicolson parameter
        bc_type: Boundary condition type

    Returns:
        Sparse CSR matrix of shape (Nx*Ny, Nx*Ny)
    """
    Nx, Ny = grid_shape
    N = Nx * Ny

    if isinstance(dx, (int, float)):
        dx_x = dx_y = float(dx)
    else:
        dx_x, dx_y = dx

    _checked_bc_type(bc_type, "build_diffusion_matrix_2d")

    # The same owner and the same `mirror` wall as `build_diffusion_matrix_1d` and `_build_1d_laplacian`, so between
    # Neumann walls the answer does not depend on the builder.
    st_x = neumann_cn_stencil(cn_alpha(dt, volatility, dx_x), treatment="mirror", theta=theta)
    st_y = neumann_cn_stencil(cn_alpha(dt, volatility, dx_y), treatment="mirror", theta=theta)

    # Build sparse matrix
    A = sparse.lil_matrix((N, N))

    def idx(i, j):
        """Convert 2D index to 1D (row-major)."""
        return i * Ny + j

    for i in range(Nx):
        for j in range(Ny):
            k = idx(i, j)

            # Dirichlet: the boundary row is the identity, as in `build_diffusion_matrix_1d`.
            if bc_type == "dirichlet" and (i in (0, Nx - 1) or j in (0, Ny - 1)):
                A[k, k] = 1.0
                continue

            # The diagonal is 1 plus one term per axis, and a Neumann wall replaces only its own
            # axis's term -- which is exactly the 1D wall row, applied per direction.
            at_x_wall = bc_type == "neumann" and i in (0, Nx - 1)
            at_y_wall = bc_type == "neumann" and j in (0, Ny - 1)
            A[k, k] = (
                1.0
                + (st_x.implicit_wall_diag_term if at_x_wall else st_x.implicit_diag_term)
                + (st_y.implicit_wall_diag_term if at_y_wall else st_y.implicit_diag_term)
            )

            # A wall node has one neighbour along that axis and the ghost reflects onto it, so the single neighbour
            # carries the whole coupling: the wall row takes its off-diagonal from the same owner as its diagonal.
            off_x = st_x.implicit_wall_off if at_x_wall else st_x.implicit_off
            off_y = st_y.implicit_wall_off if at_y_wall else st_y.implicit_off
            if i > 0:
                A[k, idx(i - 1, j)] = off_x
            if i < Nx - 1:
                A[k, idx(i + 1, j)] = off_x

            # Off-diagonal: y-direction
            if j > 0:
                A[k, idx(i, j - 1)] = off_y
            if j < Ny - 1:
                A[k, idx(i, j + 1)] = off_y

    return A.tocsr()


def build_advection_matrix_1d(
    Nx: int,
    dx: float,
    velocity: NDArray,
    dt: float,
    bc_type: str = "neumann",
    upwind: bool = True,
) -> sparse.csr_matrix:
    """
    Build 1D advection matrix using upwind discretization.

    For advection equation: ∂u/∂t + v ∂u/∂x = 0
    Upwind scheme: u^{n+1}_i = u^n_i - v * dt/dx * (u^n_i - u^n_{i-1}) if v > 0

    Args:
        Nx: Number of grid points
        dx: Grid spacing
        velocity: Velocity field, shape (Nx,)
        dt: Time step
        bc_type: Boundary condition type
        upwind: Whether to use upwind scheme (True) or centered (False)

    Returns:
        Sparse CSR matrix of shape (Nx, Nx)

    Note:
        The upwind matrix for advection and the splatting matrix for FP
        are transposes when using consistent boundary handling.
    """
    # Neumann and Dirichlet are treated alike below: an identity row at an inflow wall.
    _checked_bc_type(bc_type, "build_advection_matrix_1d")

    CFL = dt / dx
    A = sparse.lil_matrix((Nx, Nx))

    for i in range(Nx):
        v = velocity[i]

        if upwind:
            if v >= 0:
                # Upwind from left
                if i > 0:
                    A[i, i] = 1.0 - v * CFL
                    A[i, i - 1] = v * CFL
                else:
                    # Left boundary, inflow
                    A[i, i] = 1.0
            else:
                # Upwind from right
                if i < Nx - 1:
                    A[i, i] = 1.0 + v * CFL
                    A[i, i + 1] = -v * CFL
                else:
                    # Right boundary
                    A[i, i] = 1.0
        else:
            # Centered scheme (not upwind)
            if i > 0 and i < Nx - 1:
                A[i, i] = 1.0
                A[i, i + 1] = -v * CFL / 2
                A[i, i - 1] = v * CFL / 2

    return A.tocsr()


def check_operator_adjoint(
    A_hjb: sparse.spmatrix | NDArray,
    A_fp: sparse.spmatrix | NDArray,
    rtol: float = 1e-10,
) -> tuple[bool, float]:
    """
    Quick check if two operators are adjoint (A_fp ≈ A_hjb^T).

    Args:
        A_hjb: HJB operator matrix
        A_fp: FP operator matrix
        rtol: Relative tolerance

    Returns:
        Tuple of (is_adjoint, relative_error)
    """
    if sparse.issparse(A_hjb):
        A_hjb = A_hjb.toarray()
    if sparse.issparse(A_fp):
        A_fp = A_fp.toarray()

    diff = A_fp - A_hjb.T
    error = np.linalg.norm(diff, "fro")
    norm = np.linalg.norm(A_hjb, "fro")
    rel_error = error / norm if norm > 0 else error

    return rel_error < rtol, rel_error


def make_operator_adjoint(
    A: sparse.spmatrix | NDArray,
) -> sparse.csr_matrix:
    """
    Make an operator self-adjoint by symmetrization.

    Returns (A + A^T) / 2.

    Args:
        A: Input matrix

    Returns:
        Symmetrized matrix

    Warning:
        This should only be used for operators that are theoretically
        self-adjoint but have small numerical asymmetry. Do not use
        to "fix" genuinely non-adjoint operators.
    """
    if sparse.issparse(A):
        return ((A + A.T) / 2).tocsr()
    else:
        return sparse.csr_matrix((A + A.T) / 2)


# =============================================================================
# Geometry-Aware Factory Functions
# =============================================================================


def build_diffusion_matrix_from_geometry(
    geometry: CartesianGrid,
    volatility: float,
    dt: float,
    theta: float = 0.5,
    bc_type: str = "neumann",
) -> sparse.csr_matrix:
    """
    Build diffusion matrix from geometry object (dimension-agnostic).

    It takes the grid's shape and spacing from the geometry.

    Args:
        geometry: A `CartesianGrid` with uniform spacing; any other is refused
        volatility: SDE volatility σ (the diffusion is D = σ²/2)
        dt: Time step
        theta: Crank-Nicolson parameter (0.5 for CN, 1.0 for implicit Euler)
        bc_type: Boundary condition type ('neumann' or 'dirichlet'); a geometry with a periodic axis is refused

    Returns:
        Sparse CSR matrix for implicit diffusion solve

    Example:
        >>> from mfgarchon.geometry import TensorProductGrid
        >>> from mfgarchon.geometry.boundary import no_flux_bc
        >>> walls = no_flux_bc(dimension=2)
        >>> grid = TensorProductGrid(bounds=[(0, 1), (0, 1)], Nx_points=[50, 50], boundary_conditions=walls)
        >>> A_diff = build_diffusion_matrix_from_geometry(grid, volatility=0.2, dt=0.01)
        >>> # A_diff is 2500x2500 sparse matrix for 2D problem
    """
    _refuse_periodic_from_geometry(geometry, "build_diffusion_matrix_from_geometry")
    grid_shape = geometry.get_grid_shape()
    spacing = require_uniform_grid(geometry, "build_diffusion_matrix_from_geometry").get_grid_spacing()

    # Convert spacing list to appropriate format
    if len(spacing) == 1:
        dx = spacing[0]
    else:
        dx = tuple(spacing)

    return build_diffusion_matrix(grid_shape, dx, volatility, dt, theta, bc_type)


def build_advection_matrix_from_geometry(
    geometry: CartesianGrid,
    velocity: NDArray,
    dt: float,
    bc_type: str = "neumann",
    upwind: bool = True,
) -> sparse.csr_matrix:
    """
    Build advection matrix from geometry object.

    1D only. For nD, use Semi-Lagrangian interpolation/splatting.

    Args:
        geometry: A `CartesianGrid` with uniform spacing; any other is refused
        velocity: Velocity field matching geometry shape
        dt: Time step
        bc_type: Boundary condition type ('neumann' or 'dirichlet'); a geometry with a periodic axis is refused
        upwind: Whether to use upwind scheme

    Returns:
        Sparse CSR matrix for advection

    Raises:
        NotImplementedError: If geometry dimension > 1
    """
    dim = geometry.dimension
    if dim != 1:
        raise NotImplementedError(
            f"Matrix-based advection for {dim}D not implemented. "
            "Use Semi-Lagrangian interpolation/splatting for nD advection."
        )

    _refuse_periodic_from_geometry(geometry, "build_advection_matrix_from_geometry")
    grid_shape = geometry.get_grid_shape()
    spacing = require_uniform_grid(geometry, "build_advection_matrix_from_geometry").get_grid_spacing()

    Nx = grid_shape[0]
    dx = spacing[0]

    return build_advection_matrix_1d(Nx, dx, velocity, dt, bc_type, upwind)


# =============================================================================
# Operator Splitting Utilities
# =============================================================================


def verify_operator_splitting_adjoint(
    A_adv_hjb: sparse.spmatrix | NDArray,
    A_diff_hjb: sparse.spmatrix | NDArray,
    A_adv_fp: sparse.spmatrix | NDArray,
    A_diff_fp: sparse.spmatrix | NDArray,
    rtol: float = 1e-10,
) -> dict:
    """
    Verify adjoint consistency for operator splitting scheme.

    For operator splitting: L = L_adv + L_diff
    Adjoint requires: (L_adv)^* = L_adv_fp and (L_diff)^* = L_diff_fp

    Args:
        A_adv_hjb: HJB advection operator
        A_diff_hjb: HJB diffusion operator
        A_adv_fp: FP advection operator
        A_diff_fp: FP diffusion operator
        rtol: Tolerance

    Returns:
        Dictionary with verification results for each component.
    """
    adv_ok, adv_err = check_operator_adjoint(A_adv_hjb, A_adv_fp, rtol)
    diff_ok, diff_err = check_operator_adjoint(A_diff_hjb, A_diff_fp, rtol)

    return {
        "advection_adjoint": adv_ok,
        "advection_error": adv_err,
        "diffusion_adjoint": diff_ok,
        "diffusion_error": diff_err,
        "overall_adjoint": adv_ok and diff_ok,
    }
