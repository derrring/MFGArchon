"""
Internal: Tensor Calculus Operators for Regular Grids.

Function-based differential operators (gradient, laplacian, divergence, etc.) for structured grids.

Public API: Use ``mfgarchon.operators`` (LinearOperator classes) instead.

References:
-----------
- LeVeque (2007): Finite Difference Methods for ODEs and PDEs
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from mfgarchon.operators.differential.advection import velocity_boundary_conditions
from mfgarchon.operators.stencils.finite_difference import (
    divergence_upwind_by_velocity,
    fix_boundaries_one_sided,
    gradient_central,
    gradient_upwind,
    gradient_upwind_by_velocity,
)

# =============================================================================
# Note: This module is internal infrastructure. Not re-exported from
# utils.numerical.__init__. Public API: mfgarchon.operators.
# =============================================================================

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mfgarchon.geometry.boundary import BoundaryFace
    from mfgarchon.geometry.boundary.conditions import BoundaryConditions


# =============================================================================
# Type Aliases
# =============================================================================

GradientScheme = Literal["central", "upwind", "one_sided"]
AdvectionScheme = Literal["gradient", "divergence"]
AdvectionMethod = Literal["centered", "upwind"]


# =============================================================================
# First-Order Operators: Gradient
# =============================================================================


def gradient(
    u: NDArray,
    spacings: list[float] | tuple[float, ...],
    scheme: GradientScheme = "central",
    bc: BoundaryConditions | None = None,
    time: float | None = None,
    periods: dict[int, float] | None = None,
) -> list[NDArray]:
    """
    Compute spatial gradient ∇u on regular grid.

    Parameters
    ----------
    u : NDArray
        Scalar field, shape (N0, N1, ..., Nd-1)
    spacings : list[float]
        Grid spacing per dimension [h0, h1, ..., hd-1]
    scheme : {"central", "upwind", "one_sided"}
        Difference scheme:
        - "central": Second-order central differences (default)
        - "upwind": Godunov upwind (monotone, first-order)
        - "one_sided": 2nd-order one-sided at edges (forward at left, backward at right)
    bc : BoundaryConditions, optional
        Boundary conditions of the faces of the axes that do not wrap. None governs no face.
    time : float
        Current time for time-dependent BCs.
    periods : dict[int, float], optional
        The periodic axes of the grid the field lives on, each with its period, as ``periodic_axes(geometry)`` gives
        them; `wrapped_axes` states what None and ``{}`` mean. ``bc`` governs the faces of the others.

    Returns
    -------
    list[NDArray]
        Gradient components [∂u/∂x0, ∂u/∂x1, ...], each with shape of u.

    Examples
    --------
    >>> u = np.sin(np.linspace(0, 2*np.pi, 100, endpoint=False))
    >>> du_dx = gradient(u, spacings=[2*np.pi/100], periods={0: 2*np.pi})[0]

    >>> # 2D with BC
    >>> from mfgarchon.geometry.boundary import neumann_bc
    >>> u_2d = np.random.rand(32, 32)
    >>> grad = gradient(u_2d, [0.1, 0.1], bc=neumann_bc(dimension=2))
    """
    dimension = u.ndim

    u_work = _apply_ghost_cells_nd(u, bc, time, spacings, periods=periods)

    gradients = []
    for d in range(dimension):
        h = spacings[d]
        if h < 1e-14:
            gradients.append(np.zeros_like(u))
            continue

        # Compute gradient with selected scheme
        if scheme == "central":
            grad_d = gradient_central(u_work, d, h)
        elif scheme == "upwind":
            grad_d = gradient_upwind(u_work, d, h)
        elif scheme == "one_sided":
            grad_d = gradient_central(u_work, d, h)
            grad_d = fix_boundaries_one_sided(grad_d, u_work, d, h)
        else:
            raise ValueError(f"Unknown gradient scheme: {scheme}")

        gradients.append(_extract_interior(grad_d, dimension))

    return gradients


def gradient_simple(
    u: NDArray,
    spacings: list[float] | tuple[float, ...],
) -> list[NDArray]:
    """
    Simple central difference gradient without BC handling.

    Fast path for cases where BC is handled separately
    (e.g., particle methods).

    Parameters
    ----------
    u : NDArray
        Scalar field on grid.
    spacings : list[float]
        Grid spacing per dimension.

    Returns
    -------
    list[NDArray]
        Gradient components per dimension.
    """
    gradients = []
    for d in range(u.ndim):
        h = spacings[d]
        if h > 1e-14:
            grad_d = (np.roll(u, -1, axis=d) - np.roll(u, 1, axis=d)) / (2 * h)
        else:
            grad_d = np.zeros_like(u)
        gradients.append(grad_d)

    return gradients


# =============================================================================
# First-Order Operators: Divergence
# =============================================================================


def divergence(
    F: list[NDArray] | tuple[NDArray, ...],
    spacings: list[float] | tuple[float, ...],
    bc: BoundaryConditions | None = None,
    time: float | None = None,
    periods: dict[int, float] | None = None,
) -> NDArray:
    """
    Compute divergence ∇·F of a vector field.

    Parameters
    ----------
    F : list[NDArray]
        Vector field components [F0, F1, ...], each with shape (N0, N1, ...).
    spacings : list[float]
        Grid spacing per dimension.
    bc : BoundaryConditions, optional
        Boundary conditions.
    time : float
        Current time for time-dependent BCs.
    periods : dict[int, float], optional
        The periodic axes of the grid the field lives on, each with its period, as ``periodic_axes(geometry)`` gives
        them; `wrapped_axes` states what None and ``{}`` mean. ``bc`` governs the faces of the others.

    Returns
    -------
    NDArray
        Divergence scalar field, ∇·F = ∂F0/∂x0 + ∂F1/∂x1 + ...

    Examples
    --------
    >>> Fx = np.ones((32, 32))  # Constant x-velocity
    >>> Fy = np.zeros((32, 32))  # Zero y-velocity
    >>> div_F = divergence([Fx, Fy], spacings=[0.1, 0.1], periods={0: 3.2, 1: 3.2})
    """
    dimension = len(F)

    div = np.zeros_like(F[0])

    for d in range(dimension):
        h = spacings[d]
        if h < 1e-14:
            continue

        F_d_work = _apply_ghost_cells_nd(F[d], bc, time, spacings, periods=periods)

        # Central difference for divergence: ∂F_d/∂x_d
        dF_d = (np.roll(F_d_work, -1, d) - np.roll(F_d_work, 1, d)) / (2 * h)

        div += _extract_interior(dF_d, dimension)

    return div


# =============================================================================
# Second-Order Operators: Laplacian
# =============================================================================


def laplacian(
    u: NDArray,
    spacings: list[float] | tuple[float, ...],
    bc: BoundaryConditions | None = None,
    time: float | None = None,
    geometry: Any = None,
    periods: dict[int, float] | None = None,
) -> NDArray:
    """
    Compute Laplacian Δu = ∇·∇u on regular grid.

    Uses standard 3-point stencil per dimension:
        ∂²u/∂x² ≈ (u[i+1] - 2u[i] + u[i-1]) / h²

    Parameters
    ----------
    u : NDArray
        Scalar field on grid.
    spacings : list[float]
        Grid spacing per dimension.
    bc : BoundaryConditions, optional
        Boundary conditions.
    time : float
        Current time for time-dependent BCs.
    geometry : grid, optional
        The grid ``u`` lives on, on which the face owner decides a ``region`` or ``sdf_region`` placement; without it,
        the grid ``bc`` is bound to, if any. Its periodic axes wrap.
    periods : dict[int, float], optional
        The periodic axes of the grid the field lives on, each with its period, as ``periodic_axes(geometry)`` gives
        them; `wrapped_axes` states what None and ``{}`` mean. ``bc`` governs the faces of the others.

    Returns
    -------
    NDArray
        Laplacian with same shape as u.

    Examples
    --------
    >>> # u = x² + y², Δu = 4
    >>> u = X**2 + Y**2
    >>> lap = laplacian(u, spacings=[dx, dy], bc=dirichlet_bc(dimension=2, value=0.0))
    """

    u_work = _apply_ghost_cells_nd(u, bc, time, spacings, geometry, periods)

    lap = np.zeros_like(u_work)

    for d in range(u.ndim):
        h = spacings[d]
        if h > 1e-14:
            lap += (np.roll(u_work, -1, d) - 2 * u_work + np.roll(u_work, 1, d)) / (h * h)

    return _extract_interior(lap, u.ndim)


# =============================================================================
# Second-Order Operators: Hessian
# =============================================================================


def hessian(
    u: NDArray,
    spacings: list[float] | tuple[float, ...],
    bc: BoundaryConditions | None = None,
    time: float | None = None,
    periods: dict[int, float] | None = None,
) -> NDArray:
    """
    Compute Hessian tensor ∇²u = [∂²u/∂xᵢ∂xⱼ].

    Parameters
    ----------
    u : NDArray
        Scalar field, shape (N0, N1, ..., Nd-1).
    spacings : list[float]
        Grid spacing per dimension.
    bc : BoundaryConditions, optional
        Boundary conditions.
    time : float
        Current time for time-dependent BCs.
    periods : dict[int, float], optional
        The periodic axes of the grid the field lives on, each with its period, as ``periodic_axes(geometry)`` gives
        them; `wrapped_axes` states what None and ``{}`` mean. ``bc`` governs the faces of the others.

    Returns
    -------
    NDArray
        Hessian tensor, shape (*u.shape, d, d).

    Examples
    --------
    >>> u = X**2 + Y**2  # Shape (Nx, Ny)
    >>> H = hessian(u, [dx, dy], bc=dirichlet_bc(dimension=2, value=0.0))  # Shape (Nx, Ny, 2, 2)
    >>> # H[..., 0, 0] = ∂²u/∂x² = 2
    >>> # H[..., 1, 1] = ∂²u/∂y² = 2
    >>> # H[..., 0, 1] = ∂²u/∂x∂y = 0
    """
    d = u.ndim

    u_work = _apply_ghost_cells_nd(u, bc, time, spacings, periods=periods)

    # Initialize Hessian tensor
    hess_shape = (*u.shape, d, d)
    H = np.zeros(hess_shape, dtype=u.dtype)

    for i in range(d):
        hi = spacings[i]
        if hi < 1e-14:
            continue

        for j in range(d):
            hj = spacings[j]
            if hj < 1e-14:
                continue

            if i == j:
                # Diagonal: ∂²u/∂xᵢ²
                d2u = (np.roll(u_work, -1, i) - 2 * u_work + np.roll(u_work, 1, i)) / (hi * hi)
            else:
                # Off-diagonal: ∂²u/∂xᵢ∂xⱼ (mixed derivative)
                # Use central differences in both directions
                d2u = (
                    np.roll(np.roll(u_work, -1, i), -1, j)
                    - np.roll(np.roll(u_work, -1, i), 1, j)
                    - np.roll(np.roll(u_work, 1, i), -1, j)
                    + np.roll(np.roll(u_work, 1, i), 1, j)
                ) / (4 * hi * hj)

            H[..., i, j] = _extract_interior(d2u, d)

    return H


# =============================================================================
# Coefficient Operators: Diffusion (Unified)
# =============================================================================


def diffusion(
    u: NDArray,
    coeff: float | NDArray,
    spacings: list[float] | tuple[float, ...],
    bc: BoundaryConditions | None = None,
    time: float | None = None,
    geometry: Any = None,
    periods: dict[int, float] | None = None,
) -> NDArray:
    """
    Compute diffusion ∇·(Σ∇u) with automatic dispatch based on coefficient type.

    This is the unified diffusion operator that handles both isotropic and
    anisotropic cases. The coefficient type determines the computation:

        - scalar D      → isotropic:  D·Δu = ∇·(D·I∇u)  (coeff is D, not σ)
        - (d,d) matrix  → anisotropic: ∇·(D∇u) with constant tensor
        - (*shape,d,d)  → spatially varying anisotropic diffusion

    Parameters
    ----------
    u : NDArray
        Scalar field, shape (N0, N1, ..., Nd-1).
    coeff : float | NDArray
        Diffusion coefficient:
        - scalar D: isotropic diffusion D·Δu (coeff is the diffusion D, not σ)
        - (d, d) array: Constant diffusion tensor D
        - (*u.shape, d, d) array: Spatially varying tensor D(x)
    spacings : list[float]
        Grid spacing per dimension [h0, h1, ..., hd-1].
    bc : BoundaryConditions, optional
        Boundary conditions.
    time : float
        Current time for time-dependent BCs.
    geometry : grid, optional
        The grid ``u`` lives on, on which the face owner decides a ``region`` or ``sdf_region`` placement; without it,
        the grid ``bc`` is bound to, if any. Its periodic axes wrap.
    periods : dict[int, float], optional
        The periodic axes of the grid the field lives on, each with its period, as ``periodic_axes(geometry)`` gives
        them; `wrapped_axes` states what None and ``{}`` mean. ``bc`` governs the faces of the others. A ``bc`` that
        names a face of an axis that wraps, or carries any condition when every axis wraps, is refused.

    Returns
    -------
    NDArray
        Diffusion term ∇·(Σ∇u), same shape as u.

    Notes
    -----
    For isotropic diffusion with scalar D, the fast path uses the Laplacian:
        D·Δu = D·(∂²u/∂x² + ∂²u/∂y² + ...)

    For anisotropic diffusion with tensor Σ, the full operator is computed:
        ∇·(Σ∇u) = Σᵢ ∂/∂xᵢ (Σⱼ Σᵢⱼ ∂u/∂xⱼ)

    Examples
    --------
    >>> # Isotropic diffusion: D = 0.1
    >>> diff = diffusion(u, 0.1, [dx, dy], bc=bc)
    >>>
    >>> # Anisotropic: stronger in x than y
    >>> Sigma = np.array([[0.2, 0.0], [0.0, 0.05]])
    >>> diff = diffusion(u, Sigma, [dx, dy], bc=bc)
    >>>
    >>> # Spatially varying
    >>> Sigma_field = np.zeros((*u.shape, 2, 2))
    >>> Sigma_field[..., 0, 0] = sigma_x  # σ_xx(x,y)
    >>> Sigma_field[..., 1, 1] = sigma_y  # σ_yy(x,y)
    >>> diff = diffusion(u, Sigma_field, [dx, dy], bc=bc)
    """
    from mfgarchon.geometry.boundary.conditions import bound_to, wrapped_axes

    d = u.ndim
    bc = bound_to(bc, geometry)
    periods = wrapped_axes(bc, geometry, periods, dimension=d)

    # Dispatch based on coefficient type. coeff is the PDE diffusion tensor D, applied directly and squared on no
    # branch: `diffusion_from_volatility` is the one owner of the conversion from sigma.
    if np.isscalar(coeff):
        # Isotropic: D·Δu (fast path)
        lap = laplacian(u, spacings, bc=bc, time=time, geometry=geometry, periods=periods)
        return float(coeff) * lap

    coeff = np.asarray(coeff)

    if coeff.ndim == 0:
        # 0-d array (scalar D wrapped in array)
        lap = laplacian(u, spacings, bc=bc, time=time, geometry=geometry, periods=periods)
        return float(coeff) * lap

    if coeff.ndim == 1 and len(coeff) == d:
        # Diagonal diffusion tensor: [D_0, D_1, ...] → diag(D) (values are D_i, used directly).
        # Convert to full tensor for uniform handling.
        Sigma = np.diag(coeff)
        return _diffusion_tensor(u, Sigma, spacings, bc, time, geometry, periods)

    if coeff.ndim == 2 and coeff.shape == (d, d):
        # Constant tensor Σ
        return _diffusion_tensor(u, coeff, spacings, bc, time, geometry, periods)

    if coeff.shape == (*u.shape, d, d):
        # Spatially varying tensor Σ(x)
        return _diffusion_tensor(u, coeff, spacings, bc, time, geometry, periods)

    raise ValueError(
        f"Invalid coefficient shape {coeff.shape} for {d}D field. "
        f"Expected scalar, ({d},), ({d},{d}), or {(*u.shape, d, d)}."
    )


def _at(part: int | slice, axis: int, dimension: int) -> tuple[int | slice, ...]:
    """The index that takes ``part`` of one axis and the whole of the others."""
    index: list[int | slice] = [slice(None)] * dimension
    index[axis] = part
    return tuple(index)


def _no_flux_faces(
    bc: BoundaryConditions | None, dimension: int, geometry: Any, periods: dict[int, float]
) -> list[BoundaryFace]:
    """The faces that are NO_FLUX, as the face owner says. NEUMANN(0) is not one: it states ``dm/dn = 0``, and no-flux
    ``(D grad m).n = 0``. The two are one condition where the tensor is diagonal."""
    from mfgarchon.geometry.boundary import BCType, BoundaryFace

    if bc is None:
        return []
    uniform = bc.uniform_segment  # one condition on every face, read with no placement and so no geometry
    walls = (BoundaryFace(axis, side) for axis in range(dimension) if axis not in periods for side in ("min", "max"))
    return [face for face in walls if (uniform or bc.segment_for_face(face, geometry)).bc_type == BCType.NO_FLUX]


def _flux_between(
    left: slice, right: slice, u: NDArray, normal: NDArray, cross: NDArray, spacing: float, axis: int
) -> NDArray:
    """The flux through the faces between the nodes ``left`` and the nodes ``right`` of an axis: ``normal`` is ``D_ii``
    and ``cross`` the sum of ``D_ij d_j u`` over the other axes, both at the nodes."""
    a, b = _at(left, axis, u.ndim), _at(right, axis, u.ndim)
    return 0.5 * ((normal[a] + normal[b]) * (u[b] - u[a]) / spacing + cross[a] + cross[b])


def _diffusion_tensor(
    u: NDArray,
    tensor: NDArray,
    spacings: list[float] | tuple[float, ...],
    bc: BoundaryConditions | None,
    time: float | None,
    geometry: Any,
    periods: dict[int, float],
) -> NDArray:
    """``div(D grad u)`` in any dimension, as the balance of the fluxes through the faces of each node's cell.

    Through the face between two nodes of axis i the flux is the mean of ``D_ii`` times the difference, and for the other
    axes the mean over the two nodes of ``D_ij`` times the centred difference along j. A wall is a node, so its cell is
    half a cell wide, and the flux through the wall is ``D grad u`` at the node with the ghost value beyond it: 0 through
    a no-flux wall, along which the difference across it is the one-sided one.

    The fluxes telescope, so under no-flux and on a periodic axis the operator conserves the trapezoid sum. For a
    symmetric D it is then self-adjoint in that sum, and for a positive semidefinite one nowhere positive:
    ``-<u, div(D grad u)>`` is the sum of the nodes' energies.
    """
    from mfgarchon.geometry.boundary.periodic import periodic_spans

    d = u.ndim
    no_flux = _no_flux_faces(bc, d, geometry, periods)
    padded = _apply_ghost_cells_nd(u, bc, time, spacings, geometry=geometry, periods=periods)
    for face in no_flux:
        # with this ghost value the centred difference at the wall is the one-sided one
        ghost, wall, inside = (0, 1, 2) if face.side == "min" else (-1, -2, -3)
        padded[_at(ghost, face.axis, d)] = 2 * padded[_at(wall, face.axis, d)] - padded[_at(inside, face.axis, d)]

    def shifted(axis: int, part: slice) -> NDArray:
        index = [slice(1, -1)] * d
        index[axis] = part
        return padded[tuple(index)]

    slopes = [(shifted(j, slice(2, None)) - shifted(j, slice(None, -2))) / (2 * spacings[j]) for j in range(d)]
    tensor = np.broadcast_to(tensor, (*u.shape, d, d))
    result = np.zeros(u.shape)
    for i, (n, span) in enumerate(zip(u.shape, periodic_spans(periods, u.shape, spacings), strict=True)):
        normal = tensor[..., i, i]
        cross = np.zeros(u.shape)
        for j in range(d):
            if j != i and np.any(tensor[..., i, j]):
                cross += tensor[..., i, j] * slopes[j]

        inner = _flux_between(slice(None, -1), slice(1, None), u, normal, cross, spacings[i], i)
        widths = np.full(n, spacings[i])
        if span is not None:
            seam = _flux_between(slice(span - 1, span), slice(0, 1), u, normal, cross, spacings[i], i)
            # the last node of an axis that repeats its first is the first again, and its next face is the first's
            last = seam if span == n else inner[_at(slice(0, 1), i, d)]
            fluxes = np.concatenate([seam, inner, last], axis=i)
        else:
            through = normal * slopes[i] + cross
            low, high = through[_at(slice(0, 1), i, d)], through[_at(slice(-1, None), i, d)]
            closed = {face.side for face in no_flux if face.axis == i}
            fluxes = np.concatenate(
                [
                    np.zeros_like(low) if "min" in closed else low,
                    inner,
                    np.zeros_like(high) if "max" in closed else high,
                ],
                axis=i,
            )
            widths[0] = widths[-1] = spacings[i] / 2
        result += np.diff(fluxes, axis=i) / widths.reshape([n if axis == i else 1 for axis in range(d)])
    return result


# =============================================================================
# Transport Operators: Advection
# =============================================================================


def advection(
    m: NDArray,
    v: list[NDArray] | tuple[NDArray, ...],
    spacings: list[float] | tuple[float, ...],
    form: AdvectionScheme = "gradient",
    method: AdvectionMethod = "upwind",
    bc: BoundaryConditions | None = None,
    time: float | None = None,
    periods: dict[int, float] | None = None,
) -> NDArray:
    """
    Compute advection term for transport equation.

    Two mathematical forms:
        - "gradient": v·∇m (non-conservative, used in HJB)
        - "divergence": ∇·(vm) (conservative, used in FP)

    Parameters
    ----------
    m : NDArray
        Scalar field being advected.
    v : list[NDArray]
        Velocity components [v0, v1, ...].
    spacings : list[float]
        Grid spacing per dimension.
    form : {"gradient", "divergence"}
        Mathematical form of advection term.
    method : {"centered", "upwind"}
        Spatial discretization scheme.
    bc : BoundaryConditions, optional
        Boundary conditions.
    time : float
        Current time for time-dependent BCs.
    periods : dict[int, float], optional
        The periodic axes of the grid the field lives on, each with its period, as ``periodic_axes(geometry)`` gives
        them; `wrapped_axes` states what None and ``{}`` mean. ``bc`` governs the faces of the others.

    Returns
    -------
    NDArray
        Advection term, same shape as m.

    Notes
    -----
    For incompressible flow (∇·v = 0), both forms are equivalent:
        v·∇m = ∇·(vm) - m(∇·v) = ∇·(vm)

    Examples
    --------
    >>> # FP advection: dm/dt + ∇·(vm) = ...
    >>> adv = advection(m, [vx, vy], [dx, dy], form="divergence", bc=bc)
    """
    dimension = len(v)

    if form == "gradient":
        # v·∇m
        if method == "upwind":
            # By the sign of the velocity: `gradient(scheme="upwind")` is the HJB momentum rule, which selects on the
            # sign of the field and is non-monotone for transport.
            m_work = _apply_ghost_cells_nd(m, bc, time, spacings, periods=periods)
            result = np.zeros_like(m_work)
            for d in range(dimension):
                if spacings[d] < 1e-14:
                    continue
                v_d = _apply_ghost_cells_nd(v[d], velocity_boundary_conditions(bc), time, spacings, periods=periods)
                result += v_d * gradient_upwind_by_velocity(m_work, v_d, d, spacings[d])
            return _extract_interior(result, dimension)

        grad_m = gradient(m, spacings, scheme="central", bc=bc, time=time, periods=periods)
        result = np.zeros_like(m)
        for d in range(dimension):
            result += v[d] * grad_m[d]
        return result

    elif form == "divergence":
        # ∇·(vm)
        if method == "upwind":
            return _divergence_upwind(m, v, spacings, bc, time, periods)
        return divergence([v[d] * m for d in range(dimension)], spacings, bc=bc, time=time, periods=periods)

    else:
        raise ValueError(f"Unknown advection form: {form}")


# =============================================================================
# Private Helper Functions
# =============================================================================


def _apply_ghost_cells_nd(
    u: NDArray,
    bc: BoundaryConditions | None,
    time: float | None,
    spacings: list[float] | tuple[float, ...],
    geometry: Any = None,
    periods: dict[int, float] | None = None,
) -> NDArray:
    """One ghost layer at the grid's spacing: the periodic axes wrapped, the others from ``bc``, on ``geometry`` when
    given."""
    from mfgarchon.geometry.boundary import pad_array_with_ghosts

    return pad_array_with_ghosts(u, bc, ghost_depth=1, time=time, geometry=geometry, spacing=spacings, periods=periods)


def _extract_interior(u_padded: NDArray, dimension: int) -> NDArray:
    """Extract interior from padded array (remove ghost cells)."""
    slices = [slice(1, -1)] * dimension
    return u_padded[tuple(slices)]


def _divergence_upwind(
    m: NDArray,
    v: list[NDArray],
    spacings: list[float] | tuple[float, ...],
    bc: BoundaryConditions | None,
    time: float | None,
    periods: dict[int, float] | None = None,
) -> NDArray:
    """Upwind divergence ``div(v m)``, padding the density with ``bc`` and the velocity with its edge value; a
    periodic axis wraps both."""
    dimension = len(v)

    div = np.zeros_like(m)
    m_work = _apply_ghost_cells_nd(m, bc, time, spacings, periods=periods)

    for d in range(dimension):
        h = spacings[d]
        if h < 1e-14:
            continue

        v_d_work = _apply_ghost_cells_nd(v[d], velocity_boundary_conditions(bc), time, spacings, periods=periods)
        div += _extract_interior(divergence_upwind_by_velocity(m_work, v_d_work, d, h), dimension)

    return div
