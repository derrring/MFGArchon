"""Advection term discretization for FP FDM solver.

This module provides advection term computation using upwind schemes
for the Fokker-Planck finite difference solver.

Functions:
    compute_advection_term_nd: Compute div(alpha * m) using upwind scheme
    compute_advection_from_drift_nd: Compute div(alpha * m) with drift provided directly

Mathematical Background:
    Advection term: div(alpha * m)

    Two modes:
    1. MFG coupled: alpha = -coupling_coefficient * grad(U) (derived from HJB)
    2. Standalone FP: alpha provided directly by user

    Uses upwind scheme for stability in advection-dominated problems:
    - Positive velocity: backward difference (upwind from left)
    - Negative velocity: forward difference (upwind from right)

The explicit advection term is AdvectionOperator's. The implicit step's matrix is assembled in the fp_fdm_alg_*.py
files.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from mfgarchon.geometry.grids.tensor_grid import periodic_axis_spans
from mfgarchon.operators.stencils.finite_difference import gradient_central_on_axis

if TYPE_CHECKING:
    from mfgarchon.geometry.base import CartesianGrid
    from mfgarchon.geometry.boundary import BoundaryConditions


def compute_advection_term_nd(
    M: np.ndarray,
    U: np.ndarray,
    coupling_coefficient: float,
    geometry: CartesianGrid,
    boundary_conditions: BoundaryConditions | None,
    scheme: str = "upwind",
    mass_conservative: bool = False,
) -> np.ndarray:
    """
    Compute advection term div(alpha * m) where alpha = -coupling_coefficient * grad(U).

    This is the MFG-coupled mode where drift is derived from HJB value function U
    via Pontryagin's maximum principle.

    Parameters
    ----------
    M : np.ndarray
        Density field
    U : np.ndarray
        Value function from HJB equation
    coupling_coefficient : float
        Coupling coefficient for drift term (λ in v = -λ∇U)
    geometry : CartesianGrid
        The grid ``M`` and ``U`` live on
    boundary_conditions : BoundaryConditions or None
        The conditions on the faces of the axes ``geometry`` does not declare periodic
    scheme : str, optional
        Advection scheme: "upwind" (default) or "centered"
    mass_conservative : bool, optional
        If True (upwind only), use the discretely-conservative finite-volume divergence that zeroes the advective flux
        through no-flux walls, so density driven against a wall by strong drift does not leak mass. Default False
        takes the node-based divergence upwinded by the sign of the velocity.

    Returns
    -------
    np.ndarray
        Advection term div(alpha * m), same shape as M

    Notes
    -----
    The operator is AdvectionOperator's divergence form ∇·(vm), upwinded by the velocity (not Godunov). In an explicit
    time step it has a CFL limit.
    """
    from mfgarchon.operators import advection_operator

    # Drift from U: alpha_d = -coupling_coefficient * grad_U_d
    spans = periodic_axis_spans(geometry)
    drift_per_dim = []
    for d, dx in enumerate(geometry.get_grid_spacing()):
        grad_U_d = gradient_central_on_axis(U, d, dx, spans[d], 1)
        alpha_d = -coupling_coefficient * grad_U_d
        drift_per_dim.append(alpha_d)

    # Stack into (ndim, Nx, Ny, ...)
    velocity_field = np.stack(drift_per_dim, axis=0)

    # Create advection operator
    adv_op = advection_operator(
        geometry,
        velocity_field,
        bc=boundary_conditions,
        scheme=scheme,
        form="divergence",  # Conservative form: ∇·(vm)
        mass_conservative=mass_conservative,  # zero advective flux through no-flux walls
    )

    # Apply operator
    return adv_op(M)


def compute_advection_from_drift_nd(
    M: np.ndarray,
    drift: np.ndarray,
    geometry: CartesianGrid,
    bc: BoundaryConditions | None,
    scheme: str = "upwind",
    mass_conservative: bool = False,
) -> np.ndarray:
    """
    Compute advection term div(alpha * m) with drift alpha provided directly.

    This is the standalone FP mode where user provides drift field directly,
    without going through HJB value function.

    Parameters
    ----------
    M : np.ndarray
        Density field with shape (N1, N2, ..., Nd)
    drift : np.ndarray
        Drift field. For 1D: shape (N,) scalar drift.
        For nD: shape (ndim, N1, N2, ..., Nd) vector drift.
    geometry : CartesianGrid
        The grid ``M`` and ``drift`` live on
    bc : BoundaryConditions or None
        The conditions on the faces of the axes ``geometry`` does not declare periodic. None is refused unless every
        axis is periodic.
    scheme : str, optional
        Advection scheme: "upwind" (default) or "centered"
    mass_conservative : bool, optional
        If True (upwind only), use the discretely-conservative finite-volume divergence that zeroes the advective flux
        through no-flux walls, so a density driven against a wall by strong drift does not leak mass. Default False
        takes the node-based divergence upwinded by the sign of the velocity.

    Returns
    -------
    np.ndarray
        Advection term div(alpha * m), same shape as M

    Notes
    -----
    The provided drift is used without any conversion. For MFG systems where drift comes from HJB via v = -λ∇U, use
    compute_advection_term_nd instead.
    """
    from mfgarchon.operators import advection_operator

    ndim = M.ndim

    # Parse drift into per-dimension arrays and convert to velocity field
    if ndim == 1:
        # 1D: drift is scalar field
        if drift.ndim == 1:
            velocity_field = np.expand_dims(drift, axis=0)  # (1, N)
        elif drift.ndim == 2 and drift.shape[0] == 1:
            velocity_field = drift
        else:
            velocity_field = np.expand_dims(drift.ravel(), axis=0)
    else:
        # nD: drift should be vector field (ndim, N1, N2, ...)
        if drift.ndim == ndim + 1 and drift.shape[0] == ndim:
            velocity_field = drift
        elif drift.ndim == ndim:
            # Scalar drift applied to first dimension only (simplified case)
            velocity_field = np.zeros((ndim, *M.shape))
            velocity_field[0] = drift
        else:
            raise ValueError(
                f"Drift shape {drift.shape} incompatible with {ndim}D grid. "
                f"Expected ({ndim}, ...) for vector drift or (...) for scalar drift."
            )

    # Create advection operator
    adv_op = advection_operator(
        geometry,
        velocity_field,
        bc=bc,
        scheme=scheme,
        form="divergence",  # Conservative form: ∇·(vm)
        mass_conservative=mass_conservative,
    )

    # Apply operator
    return adv_op(M)
