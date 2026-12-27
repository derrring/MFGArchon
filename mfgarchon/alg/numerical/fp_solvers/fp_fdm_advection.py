"""Advection term discretization for FP FDM solver.

This module provides advection term computation using upwind schemes
for the Fokker-Planck finite difference solver.

Functions:
    drift_from_value_function: alpha = -coupling_coefficient * grad(U)
    compute_advection_from_drift_nd: Compute div(alpha * m)
    outflow_rate_nd: each node's upwind outflow over the spacing, for an explicit step's limit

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


def drift_from_value_function(U: np.ndarray, coupling_coefficient: float, geometry: CartesianGrid) -> np.ndarray:
    """The drift ``-coupling_coefficient * grad(U)`` at the nodes of ``geometry``, shape ``(ndim, *U.shape)``, with the
    gradient of `gradient_central_on_axis`."""
    spans = periodic_axis_spans(geometry)
    return np.stack(
        [
            -coupling_coefficient * gradient_central_on_axis(U, d, dx, spans[d], 1)
            for d, dx in enumerate(geometry.get_grid_spacing())
        ],
        axis=0,
    )


def _velocity_field(drift: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """``drift`` as one component per axis, ``(ndim, *shape)``."""
    ndim = len(shape)
    if ndim == 1:
        # 1D: drift is scalar field
        if drift.ndim == 1:
            return np.expand_dims(drift, axis=0)  # (1, N)
        if drift.ndim == 2 and drift.shape[0] == 1:
            return drift
        return np.expand_dims(drift.ravel(), axis=0)
    # nD: drift should be vector field (ndim, N1, N2, ...)
    if drift.ndim == ndim + 1 and drift.shape[0] == ndim:
        return drift
    if drift.ndim == ndim:
        # Scalar drift applied to first dimension only (simplified case)
        velocity_field = np.zeros((ndim, *shape))
        velocity_field[0] = drift
        return velocity_field
    raise ValueError(
        f"Drift shape {drift.shape} incompatible with {ndim}D grid. "
        f"Expected ({ndim}, ...) for vector drift or (...) for scalar drift."
    )


def outflow_rate_nd(drift: np.ndarray, geometry: CartesianGrid, shape: tuple[int, ...]) -> np.ndarray:
    """Each node's upwind outflow over the spacing, summed over the axes: ``sum_i |b_i| / h_i`` for a constant drift
    ``b`` away from the walls. A face's velocity is the mean of its two nodes', and a wall has none.

    It enters the stability limit of an explicit step. `advective_outflow_rate` is the same outflow over the control
    volume, half a spacing at a wall, and bounds the step that keeps every node non-negative.
    """
    rate = np.zeros(shape)
    spans = periodic_axis_spans(geometry)
    for d, (component, h) in enumerate(zip(_velocity_field(drift, shape), geometry.get_grid_spacing(), strict=True)):
        v = np.moveaxis(component, d, 0)
        faces = 0.5 * (v[:-1] + v[1:])
        if spans[d] is None:
            before = after = np.zeros_like(v[0])
        elif spans[d] == shape[d]:
            before = after = 0.5 * (v[-1] + v[0])
        else:  # the last node repeats the first
            before, after = faces[-1], faces[0]
        right, left = np.concatenate([faces, after[None]]), np.concatenate([before[None], faces])
        rate += np.moveaxis(np.maximum(right, 0.0) + np.maximum(-left, 0.0), 0, d) / h
    return rate


def compute_advection_from_drift_nd(
    M: np.ndarray,
    drift: np.ndarray,
    geometry: CartesianGrid,
    bc: BoundaryConditions | None,
    scheme: str = "upwind",
    mass_conservative: bool = False,
) -> np.ndarray:
    """
    Compute advection term div(alpha * m) of the drift alpha handed.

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
    The drift is used as handed. `drift_from_value_function` gives the one of a value function, -λ∇U. The operator is
    AdvectionOperator's divergence form ∇·(vm), upwinded by the velocity (not Godunov). In an explicit time step it has
    a CFL limit, which reads `outflow_rate_nd`.
    """
    from mfgarchon.operators import advection_operator

    # Create advection operator
    adv_op = advection_operator(
        geometry,
        _velocity_field(drift, M.shape),
        bc=bc,
        scheme=scheme,
        form="divergence",  # Conservative form: ∇·(vm)
        mass_conservative=mass_conservative,
    )

    # Apply operator
    return adv_op(M)
