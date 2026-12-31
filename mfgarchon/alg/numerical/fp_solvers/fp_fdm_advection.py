"""Advection term discretization for FP FDM solver.

This module provides advection term computation using upwind schemes
for the Fokker-Planck finite difference solver.

Functions:
    drift_from_value_function: alpha = -coupling_coefficient * grad(U)
    compute_advection_from_drift_nd: Compute div(alpha * m)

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
    return drift.reshape(1, -1) if len(shape) == 1 else drift


def compute_advection_from_drift_nd(
    M: np.ndarray,
    drift: np.ndarray,
    geometry: CartesianGrid,
    bc: BoundaryConditions | None,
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

    Returns
    -------
    np.ndarray
        Advection term div(alpha * m), same shape as M

    Notes
    -----
    The drift is used as handed. `drift_from_value_function` gives the one of a value function, -λ∇U. The operator is
    AdvectionOperator's finite-volume divergence ∇·(vm), upwinded by the velocity at the faces, with no flux through a
    wall. In an explicit time step it has a CFL limit, which reads `advective_outflow_rate`.
    """
    from mfgarchon.operators import advection_operator

    # Create advection operator
    adv_op = advection_operator(
        geometry,
        _velocity_field(drift, M.shape),
        bc=bc,
        scheme="upwind",
        form="divergence",
        mass_conservative=True,
    )

    # Apply operator
    return adv_op(M)
