"""Boundary condition enforcement for FP FDM discretization.

This module provides boundary condition handling for the Fokker-Planck finite difference solver. It implements the
no-flux (zero normal flux) condition.

Functions:
    add_boundary_no_flux_entries_conservative: the wall row of divergence_upwind, also named
    add_boundary_no_flux_entries_divergence_upwind

    The wall row of divergence_centered is in fp_fdm_alg_divergence_centered.py.

Mathematical Background:
    No-flux BC for FP: J.n = 0 where J = v*m - grad(D*m) (v*m - D*grad(m) for a constant D)
    This ensures mass conservation at domain boundaries.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np


def add_boundary_no_flux_entries_conservative(
    row_indices: list[int],
    col_indices: list[int],
    data_values: list[float],
    flat_idx: int,
    multi_idx: tuple[int, ...],
    shape: tuple[int, ...],
    ndim: int,
    dt: float,
    diffusion: Sequence[float],
    coupling_coefficient: float,
    spacing: tuple[float, ...],
    u_flat: np.ndarray,
    grid: Any,
    interface_velocity: np.ndarray | None = None,
) -> None:
    """
    Add matrix entries for boundary grid point with no-flux BC using CONSERVATIVE Flux FDM.

    No-flux BC: Total flux J = alpha*m - grad(D*m) = 0 at boundary.

    For conservative scheme:
    - Boundary flux F_{boundary} = 0 (enforced exactly)
    - Interior flux uses standard upwind selection
    - The wall row is divided by the wall's control volume ``dx/2``, not ``dx``, so the flux telescopes against the
      trapezoid weights.
    """
    # Diagonal term (time derivative)
    diagonal_value = 1.0 / dt

    # For each dimension, check if we're at a boundary in that dimension
    for d in range(ndim):
        dx = spacing[d]
        D = diffusion[d]

        at_left_boundary = multi_idx[d] == 0
        at_right_boundary = multi_idx[d] == shape[d] - 1
        at_interior_in_d = not (at_left_boundary or at_right_boundary)

        if at_interior_in_d:
            # Standard interior flux stencil in this dimension
            multi_idx_plus = list(multi_idx)
            multi_idx_minus = list(multi_idx)
            multi_idx_plus[d] = multi_idx[d] + 1
            multi_idx_minus[d] = multi_idx[d] - 1

            flat_idx_plus = grid.get_index(tuple(multi_idx_plus))
            flat_idx_minus = grid.get_index(tuple(multi_idx_minus))

            u_plus = u_flat[flat_idx_plus]
            u_minus = u_flat[flat_idx_minus]
            u_center = u_flat[flat_idx]

            # Diffusion (conservative centered differences)
            diagonal_value += 2 * D / (dx * dx)

            row_indices.append(flat_idx)
            col_indices.append(flat_idx_plus)
            data_values.append(-D / (dx * dx))

            row_indices.append(flat_idx)
            col_indices.append(flat_idx_minus)
            data_values.append(-D / (dx * dx))

            # Conservative flux advection
            # interface_velocity[d][i] = face velocity at (i+1/2)
            if interface_velocity is not None:
                alpha_right = float(interface_velocity[d][multi_idx])
                alpha_left = float(interface_velocity[d][tuple(multi_idx_minus)])
            else:
                alpha_right = -coupling_coefficient * (u_plus - u_center) / dx
                alpha_left = -coupling_coefficient * (u_center - u_minus) / dx

            # Right flux F_{i+1/2}
            if alpha_right >= 0:
                diagonal_value += alpha_right / dx
            else:
                row_indices.append(flat_idx)
                col_indices.append(flat_idx_plus)
                data_values.append(alpha_right / dx)

            # Left flux -F_{i-1/2}
            if alpha_left >= 0:
                row_indices.append(flat_idx)
                col_indices.append(flat_idx_minus)
                data_values.append(-alpha_left / dx)
            else:
                diagonal_value += -alpha_left / dx

        elif at_left_boundary:
            # Left boundary: F_{-1/2} = 0 (no-flux), only interior flux F_{1/2}
            multi_idx_plus = list(multi_idx)
            multi_idx_plus[d] = multi_idx[d] + 1

            flat_idx_plus = grid.get_index(tuple(multi_idx_plus))
            u_plus = u_flat[flat_idx_plus]
            u_center = u_flat[flat_idx]

            # The wall node owns half a cell: `TensorProductGrid` puts x_0 on the wall, so node 0's control volume is
            # [0, h/2]. F_{1/2} = -D*(m_1 - m_0)/dx and F_{-1/2} = 0, over the volume dx/2:
            # (F_{1/2} - F_{-1/2}) / (dx/2) = -2*D*(m_1 - m_0)/dx**2
            #
            # The trapezoid weights are these control volumes, h/2 at each end node and h inside, so the flux telescopes
            # against them and the scheme conserves the trapezoid mass, not `sum(m)*dx`.
            #
            # In nD, corners included, the face areas cancel against the volume, leaving each dimension divided by its
            # own width, which is what this per-dimension loop does.
            wall_vol = dx / 2.0
            diagonal_value += D / (dx * wall_vol)

            row_indices.append(flat_idx)
            col_indices.append(flat_idx_plus)
            data_values.append(-D / (dx * wall_vol))

            # Conservative flux advection: only F_{1/2}, no F_{-1/2} (zero flux at boundary)
            # interface_velocity[d][i] = face velocity at (i+1/2)
            if interface_velocity is not None:
                alpha_right = float(interface_velocity[d][multi_idx])
            else:
                alpha_right = -coupling_coefficient * (u_plus - u_center) / dx

            if alpha_right >= 0:
                # Outflow to right
                diagonal_value += alpha_right / wall_vol
            else:
                # Inflow from right
                row_indices.append(flat_idx)
                col_indices.append(flat_idx_plus)
                data_values.append(alpha_right / wall_vol)

            # The left flux is zero (no-flux BC). The advection divides by the same half volume as the diffusion above.

        elif at_right_boundary:
            # Right boundary: F_{N+1/2} = 0 (no-flux), only interior flux F_{N-1/2}
            multi_idx_minus = list(multi_idx)
            multi_idx_minus[d] = multi_idx[d] - 1

            flat_idx_minus = grid.get_index(tuple(multi_idx_minus))
            u_minus = u_flat[flat_idx_minus]
            u_center = u_flat[flat_idx]

            # Half-cell volume at the wall, for the reason given in the left branch.
            wall_vol = dx / 2.0
            diagonal_value += D / (dx * wall_vol)

            row_indices.append(flat_idx)
            col_indices.append(flat_idx_minus)
            data_values.append(-D / (dx * wall_vol))

            # Conservative flux advection: only -F_{N-1/2}, no F_{N+1/2} (zero flux at boundary)
            # interface_velocity[d][i-1] = face velocity at (i-1/2)
            if interface_velocity is not None:
                alpha_left = float(interface_velocity[d][tuple(multi_idx_minus)])
            else:
                alpha_left = -coupling_coefficient * (u_center - u_minus) / dx

            if alpha_left >= 0:
                # Inflow from left
                row_indices.append(flat_idx)
                col_indices.append(flat_idx_minus)
                data_values.append(-alpha_left / wall_vol)
            else:
                # Outflow to left
                diagonal_value += -alpha_left / wall_vol

            # The right flux is zero, over the same half volume as above.

    # Add diagonal entry
    row_indices.append(flat_idx)
    col_indices.append(flat_idx)
    data_values.append(diagonal_value)


# Alias
add_boundary_no_flux_entries_divergence_upwind = add_boundary_no_flux_entries_conservative
