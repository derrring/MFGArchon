"""
Ghost cell formula functions for FDM boundary conditions.

These functions compute ghost cell values for structured grid (FDM) solvers.
They implement the mathematical formulas for Dirichlet, Neumann, Robin,
no-flux, and extrapolation boundary conditions.

Note: This module is distinct from ghost.py, which provides ghost POINT
generation for meshfree methods (reflection-based). This module provides
ghost cell VALUE computation for structured grids.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .protocols import GridType


@dataclass
class GhostCellConfig:
    """Configuration for ghost cell computation.

    Controls how ghost cell formulas are applied based on grid type.

    Attributes:
        grid_type: Grid centering type. Cell-centered grids have the
            boundary at cell faces (ghost = 2g - interior for Dirichlet).
            Vertex-centered grids have the boundary at grid points.
    """

    grid_type: GridType | str = GridType.CELL_CENTERED

    def __post_init__(self) -> None:
        """Convert a string grid_type to its enum."""
        if isinstance(self.grid_type, str):
            self.grid_type = GridType.VERTEX_CENTERED if self.grid_type == "vertex_centered" else GridType.CELL_CENTERED

    @property
    def is_vertex_centered(self) -> bool:
        """Check if grid is vertex-centered."""
        return self.grid_type == GridType.VERTEX_CENTERED

    @property
    def is_cell_centered(self) -> bool:
        """Check if grid is cell-centered."""
        return self.grid_type == GridType.CELL_CENTERED


# =============================================================================
# Ghost Cell Formula Helpers (used by FDM applicators)
# =============================================================================


def ghost_cell_dirichlet(
    interior_value: float,
    boundary_value: float,
    grid_type: GridType = GridType.CELL_CENTERED,
) -> float:
    """
    Compute ghost cell value for Dirichlet BC.

    For cell-centered grids (boundary at cell face):
        u_boundary = (u_ghost + u_interior) / 2 = g
        => u_ghost = 2*g - u_interior

    For vertex-centered grids (boundary at vertex):
        u_ghost = g (direct assignment)
    """
    if grid_type == GridType.VERTEX_CENTERED:
        return boundary_value
    else:
        return 2.0 * boundary_value - interior_value


def ghost_cell_neumann(
    interior_value: float,
    flux_value: float,
    dx: float,
) -> float:
    """
    Compute ghost cell value for Neumann BC. `flux_value` is du/dn.

    One formula, both centrings, both walls:
        du/dn = (u_ghost - u_interior) / dx = g
        => u_ghost = u_interior + dx*g

    The separation is `dx` on either centring, and du/dn already carries the wall's direction, so there is no sign
    argument.

    Args:
        interior_value: Value at interior point
        flux_value: Prescribed flux (du/dn)
        dx: Grid spacing
    """
    # One formula, both centrings, both walls. The ghost-to-interior separation is `dx` either way -- cell-centred puts
    # them at -dx/2 and +dx/2, vertex-centred at -dx and 0 -- so there is no geometric reason to branch, and
    # `flux_value` is du/dn, which already carries the direction. Exact on `u = a*x`, as any consistent first-order
    # ghost rule is; O(h^2) on `u = x^2`.
    return interior_value + dx * flux_value


def ghost_cell_robin(
    interior_value: float,
    rhs_value: float,
    alpha: float,
    beta: float,
    dx: float,
    grid_type: GridType = GridType.CELL_CENTERED,
) -> float:
    """
    Compute ghost cell value for Robin BC: alpha*u + beta*du/dn = g.

    For cell-centered grids (ghost at -dx/2, interior at +dx/2, boundary at 0):
        u_boundary = (u_ghost + u_interior) / 2
        du/dn = (u_ghost - u_interior) / dx  (distance between cell centers is dx)

        alpha * (u_ghost + u_interior)/2 + beta * (u_ghost - u_interior)/dx = g

    Solving for u_ghost:
        u_ghost * (alpha/2 + beta/dx) = g - u_interior * (alpha/2 - beta/dx)

    There is NO sign argument, at either centring. `du/dn` already carries the wall's direction,
    and the ghost sits outside while the interior sits inside at both walls, so
    `(u_ghost - u_interior)/dx` is the outward normal derivative either way.
    """
    if grid_type == GridType.VERTEX_CENTERED:
        # ONE formula, every alpha. The wall IS the interior node here, so u_b = u_interior and du/dn = (u_ghost -
        # u_interior)/dx; substituting into alpha*u_b + beta*du/dn = g gives the line below.
        #
        # beta = 0 is not undetermined: `alpha*u + 0*du/dn = g` is the Dirichlet condition `u = g/alpha`, which
        # `enforcement.py`'s `enforce_robin_value_nd` computes too. An FP wall sets `beta = -D`, so no threshold on
        # `|beta|` separates the two cases: it is not scale-free, and a small volatility would fall under it.
        _beta = np.asarray(beta, dtype=float)
        _alpha = np.asarray(alpha, dtype=float)
        _degenerate = (np.abs(_beta) == 0.0) & (np.abs(_alpha) == 0.0)
        if np.any(_degenerate):
            raise ValueError(
                "ghost_cell_robin: alpha = beta = 0 does not constrain the solution, so no ghost "
                "value exists. This is the only degenerate case: beta = 0 alone is the Dirichlet "
                "condition u = g/alpha and is computed, not refused."
            )
        if np.any(np.abs(_beta) == 0.0):
            # Pure Dirichlet: the wall IS the interior node here, so the value there is g/alpha and
            # the ghost is the linear continuation through it from the interior. With no derivative
            # constraint the only defensible continuation is the constant one.
            _dirichlet = np.where(np.abs(_beta) == 0.0, rhs_value / np.where(_alpha == 0.0, 1.0, _alpha), 0.0)
            _robin = np.where(
                np.abs(_beta) == 0.0,
                0.0,
                interior_value + dx * (rhs_value - alpha * interior_value) / np.where(_beta == 0.0, 1.0, _beta),
            )
            result = np.where(np.abs(_beta) == 0.0, _dirichlet, _robin)
            return float(result) if np.ndim(result) == 0 else result
        return interior_value + dx * (rhs_value - alpha * interior_value) / beta

    # Cell-centered: ghost and interior are dx apart, and the geometry is symmetric --
    # ghost at -dx/2 / interior at +dx/2 on the left, interior at L-dx/2 / ghost at L+dx/2 on the
    # right -- so (u_ghost - u_interior)/dx is the outward normal derivative at both walls.
    coeff_ghost = alpha / 2.0 + beta / dx
    coeff_interior = alpha / 2.0 - beta / dx

    # alpha, beta and rhs_value may be FIELDS -- one value per boundary point.
    #
    # The threshold is RELATIVE because `coeff_ghost` carries units and the pair has no canonical normalisation: against
    # an absolute constant, multiplying the pair by a factor would move the refusal. The scale is `max(|alpha|/2,
    # |beta|/dx)`, the larger of the two terms whose cancellation this predicate is about, so it fires on genuine
    # cancellation rather than on both terms merely being small. Normalising by `max(|alpha|, |beta|)` instead is
    # equally scale-invariant and still wrong: it is not invariant under a change of LENGTH UNIT, since `x -> L*x` sends
    # `beta -> L*beta` and `dx -> L*dx`, so its verdict differs measured in cm and in m. `|alpha|/2 + |beta|/dx` is
    # correct and strictly more conservative for no gain.
    #
    # `<=` and not `<`: at `alpha = beta = 0` the scale is 0, and a strict `<` would compare
    # `0 < 0` and ANSWER a condition that carries no information.
    #
    # WHAT THIS DOES NOT GIVE YOU, both owed to callers:
    #  - Rescaling leaves the ghost unchanged only at `rhs_value == 0`, because scaling by `s` turns `alpha*u +
    #    beta*du/dn = g` into `... = g/s`. The Fokker-Planck wall always passes `g = 0`; a caller with `g != 0` does not
    #    get this.
    #  - Invariance fails at the top of the float range: `s = 1e308` overflows `beta/dx` to `inf`,
    #    and `inf <= 1e-12*inf` is True, so a well-conditioned pair raises. Powers of two do not
    #    escape it. Unrepaired -- an overflowing pair has no meaningful ghost either way.
    coeff_scale = np.maximum(np.abs(alpha) / 2.0, np.abs(beta) / dx)
    singular = np.abs(coeff_ghost) <= 1e-12 * coeff_scale
    if np.any(singular):
        where = (
            ""
            if np.isscalar(singular) or singular.ndim == 0
            else f" at {int(np.count_nonzero(singular))} of {singular.size} boundary points"
        )
        raise ValueError(
            f"Robin BC coefficients lead to singular ghost cell formula{where}: "
            f"alpha/2 + beta/dx = 0, so the condition does not determine the ghost value."
        )

    return (rhs_value - interior_value * coeff_interior) / coeff_ghost


def normal_frame_coefficients(
    drift_velocity: float,
    diffusion_coeff: float,
    outward_normal_sign: float,
) -> tuple[float, float]:
    """The Robin pair ``(alpha, beta)`` for ``J . n = 0``, from AXIS-frame ``v`` and ``D``.

    The Fokker-Planck no-flux condition is ``J . n = 0`` with ``J = v*rho - D*grad(rho)``. Written
    as a Robin condition ``alpha*rho + beta*drho/dn = 0`` it is ``alpha = v . n`` and
    ``beta = -D`` -- so this returns ``(drift_velocity * outward_normal_sign, -diffusion_coeff)``.

    ``ghost_cell_robin`` takes coefficients that are ALREADY in the normal frame, so it has no sign argument:
    ``du/dn`` carries the wall's direction. ``ghost_cell_fp_no_flux`` takes axis-frame physical quantities, and this
    is the one projection between the two.

    ``outward_normal_sign`` is the factor converting ``drift_velocity`` to ``v . n``, NOT "which wall this is": a
    caller already holding ``v . n`` passes ``+1.0`` at BOTH walls.

    The pair goes to :func:`ghost_cell_robin` as it is: the threshold there is relative, so no caller needs a scaling.
    With a non-zero right-hand side, rescaling the pair is NOT free: scaling ``alpha`` and ``beta`` by ``s`` turns
    ``alpha*u + beta*du/dn = g`` into ``... = g/s``, a different wall. The Fokker-Planck wall always passes ``g = 0``.
    """
    return drift_velocity * outward_normal_sign, -diffusion_coeff


def ghost_cell_fp_no_flux(
    interior_value: float,
    drift_velocity: float,
    diffusion_coeff: float,
    dx: float,
    outward_normal_sign: float,
    grid_type: GridType = GridType.CELL_CENTERED,
) -> float:
    """
    Compute ghost cell value for Fokker-Planck no-flux (zero total flux) BC.

    IMPORTANT: For advection-diffusion equations like Fokker-Planck, a "no-flux"
    BC means the TOTAL flux J = v*rho - D*grad(rho) = 0, not just d rho/dn = 0.

    This requires a Robin-type ghost cell formula that accounts for both
    advection and diffusion contributions to the flux.

    Mathematical derivation:
        Total flux: J = v*rho - D*d rho/dx
        No-flux BC: J*n = 0 at boundary

        At boundary (cell face for cell-centered):
            v_n * rho_face - D * (d rho/dn)_face = 0

        Using cell-centered discretization:
            rho_face = (rho_ghost + rho_interior) / 2
            d rho/dn = (rho_ghost - rho_interior) / dx

        Substituting and solving for rho_ghost:
            v_n * (rho_ghost + rho_interior)/2 = D * (rho_ghost - rho_interior)/dx
            rho_ghost = rho_interior * (2D + v_n*dx) / (2D - v_n*dx)

        Vertex-centered, where the wall IS the interior node, so the wall density is rho_interior rather than a face
        average:
            v_n * rho_interior = D * (rho_ghost - rho_interior)/dx
            rho_ghost = rho_interior * (D + v_n*dx) / D

        THE TWO ARE NOT THE SAME ORDER. The exact zero-flux profile is rho(s) = rho(wall)*exp(v_n*s/D) along the
        outward normal, so each form is a rational approximation to exp(z), z = v_n*dx/D:

            vertex       1 + z              O(dx^2)
            cell-centred (1+z/2)/(1-z/2)    O(dx^3), the Pade(1,1) of exp

        That is the error in the ghost VALUE, which is one order above the order in which each form imposes the
        CONDITION: cell-centred imposes it to second order, the vertex form to first, the reading `calculators.py`
        labels "(2nd order)" and "(1st order)". A second-order vertex ghost in the CONDITION sense needs two interior
        values, and this signature carries one. The vertex form is linear in dx and has no pole.

        Physical interpretation:
            - When v_n > 0 (outflow): rho_ghost > rho_interior (diffusion opposes outflow)
            - When v_n < 0 (inflow): rho_ghost < rho_interior (diffusion opposes inflow)
            - When v_n = 0: rho_ghost = rho_interior (pure Neumann)

    Args:
        interior_value: Density at interior point rho_interior
        drift_velocity: Drift velocity in the AXIS direction, v_x -- not v*n. This routine multiplies it by
            `outward_normal_sign` to obtain v*n, so passing v*n instead double-counts the orientation at a min wall. A
            caller that already holds v*n passes it here with `outward_normal_sign=1.0`, which is what
            `ghost_cell_advection_diffusion_no_flux` does.
        diffusion_coeff: Diffusion coefficient D = sigma^2/2
        dx: Grid spacing
        outward_normal_sign: the factor converting `drift_velocity` to v*n -- NOT "which wall this is". A caller
            holding the axis velocity v_x passes the wall's outward normal (+1 max, -1 min), which is what
            `ZeroFluxCalculator` does; a caller already holding v*n passes +1.0 at BOTH walls, which is what
            `ghost_cell_advection_diffusion_no_flux` does. Required, no default, since callers hold different
            quantities.
        grid_type: Grid type (cell-centered or vertex-centered)

    Returns:
        Ghost cell value that ensures zero total flux at boundary

    Raises:
        NotImplementedError: ``diffusion_coeff`` has more than one element, at either centring. A field-valued
            ``drift_velocity`` IS supported.
        ValueError: cell-centred, at ``2D = v_n*dx``, where the ghost's own coefficient vanishes and the condition
            does not determine it. Raised by :func:`ghost_cell_robin`, which this delegates to.

    KNOWN AND UNGUARDED: cell-centred with ``D = 0`` and ``v_n != 0`` returns a NEGATIVE density, ``-interior_value``,
    because the closed form becomes ``(v_n*dx)/(-v_n*dx)``. The vertex path guards ``D ~ 0`` and returns
    ``interior_value``, so the two centrings disagree about zero diffusion (#2220). At ``D = 0`` the equation is first
    order, so an outflow wall admits no boundary condition and an inflow wall admits exactly one. A ghost-cell scheme
    must still supply a number either way -- what is absent at outflow is a number the BOUNDARY CONDITION determines,
    and the standard choice there is extrapolation.

    Example:
        >>> # Left boundary with leftward drift (into boundary)
        >>> rho_ghost = ghost_cell_fp_no_flux(
        ...     interior_value=1.0,
        ...     drift_velocity=-0.5,  # v < 0, drift toward left boundary
        ...     diffusion_coeff=0.125,  # D = 0.5^2/2
        ...     dx=0.1,
        ...     outward_normal_sign=-1.0  # Left boundary
        ... )

    References:
        - Achdou & Lauriere (2020): Mean Field Games and Applications, Section on FP BCs
        - LeVeque (2002): Finite Volume Methods for Hyperbolic Problems
    """
    # A multi-element `D` is refused on BOTH centrings, before the conversion, so that a list reaches this message
    # rather than a bare TypeError from `-diffusion_coeff`. The predicate is `size != 1` and not `ndim != 0`: a
    # one-element array is accepted. A field-valued DRIFT works on both centrings.
    if np.size(diffusion_coeff) != 1:
        raise NotImplementedError(
            f"ghost_cell_fp_no_flux: multi-element diffusion_coeff (shape "
            f"{np.shape(diffusion_coeff)}) is not supported at either centring. The pre-#2128 code "
            f"raised ValueError here for a multi-element ndarray (TypeError for a list or tuple) and "
            f"accepted a size-1 array; this refuses everything but size 1 "
            f"on both centrings rather than enabling it on one only. A field-valued drift_velocity "
            f"IS supported."
        )

    alpha, beta = normal_frame_coefficients(drift_velocity, diffusion_coeff, outward_normal_sign)

    # VERTEX-CENTRED, D ~ 0. `J . n = v_n * rho_wall = 0` with `v_n != 0` forces `rho_wall = 0`, and on a vertex grid
    # the wall IS the interior node, so the condition constrains the INTERIOR value and says nothing about the ghost.
    # This returns `interior_value`. Without the guard, `ghost_cell_robin` would return the implied Dirichlet 0.0 at `D
    # == 0.0` exactly and divide by a tiny `D` next to it. Which value belongs here is open (#2220).
    if grid_type == GridType.VERTEX_CENTERED and abs(diffusion_coeff) < 1e-12:
        return interior_value

    # CELL-CENTRED at `2D = v_n*dx`: this RAISES, since the ghost's own coefficient vanishes there and the condition
    # does not determine it. The pair is passed unscaled: the threshold in `ghost_cell_robin` is relative.
    return ghost_cell_robin(interior_value, 0.0, alpha, beta, dx, grid_type)


def ghost_cell_advection_diffusion_no_flux(
    interior_value: float,
    velocity_normal: float,
    diffusion_coeff: float,
    dx: float,
    grid_type: GridType = GridType.CELL_CENTERED,
) -> float:
    """
    Alias for ghost_cell_fp_no_flux with clearer parameter naming.

    This is the same as ghost_cell_fp_no_flux but with velocity_normal
    already accounting for the boundary orientation (positive = outward flow).

    Use this for general advection-diffusion equations where the no-flux BC
    means zero total flux J = v*u - D*grad(u) = 0.
    """
    # velocity_normal is already v*n (positive = outward)
    return ghost_cell_fp_no_flux(
        interior_value=interior_value,
        drift_velocity=velocity_normal,
        diffusion_coeff=diffusion_coeff,
        dx=dx,
        outward_normal_sign=1.0,  # Already accounted for in velocity_normal
        grid_type=grid_type,
    )


# =============================================================================
# Extrapolation Ghost Cell Formulas (for unbounded domains)
# =============================================================================


def ghost_cell_linear_extrapolation(
    interior_values: tuple[float, float],
) -> float:
    """
    Compute ghost cell value using linear extrapolation.

    This is equivalent to the **Zero Second Derivative Condition** (d^2 u/dx^2 = 0
    at the boundary). The function is assumed to continue linearly beyond the
    computational domain.

    Mathematical derivation:
        Let u_0 = first interior point, u_1 = second interior point
        Linear extrapolation: u_ghost = 2*u_0 - u_1

        This ensures: (u_ghost - 2*u_0 + u_1) / dx^2 = 0  (zero second derivative)

    Use cases:
        - HJB value functions on truncated unbounded domains
        - Far-field boundary conditions where solution grows linearly
        - Outflow boundaries in steady-state problems

    Args:
        interior_values: Tuple of (u_0, u_1) where u_0 is adjacent to ghost,
                        u_1 is one cell further into the interior

    Returns:
        Ghost cell value from linear extrapolation

    Example:
        >>> # At right boundary with interior values
        >>> u_ghost = ghost_cell_linear_extrapolation((u[-1], u[-2]))
        >>> # At left boundary with interior values
        >>> u_ghost = ghost_cell_linear_extrapolation((u[0], u[1]))

    Note:
        For problems with quadratic growth (e.g., LQG control), use
        ghost_cell_quadratic_extrapolation() instead.
    """
    u_0, u_1 = interior_values
    return 2.0 * u_0 - u_1


def ghost_cell_quadratic_extrapolation(
    interior_values: tuple[float, float, float],
) -> float:
    """
    Compute ghost cell value using quadratic extrapolation.

    This is equivalent to the **Zero Third Derivative Condition** (d^3 u/dx^3 = 0
    at the boundary). The function is assumed to continue quadratically beyond
    the computational domain.

    Mathematical derivation:
        Let u_0, u_1, u_2 = three interior points (u_0 adjacent to ghost)
        Quadratic extrapolation: u_ghost = 3*u_0 - 3*u_1 + u_2

        This ensures the third derivative vanishes at the boundary.

    Use cases:
        - LQG-type HJB problems with quadratic value functions
        - Problems where linear extrapolation creates artificial "kinks"
        - Higher-accuracy far-field conditions

    Args:
        interior_values: Tuple of (u_0, u_1, u_2) where u_0 is adjacent to ghost,
                        u_1 is one cell in, u_2 is two cells into interior

    Returns:
        Ghost cell value from quadratic extrapolation

    Example:
        >>> # At right boundary
        >>> u_ghost = ghost_cell_quadratic_extrapolation((u[-1], u[-2], u[-3]))
        >>> # At left boundary
        >>> u_ghost = ghost_cell_quadratic_extrapolation((u[0], u[1], u[2]))

    Note:
        Requires at least 3 interior points. For smaller domains, use
        ghost_cell_linear_extrapolation() instead.
    """
    u_0, u_1, u_2 = interior_values
    return 3.0 * u_0 - 3.0 * u_1 + u_2


__all__ = [
    # Ghost cell helpers (2nd-order)
    "ghost_cell_dirichlet",
    "ghost_cell_neumann",
    "ghost_cell_robin",
    # High-order ghost cell extrapolation (4th/5th order for WENO)
    # Physics-aware ghost cell (for advection-diffusion/FP)
    "ghost_cell_fp_no_flux",
    "normal_frame_coefficients",
    "ghost_cell_advection_diffusion_no_flux",
    # Extrapolation ghost cell (for unbounded domains)
    "ghost_cell_linear_extrapolation",
    "ghost_cell_quadratic_extrapolation",
]
