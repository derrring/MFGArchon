"""
Pinning tests for Issue #1255 — three residual holes in the #1246 FP-particle
drift-gradient fix.

(A) fp_particle.py: _compute_gradient_nd used the geometry's own BC, ignoring
    the solver's boundary_conditions override.  Its tests left with #3125: an axis
    wraps by the grid's declaration, and the gradient reads no BC.

(B) fp_particle.py: the gradient on a geometry with no grid of nodes.  Its tests
    left with #3127: an array on nodes is refused there.

(C) applicator_fdm.py: _update_ghosts_uniform discarded seg.alpha/seg.beta for
    uniform ROBIN BCs, silently treating them all as pure Neumann (alpha=0,
    beta=1).

Each test below FAILS on the buggy code and PASSES after the fix.

2026-06-10 audit — Issue #1255.
"""

from __future__ import annotations

import pytest

import numpy as np

# ===========================================================================
# (C) Uniform Robin ghost fill uses general alpha/beta formula
# ===========================================================================


class TestUniformRobinGhostAlphaBeta:
    """
    Issue #1255 (C): _update_ghosts_uniform discarded seg.alpha/seg.beta for
    ROBIN, silently using alpha=0/beta=1 (pure Neumann).

    We verify by creating a PreallocatedGhostBuffer with robin_bc(alpha=1,
    beta=2, value=5.0, dimension=1) and checking that the ghost values match
    the general Robin formula, not the pure-Neumann one.

    Cell-centred Robin formula (cell centres dx apart, boundary midway):
        alpha * (u_g + u_i)/2 + beta * (u_g - u_i)/dx * sign = g
        => u_g = (g - u_i * (alpha/2 - beta*sign/dx)) / (alpha/2 + beta*sign/dx)

    Low wall (sign = -1):
        coeff_ghost = alpha/2 + beta*(-1)/dx = alpha/2 - beta/dx
        coeff_int   = alpha/2 - beta*(-1)/dx = alpha/2 + beta/dx
        u_ghost_lo  = (g - u_i * coeff_int) / coeff_ghost

    High wall (sign = +1):
        coeff_ghost = alpha/2 + beta*(+1)/dx = alpha/2 + beta/dx
        coeff_int   = alpha/2 - beta*(+1)/dx = alpha/2 - beta/dx
        u_ghost_hi  = (g - u_i * coeff_int) / coeff_ghost

    For alpha=1, beta=2, g=5, dx=1, u_lo=u_hi=1.0:
        Low:  coeff_ghost = 0.5 - 2 = -1.5  coeff_int = 2.5
              u_ghost_lo  = (5 - 1*2.5)/(-1.5) = -2.5/-1.5 ≈ 1.6667
        High: coeff_ghost = 0.5 + 2 = 2.5   coeff_int = -1.5
              u_ghost_hi  = (5 - 1*(-1.5))/2.5 = 6.5/2.5 = 2.6

    Buggy code (alpha=0, beta=1):
        Low:  u_ghost_lo = u_i - dx*g = 1 - 5 = -4.0
        High: u_ghost_hi = u_i + dx*g = 1 + 5 = 6.0

    RE-POINTED for #1935: the ghost is node-centred. The wall is the node u_b = 1.0, its mirror the
    node beside it, u_m = 2.0, and the condition is imposed about the wall node:
        u_g = u_m + 2*dx*(g - alpha*u_b)/beta = 2 + 2*(5 - 1)/2 = 6.0   at both walls,
    while the pure-Neumann defect (alpha=0, beta=1) gives u_m + 2*dx*g = 12.0.
    """

    @pytest.fixture
    def ghost_buffer(self):
        from mfgarchon.geometry.boundary.applicator_fdm import PreallocatedGhostBuffer
        from mfgarchon.geometry.boundary.conditions import robin_bc

        bc = robin_bc(alpha=1.0, beta=2.0, value=5.0, dimension=1)
        buf = PreallocatedGhostBuffer(
            interior_shape=(5,),
            boundary_conditions=bc,
            domain_bounds=np.array([[0.0, 4.0]]),  # dx = 4/(5-1) = 1.0
            ghost_depth=1,
        )
        buf.interior[:] = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
        buf.update_ghosts(time=0.0)
        return buf

    def test_low_wall_ghost_uses_general_robin_not_neumann(self, ghost_buffer):
        """
        Low-wall ghost must use the general Robin formula, not pure Neumann.
        Buggy value: -4.0 (pure Neumann, alpha=0, beta=1).

        RE-POINTED 2026-08-16 (#1907). This asserted `(5 - 1*2.5)/(-1.5)`, i.e. the low-wall
        coefficients `alpha/2 -+ beta/dx`, which is the AXIS condition `alpha*u + beta*du/dx = g`.
        `BCSegment.beta` declares `du/dn`, the outward normal derivative, and the sibling test
        for the high wall two functions down already asserts the outward form -- so this file
        pinned BOTH conventions, one per wall, because it recorded what the code did rather than
        what the condition says. #1255 was fixing a different defect (a hardcoded pure-Neumann
        special case) and carried the low-wall sign along untouched.

        The outward condition is side-free, so the expected value is the same expression as the high
        wall's, and the two walls agree because this fixture's wall node is 1.0 and its mirror 2.0 at
        both ends. Node-centred since #1935 (the cell-centred value was 2.6).
        """
        u_ghost_lo = ghost_buffer.padded[0]  # index 0 = low ghost
        expected = 2.0 + 2 * 1.0 * (5.0 - 1.0 * 1.0) / 2.0  # = 6.0, identical to the high wall
        assert abs(u_ghost_lo - expected) < 1e-9, (
            f"Low ghost: expected {expected:.4f} (general Robin), "
            f"got {u_ghost_lo:.4f}. "
            "Bug: pure-Neumann formula was used (alpha=0, beta=1 hardcoded)."
        )

    def test_high_wall_ghost_uses_general_robin_not_neumann(self, ghost_buffer):
        """
        High-wall ghost must use the general Robin formula, not pure Neumann.
        Buggy value: 12.0 (pure Neumann, node-centred).
        Fixed value: 2 + 2*(5 - 1)/2 = 6.0 (#1935; 2.6 cell-centred).
        """
        u_ghost_hi = ghost_buffer.padded[-1]  # index -1 = high ghost
        expected = 2.0 + 2 * 1.0 * (5.0 - 1.0 * 1.0) / 2.0  # = 6.0
        assert abs(u_ghost_hi - expected) < 1e-9, (
            f"High ghost: expected {expected:.4f} (general Robin), "
            f"got {u_ghost_hi:.4f}. "
            "Bug: pure-Neumann formula was used (alpha=0, beta=1 hardcoded)."
        )

    def test_uniform_matches_mixed_segment_path(self):
        """
        Cross-check: uniform Robin ghost must equal the mixed-segment path result.

        Create the same Robin BC as a mixed-segment specification (which already
        used the full formula before #1255).  Both paths must agree.
        """
        from mfgarchon.geometry.boundary.applicator_fdm import PreallocatedGhostBuffer
        from mfgarchon.geometry.boundary.conditions import BoundaryConditions, robin_bc
        from mfgarchon.geometry.boundary.types import BCSegment, BCType

        alpha, beta, g_val = 1.0, 2.0, 5.0
        interior = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
        shape = (5,)
        bounds = np.array([[0.0, 4.0]])

        # Uniform path (the one with the bug)
        bc_uniform = robin_bc(alpha=alpha, beta=beta, value=g_val, dimension=1)
        buf_uniform = PreallocatedGhostBuffer(shape, bc_uniform, bounds)
        buf_uniform.interior[:] = interior
        buf_uniform.update_ghosts(time=0.0)

        # Mixed-segment path (was correct before #1255)
        bc_mixed = BoundaryConditions(
            segments=[
                BCSegment(
                    name="left",
                    bc_type=BCType.ROBIN,
                    alpha=alpha,
                    beta=beta,
                    value=g_val,
                    boundary="x_min",
                ),
                BCSegment(
                    name="right",
                    bc_type=BCType.ROBIN,
                    alpha=alpha,
                    beta=beta,
                    value=g_val,
                    boundary="x_max",
                ),
            ],
            dimension=1,
        )
        buf_mixed = PreallocatedGhostBuffer(shape, bc_mixed, bounds)
        buf_mixed.interior[:] = interior
        buf_mixed.update_ghosts(time=0.0)

        assert np.allclose(buf_uniform.padded, buf_mixed.padded, atol=1e-12), (
            f"Uniform path padded:\n{buf_uniform.padded}\n"
            f"Mixed path padded:\n{buf_mixed.padded}\n"
            "Uniform and mixed Robin paths must produce identical ghost values."
        )
