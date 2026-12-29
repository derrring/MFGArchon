"""
Pinning test for Issue #1262: linear-reflection nonzero-Neumann low-wall sign.

The ghost must encode du/dn = v (outward normal), not du/dx = v.
At the LOW wall (outward normal -x): ghost = mirror + 2*dx*v.
At the HIGH wall (outward normal +x): ghost = mirror + 2*dx*v.
Both walls agree.

The mirror is the node beside the wall node and the step is 2*dx since #1935, which made the ghost
node-centred; it was the wall node itself and dx before. The sign law #1262 pins is the same.
"""

import numpy as np

from mfgarchon.geometry.boundary import neumann_bc
from mfgarchon.geometry.boundary.applicator_fdm import PreallocatedGhostBuffer


def _make_buffer(v: float, n: int = 10) -> PreallocatedGhostBuffer:
    """Create a 1D ghost buffer with Neumann BC du/dn = v."""
    bc = neumann_bc(value=v, dimension=1)
    buf = PreallocatedGhostBuffer(
        interior_shape=(n,),
        boundary_conditions=bc,
        domain_bounds=np.array([[0.0, 1.0]]),
    )
    return buf


class TestNeumannLowWallSign:
    """Issue #1262 — low-wall ghost must be mirror + 2*dx*v, not mirror - 2*dx*v."""

    def test_low_ghost_plus_dx_v(self):
        """
        For nonzero v, the low-wall ghost = mirror + 2*dx*v.

        Buggy code: -=  =>  ghost = mirror - 2*dx*v  (FAILS).
        Fixed code: +=  =>  ghost = mirror + 2*dx*v  (PASSES).
        """
        v = 2.5
        buf = _make_buffer(v=v)
        buf.interior[:] = np.ones(10) * 3.0
        buf.update_ghosts(time=0.0)

        n = 10
        dx = 1.0 / (n - 1)  # domain [0,1], n points
        mirror = buf.interior[1]  # 3.0
        expected_lo = mirror + 2 * dx * v
        actual_lo = buf.padded[0]

        assert np.isclose(actual_lo, expected_lo), (
            f"Low ghost = {actual_lo:.6f}, expected {expected_lo:.6f} "
            f"(mirror + 2*dx*v = {mirror} + 2*{dx}*{v}). "
            f"Wrong sign would give {mirror - 2 * dx * v:.6f}."
        )

    def test_high_ghost_plus_dx_v(self):
        """High-wall ghost = mirror + 2*dx*v (was already correct, must not regress)."""
        v = 2.5
        buf = _make_buffer(v=v)
        buf.interior[:] = np.ones(10) * 3.0
        buf.update_ghosts(time=0.0)

        n = 10
        dx = 1.0 / (n - 1)
        mirror = buf.interior[-2]  # 3.0
        expected_hi = mirror + 2 * dx * v
        actual_hi = buf.padded[-1]

        assert np.isclose(actual_hi, expected_hi), f"High ghost = {actual_hi:.6f}, expected {expected_hi:.6f}."

    def test_zero_flux_neumann_unchanged(self):
        """v=0 must leave the ghost identical to the pure mirror about the wall node (regression guard)."""
        buf = _make_buffer(v=0.0)
        buf.interior[:] = np.arange(1, 11, dtype=np.float64)
        buf.update_ghosts(time=0.0)

        assert buf.padded[0] == buf.interior[1], "v=0 low ghost must mirror interior[1]"
        assert buf.padded[-1] == buf.interior[-2], "v=0 high ghost must mirror interior[-2]"

    def test_negative_v_low_ghost(self):
        """Sign must be consistent for v < 0."""
        v = -3.0
        buf = _make_buffer(v=v)
        buf.interior[:] = np.ones(10) * 7.0
        buf.update_ghosts(time=0.0)

        n = 10
        dx = 1.0 / (n - 1)
        expected_lo = buf.interior[1] + 2 * dx * v  # 7.0 + 2*dx*(-3.0) = 7.0 - 6*dx
        assert np.isclose(buf.padded[0], expected_lo), (
            f"Negative-v: low ghost = {buf.padded[0]:.6f}, expected {expected_lo:.6f}."
        )
