"""
Pinning tests for Issue #1255 — three residual holes in the #1246 FP-particle
drift-gradient fix.

(A) fp_particle.py: _compute_gradient_nd used the geometry's own BC, ignoring
    the solver's boundary_conditions override.  Its tests left with #3125: an axis
    wraps by the grid's declaration, and the gradient reads no BC.

(B) fp_particle.py: on implicit geometries (Hyperrectangle/CSG torus),
    get_gradient_operator(self) accepted no kwargs, so the scheme="central" call
    raised TypeError — crashing a previously-working torus/zero-drift path.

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
# (B) Implicit geometry (torus) no longer raises TypeError on scheme=
# ===========================================================================


class TestImplicitGeometryGradientNoTypeError:
    """
    Issue #1255 (B): ImplicitGeometry.get_gradient_operator(self) accepts no
    kwargs, so calling it with scheme="central" raised TypeError — crashing the
    torus/zero-drift path.

    Fix: _compute_gradient_nd detects non-TensorProductGrid geometry and falls
    back to gradient_nd (periodic-wrap) instead of calling get_gradient_operator.

    We test with a minimal mock geometry whose get_gradient_operator takes no
    kwargs (reproducing the ImplicitGeometry signature exactly).
    """

    class _MockImplicitGeom:
        """Reproduces the failing ImplicitGeometry.get_gradient_operator signature."""

        dimension = 1
        periodic_dimensions = (0,)  # Fully periodic → sentinel "periodic" in solver

        def get_boundary_conditions(self):
            return None

        def get_gradient_operator(self):  # NO kwargs accepted
            # Placeholder — should never be reached after fix
            raise NotImplementedError("Meshfree gradient not implemented")

    def _make_solver_with_implicit_geom(self):
        """Create a minimal FPParticleSolver whose geometry is implicit."""
        from mfgarchon.alg.numerical.fp_solvers import FPParticleSolver

        geom = self._MockImplicitGeom()

        # Build a minimal mock problem that satisfies FPParticleSolver.__init__
        # without needing a real MFGProblem.
        class _MinimalProblem:
            geometry = geom
            T = 1.0
            Nt = 2
            sigma = 0.1
            dimension = 1

            def get_components(self):
                return None

        problem = _MinimalProblem()

        # FPParticleSolver.__init__ calls super().__init__(problem) which accesses
        # problem attributes — we bypass __init__ and construct the object directly
        # so we can set only what _compute_gradient_nd needs.
        solver = object.__new__(FPParticleSolver)
        solver.problem = problem
        solver.backend = None  # No GPU; numpy only
        from mfgarchon.geometry.boundary import BoundaryConditions

        solver.boundary_conditions = BoundaryConditions(dimension=1)  # a torus's BC (#2530 row B9, #3125)
        return solver

    def test_zero_drift_on_implicit_geom_does_not_raise_type_error(self):
        """
        Calling _compute_gradient_nd on a zero field with implicit geometry must
        not raise TypeError.  Buggy code: TypeError on scheme= kwarg.
        """
        solver = self._make_solver_with_implicit_geom()
        u = np.zeros(5)
        spacings = [1.0]

        # Must not raise TypeError
        grads = solver._compute_gradient_nd(u, spacings, use_backend=False)

        # Zero field → zero gradient in every component
        assert len(grads) == 1
        assert np.allclose(grads[0], 0.0), "Expected zero gradient for zero field"

    def test_nonzero_field_falls_back_to_periodic_wrap(self):
        """
        For a non-zero field, the fallback path (gradient_nd) uses periodic wrap.
        This is the pre-#1246 correct behavior for torus geometries.
        """
        solver = self._make_solver_with_implicit_geom()
        u = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        spacings = [1.0]

        grads = solver._compute_gradient_nd(u, spacings, use_backend=False)

        # gradient_nd uses np.roll periodic wrap — same as pre-#1246 behavior.
        # At x=0: (u[1] - u[-1])/(2h) = (1 - 4)/2 = -1.5
        assert abs(grads[0][0] - (-1.5)) < 1e-9, f"Expected -1.5 (periodic-wrap fallback), got {grads[0][0]:.4f}"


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


# ===========================================================================
# (D2) End-to-end: real Hyperrectangle torus, no TypeError, finite density
# ===========================================================================


class TestHyperrectangleTorusEndToEnd:
    """
    Issue #1255 (D2 / B): end-to-end pinning test using a *real*
    Hyperrectangle with periodic_dims — not a mock.

    The prior tests in TestImplicitGeometryGradientNoTypeError bypass
    FPParticleSolver.__init__ via object.__new__ and use a mock geometry.
    This class exercises the full constructor + solve pipeline so that any
    regression to the buggy ``geometry.get_gradient_operator(scheme="central")``
    call is caught at the integration level.

    Buggy path (pre-#1275): _compute_gradient_nd always called
      ``self.problem.geometry.get_gradient_operator(scheme="central")``
      ImplicitGeometry.get_gradient_operator() accepts no kwargs →
      ``TypeError: get_gradient_operator() got an unexpected keyword argument 'scheme'``

    Fixed path (current): isinstance guard routes Hyperrectangle/implicit
    geometries to gradient_nd (periodic-wrap), which is correct for torus
    and reproduces pre-#1246 behavior.

    Refs #1255 (D2), 2026-06-11 audit.
    """

    def _make_torus_problem(self, dim: int):
        """Return (problem, M_initial) for a fully-periodic Hyperrectangle torus."""
        from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
        from mfgarchon.core.mfg_components import MFGComponents
        from mfgarchon.core.mfg_problem import MFGProblem
        from mfgarchon.geometry.implicit.hyperrectangle import Hyperrectangle

        bounds = np.array([[0.0, 1.0]] * dim)
        torus = Hyperrectangle(bounds=bounds, periodic_dims=tuple(range(dim)))
        hamiltonian = SeparableHamiltonian(
            control_cost=QuadraticControlCost(control_cost=1.0),
            coupling=lambda m: m,
            coupling_dm=lambda m: 1.0,
        )
        components = MFGComponents(
            m_initial=lambda x: 1.0,
            u_terminal=lambda x: 0.0,
            hamiltonian=hamiltonian,
        )
        problem = MFGProblem(
            geometry=torus,
            T=0.1,
            Nt=3,
            volatility=0.1,
            components=components,
        )
        return problem

    def _make_solver_and_m_initial(self, dim: int):
        from mfgarchon.alg.numerical.fp_solvers import FPParticleSolver

        problem = self._make_torus_problem(dim)
        solver = FPParticleSolver(problem, num_particles=50)
        params = solver._get_grid_params()
        grid_shape = params["grid_shape"]
        M_initial = np.ones(grid_shape) / float(np.prod(grid_shape))
        return solver, M_initial

    def test_2d_torus_zero_drift_no_type_error(self):
        """
        FPParticleSolver on a 2-D fully-periodic Hyperrectangle torus with
        drift_field=None must not raise TypeError and must return finite density.

        Buggy code: get_gradient_operator(scheme="central") on Hyperrectangle
        → TypeError (no kwargs accepted).
        Fixed code: isinstance guard routes to gradient_nd fallback.

        Refs #1255 (D2), 2026-06-11.
        """
        solver, M_initial = self._make_solver_and_m_initial(dim=2)
        # A torus answers a BC with no face to govern from the problem's BC owner (#2530 row B9, #3125).
        bc = solver.boundary_conditions
        assert bc.segments == [], f"Torus solver should hold an empty BC, got {bc!r}"
        assert bc.default_bc is None, f"Torus solver should hold an empty BC, got {bc!r}"

        # Must not raise TypeError (or any exception)
        result = solver.solve_fp_system(drift_field=None, M_initial=M_initial)

        result_arr = np.asarray(result)
        assert np.all(np.isfinite(result_arr)), (
            f"Density contains non-finite values: "
            f"nan={np.sum(np.isnan(result_arr))}, inf={np.sum(np.isinf(result_arr))}"
        )
        assert result_arr.shape[0] > 0, "Result has no time steps"
        # Density must be non-negative
        assert np.all(result_arr >= -1e-12), "Density has significant negative values"

    def test_1d_torus_zero_drift_no_type_error(self):
        """
        Same regression guard for the 1-D fully-periodic Hyperrectangle torus.
        The 1-D path routes to _solve_fp_system_cpu, which also calls
        _compute_gradient_nd; the isinstance guard must protect this path too.

        Refs #1255 (D2), 2026-06-11.
        """
        solver, M_initial = self._make_solver_and_m_initial(dim=1)
        assert solver.boundary_conditions.segments == []
        assert solver.boundary_conditions.default_bc is None

        result = solver.solve_fp_system(drift_field=None, M_initial=M_initial)

        result_arr = np.asarray(result)
        assert np.all(np.isfinite(result_arr)), "1D torus density contains non-finite values"

    def test_2d_torus_gradient_nd_fallback_is_zero_for_uniform_u(self):
        """
        For a uniform (constant) U = 0 field on a torus, the gradient must be
        identically zero.  This verifies the gradient_nd fallback computes the
        correct periodic-wrap derivative, not the TensorProductGrid operator.

        Refs #1255 (D2), 2026-06-11.
        """
        solver, _ = self._make_solver_and_m_initial(dim=2)
        params = solver._get_grid_params()
        spacings = params["spacings"]
        grid_shape = params["grid_shape"]

        U_zero = np.zeros(grid_shape)
        grads = solver._compute_gradient_nd(U_zero, spacings, use_backend=False)

        assert len(grads) == 2, f"Expected 2 gradient components, got {len(grads)}"
        for d, g in enumerate(grads):
            assert np.allclose(g, 0.0), (
                f"Gradient component {d} is not zero for uniform U=0: max={np.max(np.abs(g)):.2e}"
            )
