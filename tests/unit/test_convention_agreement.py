#!/usr/bin/env python3
"""
Cross-path convention-agreement guards.

The dominant bug class in this library is the *same* convention implemented along several
parallel code paths, each carrying a private copy, with no single owning abstraction — and the
divergence is silent (no exception / NaN). These tests pin the conventions that have *converged*
to a single value across their parallel implementations, so a future private-copy drift fails
loudly instead of silently.

Scope note (verified once via a probe, not re-run here as brittle permanent assertions): the
``sigma -> D`` convention was additionally checked by *recovering* D from the assembled FP-FDM
upwind/divergence matrices, the ADI Crank-Nicolson operator, and the weak-form FP coefficient —
all 66 (sigma x path) combinations agreed to <= 1e-14. The behavioral magnitude guard for the
solver dynamics lives separately in ``tests/integration/test_diffusion_magnitude_gate.py``
(Issue #1188); this file guards the *resolution* layer (the converter + the touchpoints solvers
read) so the two are complementary.
"""

from __future__ import annotations

from itertools import pairwise

import pytest

import numpy as np

from mfgarchon.utils.numerical.volatility import diffusion_from_volatility

SIGMAS = [0.1, 0.7, 1.0, np.sqrt(2.0), 2.5, 3.0]


class TestSigmaToDiffusionAgreement:
    """Issue #811 / #1192: every path resolves the SDE volatility to D = sigma**2 / 2."""

    @pytest.mark.parametrize("sigma", SIGMAS)
    def test_converter_and_problem_property_agree(self, sigma):
        """The canonical converter and the MFGProblem.diffusion property (which the solvers
        read) must both yield D = sigma**2 / 2 — i.e. the property delegates to the single
        source, not a private copy."""
        from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
        from mfgarchon.core.mfg_components import MFGComponents
        from mfgarchon.core.mfg_problem import MFGProblem
        from mfgarchon.geometry import TensorProductGrid
        from mfgarchon.geometry.boundary import no_flux_bc

        d_reference = 0.5 * sigma * sigma

        components = MFGComponents(
            m_initial=lambda x: 1.0,
            u_terminal=lambda x: 0.0,
            hamiltonian=SeparableHamiltonian(
                control_cost=QuadraticControlCost(control_cost=1.0),
                coupling=lambda m: m,
                coupling_dm=lambda m: 1.0,
            ),
        )
        geometry = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1))
        problem = MFGProblem(geometry=geometry, T=0.1, Nt=5, volatility=sigma, components=components)

        assert diffusion_from_volatility(sigma) == pytest.approx(d_reference, rel=1e-12)
        assert float(problem.diffusion) == pytest.approx(d_reference, rel=1e-12)

    @pytest.mark.parametrize("sigma", SIGMAS)
    def test_gfdm_sigma_resolution_agrees(self, sigma):
        """The 2D scattered-cloud GFDM HJB path resolves sigma via _get_volatility_value, then applies
        the canonical converter (hjb_gfdm.py:2053-2054 etc.). It must agree with the converter."""
        from types import SimpleNamespace

        from mfgarchon.alg.numerical.hjb_solvers.hjb_gfdm import HJBGFDMSolver

        # _get_volatility_value reads self.llf_augmentation / self._llf_sigma_eff (LLF augmentation,
        # Issue #1059) and self._volatility_override (Issue #1316); a real solver sets all
        # three in __init__. LLF off + no override is the default sigma resolution path this
        # convention guard exercises.
        stub = SimpleNamespace(
            problem=SimpleNamespace(volatility=sigma, volatility_kind=None),
            llf_augmentation=False,
            _llf_sigma_eff=None,
            _volatility_override=None,
        )
        resolved = HJBGFDMSolver._get_volatility_value(stub, None)
        assert diffusion_from_volatility(resolved) == pytest.approx(0.5 * sigma * sigma, rel=1e-12)

    @pytest.mark.parametrize("sigma", SIGMAS)
    def test_backend_literal_equals_single_source(self, sigma):
        """Pin that the converter's scalar branch IS the literal ``0.5 * sigma**2`` bit-for-bit,
        i.e. code that legitimately inlines that literal (rather than importing the converter)
        computes the identical IEEE value -- so an inline ``0.5*sigma**2`` is a faithful copy of
        the single source, not a silent fork.

        Scope (Issue #1569): this is an identity of the ``0.5*sigma**2`` expression, NOT a guard on
        any backend kernel -- no numpy/jax/numba/torch code is imported or called here, so a backend
        that drifted its own literal to ``0.5*sigma`` would NOT trip this. The numpy path's D
        *application* is pinned behaviorally by ``test_diffusion_magnitude_gate.py``; the jax/numba/
        torch D-application (optional, off-paper backends) has no convention pin yet."""
        assert 0.5 * sigma**2 == diffusion_from_volatility(sigma)

    @pytest.mark.parametrize("sigma", SIGMAS)
    def test_manufactured_source_assembly_resolves_through_the_converter(self, sigma):
        """Issue #2201: the MMS source assembly is a path in this population too, and it was not.

        ``manufactured._diffusion_tensor`` decided sigma -> D privately: it squared a scalar and a
        ``(d,)`` vector but returned a ``(d, d)`` argument UNCHANGED, calling the result a
        covariance. A ``(d, d)`` volatility is the symmetric standard-deviation matrix S with
        D = 1/2 S S^T (RFC #1596), so the same isotropic sigma written the two natural ways gave two
        different diffusion terms -- the #1506 failure, reproduced inside the module written to give
        the schemes an external oracle. A manufactured source is the one artifact whose silent error
        cannot be caught downstream: the scheme reproduces it and the convergence study passes."""
        from mfgarchon.utils.manufactured import _diffusion_tensor

        d_reference = 0.5 * sigma * sigma
        scalar = _diffusion_tensor(sigma, 2, None)
        tensor = _diffusion_tensor(np.diag([sigma, sigma]), 2, "tensor")
        np.testing.assert_allclose(scalar, d_reference * np.eye(2), rtol=0, atol=1e-15)
        np.testing.assert_allclose(tensor, scalar, rtol=0, atol=1e-15)

    def test_hjb_scalar_and_diagonal_tensor_diffusion_agree(self):
        """Issue #1506: the HJB-FDM scalar and tensor diffusion paths must apply the SAME power of
        sigma. The tensor path passed raw sigma_diag (sigma) as axis_weights into a stencil that uses
        them linearly (needs sigma^2), while the scalar path squares via diffusion_from_volatility ->
        a per-axis volatility silently solved 0.5*sigma instead of 0.5*sigma^2. For an isotropic
        diagonal tensor diag([sigma, sigma]) the two paths must now produce the same Hamiltonian."""
        import numpy as np

        from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
        from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
        from mfgarchon.core.mfg_problem import MFGComponents, MFGProblem
        from mfgarchon.geometry import TensorProductGrid
        from mfgarchon.geometry.boundary import no_flux_bc

        geom = TensorProductGrid(
            bounds=[(0.0, 1.0), (0.0, 1.0)], Nx_points=[11, 11], boundary_conditions=no_flux_bc(dimension=2)
        )
        comp = MFGComponents(
            m_initial=lambda x: 1.0,
            u_terminal=lambda x: 0.0,
            hamiltonian=SeparableHamiltonian(
                control_cost=QuadraticControlCost(control_cost=1.0), coupling=lambda m: m, coupling_dm=lambda m: 1.0
            ),
        )
        prob = MFGProblem(geometry=geom, T=0.2, Nt=5, volatility=0.3, components=comp)
        solver = HJBFDMSolver(prob)
        xx, yy = np.meshgrid(np.linspace(0, 1, 11), np.linspace(0, 1, 11), indexing="ij")
        u = (xx**2 + 0.5 * yy**2).ravel()  # nonzero, unequal second derivatives per axis
        m = np.ones_like(u)
        grads = solver._compute_gradients_nd(u, time=0.0)
        sigma = 0.3
        h_scalar = solver._evaluate_hamiltonian_vectorized(u, m, grads, volatility_at_n=sigma, time=0.0)
        h_tensor = solver._evaluate_hamiltonian_vectorized(
            u, m, grads, volatility_tensor_at_n=np.diag([sigma, sigma]), time=0.0
        )
        np.testing.assert_allclose(h_tensor, h_scalar, rtol=0, atol=1e-13)  # was ~3.3x off (sigma vs sigma^2)


class TestGeometryBoundsAccessor:
    """Issue #1056: the .bounds / get_bounding_box accessors are non-uniform across geometry
    classes, but get_bounds() is the one accessor present on ALL of them (the Geometry ABC
    contract). Pin that uniform contract so it is not eroded; the .bounds non-uniformity itself
    remains tracked in #1056."""

    @staticmethod
    def _geometries():
        from mfgarchon.geometry import TensorProductGrid
        from mfgarchon.geometry.boundary import no_flux_bc
        from mfgarchon.geometry.implicit.csg_operations import (
            DifferenceDomain,
            IntersectionDomain,
            UnionDomain,
        )
        from mfgarchon.geometry.implicit.hyperrectangle import Hyperrectangle
        from mfgarchon.geometry.implicit.hypersphere import Hypersphere

        box = Hyperrectangle(bounds=[(0.0, 1.0), (0.0, 1.0)])
        ball = Hypersphere(center=[0.5, 0.5], radius=0.4)
        return [
            (
                "TensorProductGrid",
                TensorProductGrid(
                    bounds=[(0.0, 1.0), (0.0, 2.0)], Nx_points=[5, 6], boundary_conditions=no_flux_bc(dimension=2)
                ),
            ),
            ("Hyperrectangle", box),
            ("Hypersphere", ball),
            ("UnionDomain", UnionDomain([box, ball])),
            ("IntersectionDomain", IntersectionDomain([box, ball])),
            ("DifferenceDomain", DifferenceDomain(box, ball)),
        ]

    def test_get_bounds_uniform_contract(self):
        """Every geometry exposes get_bounds() -> (mins, maxs), each length d, mins <= maxs."""
        for name, geom in self._geometries():
            result = geom.get_bounds()
            assert isinstance(result, tuple), f"{name}: get_bounds must return a tuple"
            assert len(result) == 2, f"{name}: get_bounds must return (mins, maxs)"
            mins, maxs = np.asarray(result[0], dtype=float), np.asarray(result[1], dtype=float)
            assert mins.shape == maxs.shape, f"{name}: mins/maxs shape mismatch"
            assert np.all(mins <= maxs), f"{name}: mins must be <= maxs, got {mins} / {maxs}"

    def test_get_bounding_box_is_derived_view_of_get_bounds(self):
        """For the implicit family, get_bounding_box() is the (d, 2) view of the same source:
        column_stack(get_bounds()) == get_bounding_box() (Issue #1056)."""
        from mfgarchon.geometry.implicit.csg_operations import (
            DifferenceDomain,
            IntersectionDomain,
            UnionDomain,
        )
        from mfgarchon.geometry.implicit.hyperrectangle import Hyperrectangle
        from mfgarchon.geometry.implicit.hypersphere import Hypersphere

        box = Hyperrectangle(bounds=[(0.0, 1.0), (0.0, 1.0)])
        ball = Hypersphere(center=[0.5, 0.5], radius=0.4)
        for name, geom in [
            ("Hyperrectangle", box),
            ("Hypersphere", ball),
            ("UnionDomain", UnionDomain([box, ball])),
            ("IntersectionDomain", IntersectionDomain([box, ball])),
            ("DifferenceDomain", DifferenceDomain(box, ball)),
        ]:
            mins, maxs = geom.get_bounds()
            np.testing.assert_allclose(np.column_stack([mins, maxs]), geom.get_bounding_box(), atol=1e-12, err_msg=name)


class TestBoundaryToleranceSingleSource:
    """Issue #1101: boundary on-wall tolerances are single-sourced in
    geometry/boundary/tolerances.py. Pin the values (a future edit cannot silently shift them)
    and pin that the key classifier defaults reference the constants — so the scattered magic
    literals do not regrow. The values are intentionally distinct (grid-exact vs scattered vs SDF)
    and are NOT collapsed to one (that would loosen analytic boundary detection 4 decades)."""

    def test_constant_values_pinned(self):
        from mfgarchon.geometry.boundary import tolerances as tol

        assert tol.BOUNDARY_TOL == 1e-6
        assert tol.ONWALL_TOL == 1e-10
        assert tol.SDF_BOUNDARY_TOL == 1e-8
        assert tol.BOUNDARY_REL_TOL == 1e-12


class TestOutwardNormalSourceAgreement:
    """Issue #1114: the two outward-normal sources (face-derived vs SDF-gradient) must agree on
    outer-box walls. `get_outward_normal` returns the exact face normal there — NOT the obstacle
    SDF gradient — for Difference-style domains (outer box + obstacle SDF); the SDF gradient is
    used only for genuinely curved boundaries."""

    @staticmethod
    def _difference_bc():
        from mfgarchon.geometry.boundary.conditions import BCSegment, BCType, BoundaryConditions

        def obstacle_sdf(x):
            return 0.2 - np.sqrt((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2)

        bc = BoundaryConditions(segments=[BCSegment(name="w", bc_type=BCType.NO_FLUX, boundary="x_min")], dimension=2)
        bc.domain_bounds = np.array([[0.0, 1.0], [0.0, 1.0]])
        bc.domain_sdf = obstacle_sdf
        return bc

    def test_outer_wall_uses_face_normal_not_obstacle_sdf(self):
        bc = self._difference_bc()
        point = np.array([0.0, 0.5])  # on the outer left wall
        normal = bc.get_outward_normal(point)
        # exact face normal, not the obstacle-pointing SDF gradient (the #1114 misfire)
        np.testing.assert_allclose(normal, [-1.0, 0.0], atol=1e-12)
        # and it agrees with the canonical face-derived source
        face = bc.identify_boundary_face(point)
        np.testing.assert_allclose(normal, bc.outward_normal_for_face(face, dimension=2), atol=1e-12)

    def test_curved_boundary_still_uses_sdf_gradient(self):
        bc = self._difference_bc()
        # A point on the obstacle surface at a DIAGONAL (interior to the box, not on any outer
        # wall). A face normal could only be axis-aligned, so a diagonal result proves the SDF
        # gradient path is used — not snapped to an axis face.
        d = 0.2 / np.sqrt(2.0)
        point = np.array([0.5 + d, 0.5 + d])  # on the r=0.2 obstacle circle, 45 degrees
        normal = bc.get_outward_normal(point)
        assert normal is not None
        np.testing.assert_allclose(np.linalg.norm(normal), 1.0, atol=1e-9)
        # diagonal => both components non-trivial (an axis face normal would have a zero component)
        assert abs(normal[0]) > 0.1
        assert abs(normal[1]) > 0.1


class TestDiffusionOperatorSingleSource:
    """Issue #1228: the tensor-diffusion operator has one owner. `operators.differential.diffusion`
    (DiffusionOperator/apply_diffusion) now delegates its tensor path to the lower-level
    `utils.numerical.tensor_calculus.diffusion`; this pins the two entry points to agree, so a
    future private re-implementation in either is caught (the silent-divergence bug class)."""

    def test_apply_diffusion_agrees_with_tensor_calculus(self):
        import warnings

        from mfgarchon.geometry.boundary import no_flux_bc
        from mfgarchon.operators.differential.diffusion import apply_diffusion
        from mfgarchon.utils.numerical.tensor_calculus import diffusion as tc_diffusion

        rng = np.random.RandomState(0)
        u2 = rng.rand(9, 8)
        cases = [
            ("2D scalar", u2, 0.2, [0.1, 0.12], None),
            ("2D diag", u2, np.diag([0.1, 0.2]), [0.1, 0.12], None),
            ("2D full", u2, np.array([[0.15, 0.03], [0.03, 0.2]]), [0.1, 0.12], None),
            ("2D full no_flux", u2, np.array([[0.15, 0.03], [0.03, 0.2]]), [0.1, 0.12], no_flux_bc(dimension=2)),
            ("3D full", rng.rand(6, 5, 4), np.diag([0.1, 0.15, 0.2]), [0.1, 0.12, 0.15], None),
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, u, coeff, sp, bc in cases:
                # Without a BC every axis wraps (#3125).
                periods = (
                    None
                    if bc is not None
                    else {axis: n * h for axis, (n, h) in enumerate(zip(u.shape, sp, strict=True))}
                )
                a = np.asarray(apply_diffusion(u, coeff, sp, bc=bc, periods=periods))
                b = np.asarray(tc_diffusion(u, coeff, sp, bc=bc, periods=periods))
                np.testing.assert_array_equal(a, b, err_msg=name)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestHJBResidualNormGridScaling:
    """``hjb_residual_norm`` is the problem's measure's L2, ``sqrt(sum_i w_i F_i^2)``, and the weights are the point.

    The 24-axis discrimination ratchet (#1906) measured that dropping the grid scaling, then ``sqrt(dx)``, was killed by
    ZERO of 6138 tests. An iteration comparing an unscaled residual against a scaled one is on a scale 4.5x apart at
    Nx=21, rejects every step, returns its input unchanged, and reports the residual at the starting iterate, which
    reads as a five-order improvement (#1878). Since #1885 the scaling is the measure's weights, the same ones every
    inner HJB stop and its bound read.

    Pinned against an EXTERNAL oracle rather than against a second implementation: the weights exist so the number does
    not change meaning under refinement, so the law is that the discrete norm converges to the continuum one. For
    ``f(x) = sin(pi x)`` on [0, 1], ``int_0^1 sin^2 = 1/2``, so the limit is ``1/sqrt(2)`` in closed form. Without the
    weights the same quantity grows as ``sqrt(Nx)`` and matches nothing.
    """

    @staticmethod
    def _measure(nx: int):
        from mfgarchon.core.mfg_problem import SpatialMeasure
        from mfgarchon.geometry import TensorProductGrid
        from mfgarchon.geometry.boundary import no_flux_bc

        grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[nx], boundary_conditions=no_flux_bc(dimension=1))
        return SpatialMeasure(np.asarray(grid.measure_weights(), dtype=float), "grid")

    @pytest.mark.parametrize("nx", [51, 201, 801, 3201])
    def test_the_scaled_norm_converges_to_the_continuum_l2_norm(self, nx: int):
        from mfgarchon.alg.numerical.hjb_solvers.base_hjb import hjb_residual_norm

        f = np.sin(np.pi * np.linspace(0.0, 1.0, nx))
        # EXACT, not asymptotic: sum_i sin^2(pi i / (nx-1)) = (nx-1)/2 identically, and the two half-weight wall nodes
        # hold sin = 0, so sum_i w_i f_i^2 = 1/2 at every resolution. A tolerance is not needed and would only hide drift.
        assert hjb_residual_norm(f, self._measure(nx)) == pytest.approx(1.0 / np.sqrt(2.0), abs=1e-14)

    def test_the_unscaled_norm_does_not_converge_at_all(self):
        """The control: without the scaling the quantity has no continuum limit to converge to."""
        norms = []
        for nx in (51, 201, 801, 3201):
            f = np.sin(np.pi * np.linspace(0.0, 1.0, nx))
            norms.append(float(np.linalg.norm(f)))
        ratios = [b / a for a, b in pairwise(norms)]
        # Each refinement quadruples (nx-1), so an unscaled 2-norm doubles -- measured exactly
        # 2.0 at every step. The scaled norm is flat at 1/sqrt(2) over the same four grids, so
        # this control establishes that the test above measures the scaling and not the field.
        assert all(r == pytest.approx(2.0, abs=1e-12) for r in ratios), f"unscaled ratios {ratios}"

    def test_the_scaling_is_what_makes_two_resolutions_comparable(self):
        """A residual of the same size on two grids must produce the same number."""
        from mfgarchon.alg.numerical.hjb_solvers.base_hjb import hjb_residual_norm

        coarse = np.sin(np.pi * np.linspace(0.0, 1.0, 51))
        fine = np.sin(np.pi * np.linspace(0.0, 1.0, 3201))
        assert hjb_residual_norm(coarse, self._measure(51)) == pytest.approx(
            hjb_residual_norm(fine, self._measure(3201)), rel=1e-3
        )


class TestPicardCriterionIsAConjunction:
    """``check_convergence_criteria`` bounds the relative change, AND the absolute one when asked (#2555).

    Measured by the 24-axis ratchet (#1906): reading the ``and`` as ``or`` was killed by ZERO of
    6138 tests, when the criterion was relative-and-absolute unconditionally. #2555 made the absolute
    half opt-in (CONVENTIONS.md § 9); the conjunction survives between the relative test and the
    opt-in absolute one.

    The cases below include the ones where a conjunction and a disjunction disagree; a test
    that only checks "both small -> True" and "both large -> False" passes under either.
    """

    TOL = 1e-6

    def test_a_small_relative_error_alone_is_convergence_unless_an_absolute_bound_is_asked_for(self):
        from mfgarchon.alg.numerical.coupling.fixed_point_utils import check_convergence_criteria

        assert check_convergence_criteria(1e-9, 1e-9, 1.0, 1.0, self.TOL)[0] is True
        assert check_convergence_criteria(1e-9, 1e-9, 1.0, 1.0, self.TOL, absolute_tolerance=self.TOL)[0] is False

    def test_a_small_absolute_error_alone_is_not_convergence(self):
        from mfgarchon.alg.numerical.coupling.fixed_point_utils import check_convergence_criteria

        assert check_convergence_criteria(1.0, 1.0, 1e-9, 1e-9, self.TOL)[0] is False
        assert check_convergence_criteria(1.0, 1.0, 1e-9, 1e-9, self.TOL, absolute_tolerance=self.TOL)[0] is False

    def test_both_below_tolerance_is_convergence_and_says_so(self):
        from mfgarchon.alg.numerical.coupling.fixed_point_utils import check_convergence_criteria

        converged, reason = check_convergence_criteria(1e-9, 1e-8, 1e-7, 1e-9, self.TOL)
        assert converged is True
        assert "Converged" in reason

    def test_one_field_converging_is_not_enough_either(self):
        """The `max` over (U, M) is the other half of the conjunction, and #1914 is its shape.

        On the fixture of #1914 the density's error falls three orders while the value
        function's rises two. A criterion that accepted the smaller of the two fields would
        call that solve converged.
        """
        from mfgarchon.alg.numerical.coupling.fixed_point_utils import check_convergence_criteria

        u_diverging, m_settled = 8.9e1, 4.1e-3
        converged, _ = check_convergence_criteria(u_diverging, m_settled, u_diverging, m_settled, self.TOL)
        assert converged is False
