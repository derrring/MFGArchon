"""RFC #1596: single-source sigma->D tensor convention (folds #1548, #1549; re-founds #1079).

Convention pinned here (so a future private re-fork fails loudly -- the silent-divergence bug class):

- ``sigma`` is the SDE VOLATILITY (a standard deviation) everywhere. Conversion sigma->D is owned by
  ``diffusion_from_volatility`` (Issue #811): scalar -> D = sigma^2/2; (d,d) -> D = 1/2 S S^T where
  the (d,d) input is the SYMMETRIC standard-deviation matrix S (symmetric square root of covariance).
- Squaring is UNIVERSAL (a diagonal std-dev tensor must match the scalar path -- the #1079/#1548
  divergence). Symmetry is a CONSUMER admissibility gate (grid solvers reject an asymmetric (d,d)).
- ``DiffusionOperator`` (Path A) is a pure div(D grad u): the coefficient is the already-converted D,
  no branch squares, so scalar / diagonal-vector / diagonal-tensor for identical isotropic physics
  agree (the #1549 10x shape-flip).
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon.operators.differential.diffusion import DiffusionOperator
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility, volatility_from_diffusion


class TestKernelConvention:
    """The single-source converter defines D = 1/2 S S^T for a (d,d) volatility."""

    def test_tensor_is_half_SSt_and_symmetric(self) -> None:
        S = np.array([[0.2, 0.05], [0.05, 0.3]])
        D = diffusion_from_volatility(S, kind="tensor")
        np.testing.assert_allclose(D, 0.5 * S @ S.T)
        np.testing.assert_allclose(D, D.T)  # D is always symmetric

    def test_scalar_is_half_sigma_squared(self) -> None:
        assert diffusion_from_volatility(0.3) == pytest.approx(0.5 * 0.3**2)


class TestDiffusionOperatorShapeConsistency:
    """Path A: scalar / diagonal-vector / diagonal-tensor for identical isotropic physics agree
    (the #1549 10x shape-flip); from_volatility routes sigma->D through the single source."""

    def test_scalar_vector_tensor_agree(self) -> None:
        rng = np.random.default_rng(2)
        u = rng.standard_normal((18, 18))
        spac = [0.1, 0.1]
        fs = (18, 18)
        torus = {0: fs[0] * spac[0], 1: fs[1] * spac[1]}  # every axis wraps (#3125)
        D = 0.005
        a = DiffusionOperator(D, spac, fs, periods=torus)(u)
        b = DiffusionOperator(np.array([D, D]), spac, fs, periods=torus)(u)
        c = DiffusionOperator(np.diag([D, D]), spac, fs, periods=torus)(u)
        np.testing.assert_allclose(a, b, atol=1e-12)
        np.testing.assert_allclose(a, c, atol=1e-12)

    def test_from_volatility_matches_manual_D(self) -> None:
        rng = np.random.default_rng(3)
        u = rng.standard_normal((16, 16))
        spac = [0.1, 0.1]
        fs = (16, 16)
        torus = {0: fs[0] * spac[0], 1: fs[1] * spac[1]}  # every axis wraps (#3125)
        sigma = 0.2
        from_vol = DiffusionOperator.from_volatility(sigma, spac, fs, periods=torus)(u)
        manual = DiffusionOperator(0.5 * sigma**2, spac, fs, periods=torus)(u)
        np.testing.assert_allclose(from_vol, manual, atol=1e-14)

    def test_from_volatility_tensor_matches_half_SSt(self) -> None:
        """from_volatility((d,d) S) must apply D = 1/2 S S^T end-to-end -- equal to constructing the
        operator with that D directly. Kills the routing mutant kind='tensor'->'field' (which would
        square elementwise instead of forming S S^T). Diagonal-vector and scalar are covered above."""
        rng = np.random.default_rng(4)
        u = rng.standard_normal((16, 16))
        spac = [0.1, 0.1]
        fs = (16, 16)
        torus = {0: fs[0] * spac[0], 1: fs[1] * spac[1]}  # every axis wraps (#3125)
        S = np.array([[0.2, 0.05], [0.05, 0.3]])  # symmetric PSD, nonzero off-diagonal
        from_vol = DiffusionOperator.from_volatility(S, spac, fs, periods=torus)(u)
        direct = DiffusionOperator(0.5 * S @ S.T, spac, fs, periods=torus)(u)
        np.testing.assert_allclose(from_vol, direct, atol=1e-14)

    def test_from_volatility_vector_matches_diag_half_sigma_sq(self) -> None:
        """from_volatility((d,) per-axis sigma) applies D_i = sigma_i^2/2 on the diagonal."""
        rng = np.random.default_rng(5)
        u = rng.standard_normal((16, 16))
        spac = [0.1, 0.1]
        fs = (16, 16)
        torus = {0: fs[0] * spac[0], 1: fs[1] * spac[1]}  # every axis wraps (#3125)
        sigma = np.array([0.2, 0.3])
        from_vol = DiffusionOperator.from_volatility(sigma, spac, fs, periods=torus)(u)
        direct = DiffusionOperator(np.diag(0.5 * sigma**2), spac, fs, periods=torus)(u)
        np.testing.assert_allclose(from_vol, direct, atol=1e-14)

    def test_tensor_coefficient_asymmetric_rejected(self) -> None:
        with pytest.raises(ValueError, match="symmetric"):
            DiffusionOperator(np.array([[0.02, 0.01], [0.0, 0.03]]), [0.1, 0.1], (10, 10))

    def test_from_volatility_asymmetric_rejected(self) -> None:
        with pytest.raises(ValueError, match="symmetric"):
            DiffusionOperator.from_volatility(np.array([[0.2, 0.1], [0.0, 0.3]]), [0.1, 0.1], (10, 10))

    def test_varying_tensor_asymmetric_rejected(self) -> None:
        """The spatially-varying (*field_shape, d, d) D(x) branch gates symmetry too (an asymmetric
        D_field injects a spurious antisymmetric-advection term downstream); the constant (d,d) branch
        already gates, this pins the varying branch to match."""
        D_field = np.zeros((6, 6, 2, 2))
        D_field[..., 0, 0] = 0.02
        D_field[..., 1, 1] = 0.03
        D_field[..., 0, 1] = 0.01
        D_field[..., 1, 0] = 0.0  # asymmetric at every point
        with pytest.raises(ValueError, match="symmetric"):
            DiffusionOperator(D_field, [0.1, 0.1], (6, 6))


class TestInverseRoundTrip:
    """volatility->D->volatility lands back on a SYMMETRIC S that passes the consumer gate."""

    def test_roundtrip_symmetric(self) -> None:
        D = np.array([[0.02, 0.005], [0.005, 0.045]])
        S = volatility_from_diffusion(D, kind="tensor")
        np.testing.assert_allclose(S, S.T)  # symmetric square root, not a Cholesky factor
        np.testing.assert_allclose(diffusion_from_volatility(S, kind="tensor"), D, atol=1e-14)

    def test_diagonal_D_roundtrips_to_sqrt(self) -> None:
        D = np.diag([0.02, 0.045])
        S = volatility_from_diffusion(D, kind="tensor")
        # symmetric sqrt of 2D on the diagonal = sqrt(2 * D_ii)
        np.testing.assert_allclose(np.diag(S), np.sqrt(2.0 * np.diag(D)), atol=1e-12)

    def test_non_psd_D_rejected(self) -> None:
        """A (d,d) diffusion tensor with a negative eigenvalue has no real symmetric square root;
        volatility_from_diffusion must raise rather than silently clip to the nearest PSD (which would
        return a wrong volatility with no error)."""
        D_bad = np.array([[0.02, 0.05], [0.05, 0.01]])  # det < 0 -> a negative eigenvalue
        with pytest.raises(ValueError, match="positive semi-definite"):
            volatility_from_diffusion(D_bad, kind="tensor")
