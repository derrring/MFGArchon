"""
Unit tests for class-based Hamiltonian and Lagrangian (Issues #651, #667, #673).

Tests the new class hierarchy:
- MFGOperatorBase: Common base for H and L
- HamiltonianBase: Full MFG Hamiltonian H(t, x, p, m)
- LagrangianBase: Full MFG Lagrangian L(x, α, m, t)
- Legendre transform duality between H and L
"""

import pytest

import numpy as np

from mfgarchon.core.hamiltonian import (
    # Control cost classes
    BoundedControlCost,
    CongestionHamiltonian,
    # Dual classes (Legendre transform)
    DualHamiltonian,
    DualLagrangian,
    HamiltonianBase,
    L1ControlCost,
    LagrangianBase,
    QuadraticControlCost,
    QuadraticMFGHamiltonian,
    SeparableHamiltonian,
    create_hamiltonian,
)


class TestControlCostBase:
    """Tests for original ControlCostBase hierarchy."""

    def test_quadratic_control_cost_minimize(self):
        """Quadratic control cost: alpha* = -p/lambda. Name kept at `_minimize` deliberately --
        it is a discrimination-killmatrix node ID, and renaming it detaches the entry (#2373)."""
        cost = QuadraticControlCost(control_cost=2.0)
        p = np.array([1.0, 2.0, -3.0])

        alpha = cost.optimal_control(p)

        # α* = -p/λ for MINIMIZE
        expected = np.array([-0.5, -1.0, 1.5])
        np.testing.assert_allclose(alpha, expected)

    def test_l1_control_cost_bang_bang(self):
        """Test L1 control cost gives bang-bang control."""
        cost = L1ControlCost(control_cost=1.5)
        p = np.array([0.5, 2.0, -3.0])

        alpha = cost.optimal_control(p)

        # α* = -sign(p) where |p| > λ, else 0
        expected = np.array([0.0, -1.0, 1.0])
        np.testing.assert_allclose(alpha, expected)

    def test_bounded_control_cost_clipping(self):
        """Test bounded control cost clips at max_control."""
        cost = BoundedControlCost(control_cost=1.0, max_control=1.5)
        p = np.array([1.0, 2.0, 3.0])

        alpha = cost.optimal_control(p)

        # Unconstrained would be -p, but clipped at ±1.5
        expected = np.array([-1.0, -1.5, -1.5])
        np.testing.assert_allclose(alpha, expected)


class TestMFGOperatorBase:
    """Tests for MFGOperatorBase common interface."""

    def test_hamiltonian_is_hamiltonian(self):
        """Test HamiltonianBase.is_hamiltonian returns True."""
        H = SeparableHamiltonian(control_cost=QuadraticControlCost())
        assert H.is_hamiltonian is True
        assert H.is_lagrangian is False

    def test_lagrangian_is_lagrangian(self):
        """Test LagrangianBase.is_lagrangian returns True."""

        class TestLagrangian(LagrangianBase):
            def __call__(self, t, x, alpha, m):
                return 0.5 * np.sum(alpha**2)

        L = TestLagrangian()
        assert L.is_lagrangian is True
        assert L.is_hamiltonian is False


class TestHamiltonianBase:
    """Tests for HamiltonianBase interface."""

    @pytest.fixture
    def simple_hamiltonian(self):
        """Create a simple separable Hamiltonian for testing."""
        return SeparableHamiltonian(
            control_cost=QuadraticControlCost(control_cost=2.0),
            coupling=lambda m: m**2,
            coupling_dm=lambda m: 2 * m,
        )

    def test_hamiltonian_evaluation(self, simple_hamiltonian):
        """Test Hamiltonian __call__ evaluation."""
        x = np.array([0.5])
        m = 0.3
        p = np.array([1.0])
        t = 0.0

        H_val = simple_hamiltonian(x=x, m=m, p=p, t=t)

        # H = ½|p|²/λ - f(m) = 0.5 * 1.0 / 2.0 - 0.09 = 0.16
        expected = 0.5 * 1.0 / 2.0 - 0.3**2
        assert abs(H_val - expected) < 1e-10

    def test_hamiltonian_dp_analytic(self, simple_hamiltonian):
        """Test ∂H/∂p computation (analytic for quadratic)."""
        x = np.array([0.5])
        m = 0.3
        p = np.array([1.0])
        t = 0.0

        dp = simple_hamiltonian.dp(x=x, m=m, p=p, t=t)

        # For quadratic H_control = ½|p|²/λ, ∂H/∂p = p/λ
        expected = np.array([0.5])  # p/λ = 1/2
        np.testing.assert_allclose(dp, expected)

    def test_hamiltonian_dm_analytic(self, simple_hamiltonian):
        """Test ∂H/∂m computation (analytic when coupling_dm provided)."""
        x = np.array([0.5])
        m = 0.3
        p = np.array([1.0])
        t = 0.0

        dm = simple_hamiltonian.dm(x=x, m=m, p=p, t=t)

        # dH/dm = -f'(m) = -2m = -0.6
        assert abs(dm - (-0.6)) < 1e-10

    def test_hamiltonian_optimal_control(self, simple_hamiltonian):
        """Test optimal control computation."""
        x = np.array([0.5])
        m = 0.3
        p = np.array([1.0])
        t = 0.0

        alpha = simple_hamiltonian.optimal_control(x=x, m=m, p=p, t=t)

        # For quadratic: α* = -p/λ (MINIMIZE)
        expected = np.array([-0.5])
        np.testing.assert_allclose(alpha, expected)

    def test_hamiltonian_finite_diff_dm(self):
        """Test finite difference fallback for dm when coupling_dm not provided."""
        H = SeparableHamiltonian(
            control_cost=QuadraticControlCost(control_cost=1.0),
            coupling=lambda m: m**2,
            # No coupling_dm provided - should use finite diff
        )
        x = np.array([0.5])
        m = 0.3
        p = np.array([1.0])
        t = 0.0

        dm = H.dm(x=x, m=m, p=p, t=t)

        # Should approximate dH/dm = -f'(m) = -2m = -0.6
        assert abs(dm - (-0.6)) < 0.01  # Allow some FD error


class TestLagrangianBase:
    """Tests for LagrangianBase interface."""

    @pytest.fixture
    def quadratic_lagrangian(self):
        """Create a quadratic Lagrangian for testing."""

        class QuadraticLagrangian(LagrangianBase):
            convex_in_alpha = True

            def __init__(self, lam=1.0):
                super().__init__()
                self.lam = lam

            def __call__(self, t, x, alpha, m):
                return 0.5 * self.lam * np.sum(alpha**2)

        return QuadraticLagrangian(lam=2.0)

    def test_lagrangian_evaluation(self, quadratic_lagrangian):
        """Test Lagrangian __call__ evaluation."""
        x = np.array([0.5])
        alpha = np.array([1.0])
        m = 0.3
        t = 0.0

        L_val = quadratic_lagrangian(x=x, alpha=alpha, m=m, t=t)

        # L = ½λ|α|² = 0.5 * 2 * 1 = 1.0
        assert abs(L_val - 1.0) < 1e-10

    def test_lagrangian_to_hamiltonian(self, quadratic_lagrangian):
        """Test Legendre transform L -> H."""
        H = quadratic_lagrangian.legendre_transform()

        assert isinstance(H, DualHamiltonian)

        # For L = ½λ|α|², H = ½|p|²/λ
        # With λ=2, p=1: H = 0.5 * 1 / 2 = 0.25
        x = np.array([0.5])
        m = 0.3
        p = np.array([1.0])
        t = 0.0

        H_val = H(x=x, m=m, p=p, t=t)
        assert abs(H_val - 0.25) < 0.05  # Allow numerical tolerance


class TestLegendreDuality:
    """Tests for Legendre transform duality (Issue #651)."""

    def test_hamiltonian_to_lagrangian(self):
        """Test inverse Legendre transform H -> L."""
        H = SeparableHamiltonian(
            control_cost=QuadraticControlCost(control_cost=2.0),
        )
        L = H.legendre_transform()

        assert isinstance(L, DualLagrangian)

        # For H = ½|p|²/λ, L = ½λ|α|²
        # With λ=2, α=1: L = 0.5 * 2 * 1 = 1.0
        x = np.array([0.5])
        alpha = np.array([1.0])
        m = 0.3
        t = 0.0

        L_val = L(x=x, alpha=alpha, m=m, t=t)
        assert abs(L_val - 1.0) < 0.1  # Allow numerical tolerance

    def test_duality_cycle_l_h_l(self):
        """Test L -> H -> L recovers original."""

        class QuadraticLagrangian(LagrangianBase):
            convex_in_alpha = True

            def __init__(self, lam=1.0):
                super().__init__()
                self.lam = lam

            def __call__(self, t, x, alpha, m):
                return 0.5 * self.lam * np.sum(alpha**2)

        L_orig = QuadraticLagrangian(lam=2.0)
        H_from_L = L_orig.legendre_transform()
        L_recovered = H_from_L.legendre_transform()

        x = np.array([0.5])
        alpha = np.array([1.0])
        m = 0.3
        t = 0.0

        L_orig_val = L_orig(x=x, alpha=alpha, m=m, t=t)
        L_recovered_val = L_recovered(x=x, alpha=alpha, m=m, t=t)

        # Should recover original within numerical tolerance
        assert abs(L_recovered_val - L_orig_val) < 0.2

    def test_dual_hamiltonian_returns_sup_not_inf(self):
        """Issue #1185: the Legendre pairing H(p) = sup_a {-p.a - L(a)} = L*(-p) (#2375 ruling 5) is a
        supremum by definition. Pre-fix the 1D ``DualHamiltonian.__call__`` returned the *infimum* -- the value
        at a control bound -- disagreeing with its own ``dp`` argmax and with the d>1 scipy branch.

        The original discriminator was MINIMIZE versus MAXIMIZE giving the same conjugate; #2373
        removed the direction, so what remains is the value itself. That is the stronger half: the
        pre-fix bug returned the bound infimum of about -110 against a true sup of 0.25, so the
        analytic value separates fixed from broken on its own, without needing a second sense to
        compare against.
        """

        class _QuadL(LagrangianBase):
            convex_in_alpha = True

            def __init__(self, lam):
                super().__init__()
                self.lam = lam

            def __call__(self, t, x, alpha, m):
                return 0.5 * self.lam * np.sum(np.atleast_1d(alpha) ** 2)

        x, m, p, t = np.array([0.5]), 0.3, np.array([1.0]), 0.0
        H = _QuadL(2.0).legendre_transform()

        # H = sup_a {-p a - 0.5 lam a^2} = p^2/(2 lam) = 0.25 (lam=2, p=1); NOT the
        # bound infimum -110 the pre-fix branch returned.
        assert abs(H(x=x, m=m, p=p, t=t) - 0.25) < 0.05
        # the 1D branch must agree with the d>1 scipy branch: H([1,1]) = |p|^2/(2 lam) = 0.5
        assert abs(H(x=x, m=m, p=np.array([1.0, 1.0]), t=t) - 0.5) < 0.05
        # envelope consistency: H(p) == -p.alpha* - L(alpha*) with alpha* = -dp, i.e.
        # p.dp - L(-dp); L is even here, so L(-dp) is written as L(dp)
        a = float(H.dp(x=x, m=m, p=p, t=t)[0])
        assert abs(H(x=x, m=m, p=p, t=t) - (1.0 * a - 0.5 * 2.0 * a**2)) < 1e-2

    def test_dual_lagrangian_returns_sup_not_inf(self):
        """Issue #1185: the DualLagrangian L(a) = sup_p {-p.a - H(p)} (#2375 ruling 5) must be the
        supremum, not the infimum. Written against MAXIMIZE until #2373 removed the direction; the
        analytic value below is what separates fixed from broken and needs no second sense."""
        x, alpha, m, t = np.array([0.5]), np.array([1.0]), 0.3, 0.0
        H = SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=2.0))
        L = H.legendre_transform()
        # L(alpha) = sup_p {-p alpha - H(p)} = 0.5 lam alpha^2 = 1.0 at lam=2, alpha=1
        assert abs(L(x=x, alpha=alpha, m=m, t=t) - 1.0) < 0.1


class TestQuadraticMFGHamiltonian:
    """Tests for QuadraticMFGHamiltonian."""

    def test_default_hamiltonian_matches_mfg_problem_default(self):
        """Test QuadraticMFGHamiltonian gives same result as MFGProblem default."""
        H = QuadraticMFGHamiltonian(coupling_coefficient=1.0)

        x = np.array([0.5])
        m = 0.3
        p = np.array([1.0])
        t = 0.0

        H_val = H(x=x, m=m, p=p, t=t)

        # H = ½c|p|² - m² = 0.5 * 1.0 * 1.0 - 0.09 = 0.41
        expected = 0.5 * 1.0 * 1.0**2 - 0.3**2
        assert abs(H_val - expected) < 1e-10

    def test_default_hamiltonian_dm(self):
        """Test QuadraticMFGHamiltonian.dm() = -2m."""
        H = QuadraticMFGHamiltonian(coupling_coefficient=1.0)

        x = np.array([0.5])
        m = 0.3
        p = np.array([1.0])
        t = 0.0

        dm = H.dm(x=x, m=m, p=p, t=t)

        assert abs(dm - (-0.6)) < 1e-10

    @pytest.mark.parametrize("c", [0.0, -1.0])
    @pytest.mark.parametrize(
        "build",
        [QuadraticMFGHamiltonian, lambda c: create_hamiltonian("default", coupling_coefficient=c)],
        ids=["constructor", "create_hamiltonian"],
    )
    def test_a_non_positive_coupling_coefficient_is_refused(self, build, c):
        """#2980: c <= 0 built lambda = 1, so the solve read c = 1 while ``coupling_coefficient`` reported c. c = 0.5
        is the control: it builds lambda = 2."""
        assert build(0.5).control_cost.lambda_ == 2.0
        with pytest.raises(ValueError, match=r"coupling_coefficient must be positive, got -?\d.*\(#2980\)"):
            build(c)


class TestCreateHamiltonian:
    """Tests for create_hamiltonian factory function."""

    def test_create_quadratic(self):
        """Test creating quadratic Hamiltonian via factory."""
        H = create_hamiltonian("quadratic", control_cost=2.0)

        assert isinstance(H, SeparableHamiltonian)

        x = np.array([0.5])
        m = 0.0
        p = np.array([1.0])
        t = 0.0

        H_val = H(x=x, m=m, p=p, t=t)
        # H = ½|p|²/λ = 0.5 * 1 / 2 = 0.25
        assert abs(H_val - 0.25) < 1e-10

    def test_create_default(self):
        """Test creating default MFG Hamiltonian via factory."""
        H = create_hamiltonian("default", coupling_coefficient=2.0)

        assert isinstance(H, QuadraticMFGHamiltonian)
        assert H.coupling_coefficient == 2.0

    def test_create_invalid_raises(self):
        """Test that invalid type raises ValueError."""
        with pytest.raises(ValueError, match="Unknown hamiltonian_type"):
            create_hamiltonian("invalid_type")


# Issue #673: TestToLegacyFunc removed - to_legacy_func() method deleted
# Class-based Hamiltonian API is now called directly (no legacy function wrappers)


class TestBatchPolymorphism:
    """Tests for batch-polymorphic Hamiltonian __call__/dp/dm (Issue #775)."""

    @pytest.fixture
    def separable_2d(self):
        """2D separable Hamiltonian with coupling and potential."""
        return SeparableHamiltonian(
            control_cost=QuadraticControlCost(control_cost=2.0),
            potential=lambda t, x: sum(xi**2 for xi in x),
            coupling=lambda m: -(m**2),
            coupling_dm=lambda m: -2 * m,
        )

    @pytest.fixture
    def batch_data_2d(self):
        """Batch inputs: N=5 points in d=2."""
        N, d = 5, 2
        rng = np.random.default_rng(42)
        x = rng.standard_normal((N, d))
        m = rng.uniform(0.1, 2.0, size=N)
        p = rng.standard_normal((N, d))
        return x, m, p

    def test_separable_call_batch(self, separable_2d, batch_data_2d):
        """Batch __call__ returns shape (N,)."""
        x, m, p = batch_data_2d
        result = separable_2d(x=tuple(x.T), m=m, p=p, t=0.0)
        assert isinstance(result, np.ndarray)
        assert result.shape == (5,)

    def test_separable_dp_batch(self, separable_2d, batch_data_2d):
        """Batch dp returns shape (N, d)."""
        x, m, p = batch_data_2d
        result = separable_2d.dp(x=tuple(x.T), m=m, p=p, t=0.0)
        assert isinstance(result, np.ndarray)
        assert result.shape == (5, 2)

    def test_separable_dm_batch(self, separable_2d, batch_data_2d):
        """Batch dm returns shape (N,)."""
        x, m, p = batch_data_2d
        result = separable_2d.dm(x=tuple(x.T), m=m, p=p, t=0.0)
        assert isinstance(result, np.ndarray)
        assert result.shape == (5,)

    def test_separable_batch_matches_pointwise(self, separable_2d, batch_data_2d):
        """Batch results match stacked single-point results."""
        x, m, p = batch_data_2d
        N = x.shape[0]

        # Batch
        H_batch = separable_2d(x=tuple(x.T), m=m, p=p, t=0.0)
        dp_batch = separable_2d.dp(x=tuple(x.T), m=m, p=p, t=0.0)
        dm_batch = separable_2d.dm(x=tuple(x.T), m=m, p=p, t=0.0)

        # Pointwise
        H_pw = np.array([separable_2d(x=tuple(x[i]), m=m[i], p=p[i], t=0.0) for i in range(N)])
        dp_pw = np.stack([separable_2d.dp(x=tuple(x[i]), m=m[i], p=p[i], t=0.0) for i in range(N)])
        dm_pw = np.array([separable_2d.dm(x=tuple(x[i]), m=m[i], p=p[i], t=0.0) for i in range(N)])

        np.testing.assert_allclose(H_batch, H_pw, rtol=1e-12)
        np.testing.assert_allclose(dp_batch, dp_pw, rtol=1e-12)
        np.testing.assert_allclose(dm_batch, dm_pw, rtol=1e-12)

    def test_base_dp_batch_fallback(self):
        """Custom Hamiltonian with no analytic dp uses FD batch path."""

        class CustomH(HamiltonianBase):
            def __call__(self, t, x, p, m):
                # H = sum(p^2) + m (non-separable, no analytic dp)
                p_arr = np.atleast_1d(p)
                return float(np.sum(p_arr**2)) + float(m)

        H = CustomH()
        N, d = 4, 2
        rng = np.random.default_rng(7)
        x = rng.standard_normal((N, d))
        m = rng.uniform(0.1, 2.0, size=N)
        p = rng.standard_normal((N, d))

        result = H.dp(x=tuple(x.T), m=m, p=p, t=0.0)
        assert result.shape == (N, d)

        # Verify against pointwise
        dp_pw = np.stack([H.dp(x=tuple(x[i]), m=m[i], p=p[i], t=0.0) for i in range(N)])
        np.testing.assert_allclose(result, dp_pw, rtol=1e-10)

    def test_base_dm_batch_fallback(self):
        """Custom Hamiltonian with no analytic dm uses FD batch path."""

        class CustomH(HamiltonianBase):
            def __call__(self, t, x, p, m):
                p_arr = np.atleast_1d(p)
                return float(np.sum(p_arr**2)) + float(m) ** 2

        H = CustomH()
        N, d = 4, 2
        rng = np.random.default_rng(7)
        x = rng.standard_normal((N, d))
        m = rng.uniform(0.1, 2.0, size=N)
        p = rng.standard_normal((N, d))

        result = H.dm(x=tuple(x.T), m=m, p=p, t=0.0)
        assert isinstance(result, np.ndarray)
        assert result.shape == (N,)

        # Verify against pointwise
        dm_pw = np.array([H.dm(x=tuple(x[i]), m=m[i], p=p[i], t=0.0) for i in range(N)])
        np.testing.assert_allclose(result, dm_pw, rtol=1e-10)

    def test_single_point_unchanged(self):
        """Single-point calls return same types as before (backward compat)."""
        H = SeparableHamiltonian(
            control_cost=QuadraticControlCost(control_cost=2.0),
            coupling=lambda m: -(m**2),
            coupling_dm=lambda m: -2 * m,
        )
        x = np.array([0.5, 1.0])
        m = 0.3
        p = np.array([1.0, -0.5])

        H_val = H(x=tuple(x.T), m=m, p=p, t=0.0)
        assert isinstance(H_val, float)

        dp_val = H.dp(x=tuple(x.T), m=m, p=p, t=0.0)
        assert isinstance(dp_val, np.ndarray)
        assert dp_val.shape == (2,)

        dm_val = H.dm(x=tuple(x.T), m=m, p=p, t=0.0)
        assert isinstance(dm_val, float)

    def test_dm_no_coupling_batch(self):
        """Batch dm with no coupling returns zeros array."""
        H = SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0))
        N, d = 3, 2
        x = np.zeros((N, d))
        m = np.ones(N)
        p = np.ones((N, d))

        result = H.dm(x=tuple(x.T), m=m, p=p, t=0.0)
        assert isinstance(result, np.ndarray)
        assert result.shape == (N,)
        np.testing.assert_array_equal(result, np.zeros(N))

    def test_quadratic_mfg_batch(self):
        """QuadraticMFGHamiltonian works in batch mode."""
        H = QuadraticMFGHamiltonian(coupling_coefficient=1.0)
        N, d = 5, 2
        rng = np.random.default_rng(99)
        x = rng.standard_normal((N, d))
        m = rng.uniform(0.1, 2.0, size=N)
        p = rng.standard_normal((N, d))

        H_batch = H(x=tuple(x.T), m=m, p=p, t=0.0)
        assert isinstance(H_batch, np.ndarray)
        assert H_batch.shape == (N,)

        # Verify pointwise
        H_pw = np.array([H(x=tuple(x[i]), m=m[i], p=p[i], t=0.0) for i in range(N)])
        np.testing.assert_allclose(H_batch, H_pw, rtol=1e-12)


class TestCongestionHamiltonian:
    """Tests for CongestionHamiltonian (Issue #782)."""

    @pytest.fixture
    def congestion_1d(self):
        """1D congestion Hamiltonian: H = |p|^2/(2*lambda*(1+m)) + V(x)."""
        return CongestionHamiltonian(
            control_cost=QuadraticControlCost(control_cost=2.0),
            congestion_factor=lambda m: 1.0 + m,
            congestion_factor_dm=lambda m: np.ones_like(m) if isinstance(m, np.ndarray) else 1.0,
            potential=lambda t, x: sum(xi**2 for xi in x),
        )

    @pytest.fixture
    def congestion_2d(self):
        """2D congestion Hamiltonian with coupling."""
        gamma, vol = 0.5, 2.0
        return CongestionHamiltonian(
            control_cost=QuadraticControlCost(control_cost=1.0),
            congestion_factor=lambda m: 1.0 + gamma * vol * m,
            congestion_factor_dm=lambda m: np.full_like(m, gamma * vol) if isinstance(m, np.ndarray) else gamma * vol,
            coupling=lambda m: -(m**2),
            coupling_dm=lambda m: -2 * m,
        )

    @pytest.fixture
    def batch_data_2d(self):
        """Batch inputs: N=5 points in d=2."""
        N, d = 5, 2
        rng = np.random.default_rng(42)
        x = rng.standard_normal((N, d))
        m = rng.uniform(0.1, 2.0, size=N)
        p = rng.standard_normal((N, d))
        return x, m, p

    def test_single_point_call(self, congestion_1d):
        """Single-point __call__ returns float."""
        x = np.array([0.5])
        m = 1.0
        p = np.array([3.0])
        result = congestion_1d(x=tuple(x), m=m, p=p, t=0.0)
        assert isinstance(result, float)
        # Manual: |p|^2/(2*lambda*c(m)) - V(x)
        # = 9/(2*2*(1+1)) - 0.25 = 9/8 - 0.25 = 0.875
        expected = 9.0 / (2 * 2.0 * 2.0) - 0.25
        assert result == pytest.approx(expected)

    def test_single_point_dp(self, congestion_1d):
        """Single-point dp returns correct shape and value."""
        x = np.array([0.5])
        m = 1.0
        p = np.array([3.0])
        result = congestion_1d.dp(x=x, m=m, p=p, t=0.0)
        assert result.shape == (1,)
        # dH/dp = p / (lambda * c(m)) = 3 / (2 * 2) = 0.75
        expected = 3.0 / (2.0 * 2.0)
        np.testing.assert_allclose(result, [expected])

    def test_single_point_dm(self, congestion_1d):
        """Single-point dm returns correct value."""
        x = np.array([0.5])
        m = 1.0
        p = np.array([3.0])
        result = congestion_1d.dm(x=x, m=m, p=p, t=0.0)
        assert isinstance(result, float)
        # dH/dm = -c'(m)*|p|^2/(2*lambda*c(m)^2)
        # = -1*9/(2*2*4) = -9/16 = -0.5625
        expected = -1.0 * 9.0 / (2.0 * 2.0 * 4.0)
        assert result == pytest.approx(expected)

    def test_batch_call_shape(self, congestion_2d, batch_data_2d):
        """Batch __call__ returns shape (N,)."""
        x, m, p = batch_data_2d
        result = congestion_2d(x=x, m=m, p=p, t=0.0)
        assert isinstance(result, np.ndarray)
        assert result.shape == (5,)

    def test_batch_dp_shape(self, congestion_2d, batch_data_2d):
        """Batch dp returns shape (N, d)."""
        x, m, p = batch_data_2d
        result = congestion_2d.dp(x=x, m=m, p=p, t=0.0)
        assert isinstance(result, np.ndarray)
        assert result.shape == (5, 2)

    def test_batch_dm_shape(self, congestion_2d, batch_data_2d):
        """Batch dm returns shape (N,)."""
        x, m, p = batch_data_2d
        result = congestion_2d.dm(x=x, m=m, p=p, t=0.0)
        assert isinstance(result, np.ndarray)
        assert result.shape == (5,)

    def test_batch_matches_pointwise(self, congestion_2d, batch_data_2d):
        """Batch results match stacked single-point results."""
        x, m, p = batch_data_2d
        N = x.shape[0]

        H_batch = congestion_2d(x=x, m=m, p=p, t=0.0)
        dp_batch = congestion_2d.dp(x=x, m=m, p=p, t=0.0)
        dm_batch = congestion_2d.dm(x=x, m=m, p=p, t=0.0)

        H_pw = np.array([congestion_2d(x=x[i], m=m[i], p=p[i], t=0.0) for i in range(N)])
        dp_pw = np.stack([congestion_2d.dp(x=x[i], m=m[i], p=p[i], t=0.0) for i in range(N)])
        dm_pw = np.array([congestion_2d.dm(x=x[i], m=m[i], p=p[i], t=0.0) for i in range(N)])

        np.testing.assert_allclose(H_batch, H_pw, rtol=1e-12)
        np.testing.assert_allclose(dp_batch, dp_pw, rtol=1e-12)
        np.testing.assert_allclose(dm_batch, dm_pw, rtol=1e-12)

    def test_unit_congestion_matches_separable(self):
        """With c(m)=1, CongestionHamiltonian reduces to SeparableHamiltonian."""
        cc = QuadraticControlCost(control_cost=2.0)
        coupling = lambda m: -(m**2)  # noqa: E731
        coupling_dm = lambda m: -2 * m  # noqa: E731

        H_cong = CongestionHamiltonian(
            control_cost=cc,
            congestion_factor=lambda m: 1.0,
            congestion_factor_dm=lambda m: 0.0,
            coupling=coupling,
            coupling_dm=coupling_dm,
        )
        H_sep = SeparableHamiltonian(
            control_cost=cc,
            coupling=coupling,
            coupling_dm=coupling_dm,
        )

        rng = np.random.default_rng(123)
        x = rng.standard_normal(2)
        m = 1.5
        p = rng.standard_normal(2)

        np.testing.assert_allclose(H_cong(x=x, m=m, p=p, t=0.0), H_sep(x=x, m=m, p=p, t=0.0), rtol=1e-12)
        np.testing.assert_allclose(H_cong.dp(x=x, m=m, p=p, t=0.0), H_sep.dp(x=x, m=m, p=p, t=0.0), rtol=1e-12)
        np.testing.assert_allclose(H_cong.dm(x=x, m=m, p=p, t=0.0), H_sep.dm(x=x, m=m, p=p, t=0.0), rtol=1e-12)

    def test_analytic_dm_matches_finite_diff(self):
        """Analytic dm agrees with finite-difference fallback."""
        cc = QuadraticControlCost(control_cost=1.5)
        gamma = 0.8

        H_analytic = CongestionHamiltonian(
            control_cost=cc,
            congestion_factor=lambda m: 1.0 + gamma * m,
            congestion_factor_dm=lambda m: gamma,
        )
        H_fd = CongestionHamiltonian(
            control_cost=cc,
            congestion_factor=lambda m: 1.0 + gamma * m,
            congestion_factor_dm=None,  # Force finite-difference fallback
        )

        x = np.array([1.0, -0.5])
        m = 2.0
        p = np.array([0.7, -1.2])

        dm_analytic = H_analytic.dm(x=x, m=m, p=p, t=0.0)
        dm_fd = H_fd.dm(x=x, m=m, p=p, t=0.0)
        np.testing.assert_allclose(dm_analytic, dm_fd, rtol=1e-4)

    def test_optimal_control(self, congestion_1d):
        """Optimal control is -sign * dp."""
        x = np.array([0.5])
        m = 1.0
        p = np.array([3.0])
        alpha = congestion_1d.optimal_control(x=x, m=m, p=p, t=0.0)
        dp_val = congestion_1d.dp(x=x, m=m, p=p, t=0.0)
        # MINIMIZE sense: alpha = -dp
        np.testing.assert_allclose(alpha, -dp_val)


# ============================================================================
# Issue #898: New ControlCostBase interface tests
# ============================================================================


class TestControlCostEvaluate:
    """Tests for evaluate() — must return finite values for all inputs."""

    def test_quadratic_evaluate(self):
        cost = QuadraticControlCost(lambda_=2.0)
        p = np.array([1.0, 2.0, 3.0])
        result = cost.evaluate(p)
        # sum(p^2) / (2*lambda) = (1+4+9) / 4 = 3.5
        expected = 0.5 * np.sum(p**2) / 2.0
        np.testing.assert_allclose(result, expected)

    def test_l1_evaluate_below_threshold(self):
        cost = L1ControlCost(lambda_=0.5)
        p = np.array([0.3, -0.2])
        result = cost.evaluate(p)
        np.testing.assert_allclose(result, [0.0, 0.0])

    def test_l1_evaluate_above_threshold(self):
        """Reduced over the component axis, like QuadraticControlCost and like L1's own
        ``lagrangian`` (Issue #1653).

        A bare ``(d,)`` array is one point with ``d`` components -- the reading
        ``QuadraticControlCost`` has always used, since ``np.sum(p**2, axis=-1)`` collapses it.
        Batch input is ``(N, d)`` and reduces to ``(N,)``. This previously returned one value per
        component, which made ``SeparableHamiltonian`` emit an ``(N, N)`` matrix at ``d=1``.
        """
        cost = L1ControlCost(lambda_=0.5)

        one_point = np.array([0.7, -0.8, 1.5])
        assert cost.evaluate(one_point) == pytest.approx(np.sum(np.maximum(np.abs(one_point) - 0.5, 0.0)))

        batch = np.array([[0.7, -0.8], [1.5, 0.1]])
        result = cost.evaluate(batch)
        assert result.shape == (2,)
        np.testing.assert_allclose(result, np.sum(np.maximum(np.abs(batch) - 0.5, 0.0), axis=-1))

    def test_l1_evaluate_always_finite(self):
        cost = L1ControlCost(lambda_=1.0)
        p = np.array([0.0, 0.5, 1.0, 5.0, 100.0])
        result = cost.evaluate(p)
        assert np.all(np.isfinite(result))

    def test_bounded_evaluate_unsaturated(self):
        cost = BoundedControlCost(lambda_=1.0, max_control=2.0)
        p = np.array([1.0])  # |p| < lambda * alpha_max = 2
        result = cost.evaluate(p)
        np.testing.assert_allclose(result, [0.5])

    def test_bounded_evaluate_saturated(self):
        cost = BoundedControlCost(lambda_=1.0, max_control=2.0)
        p = np.array([5.0])  # |p| > lambda * alpha_max = 2
        result = cost.evaluate(p)
        expected = 2.0 * 5.0 - 0.5 * 1.0 * 4.0  # a_max*|p| - lam*a_max^2/2
        np.testing.assert_allclose(result, [expected])


class TestControlCostDp:
    """Tests for dp() — gradient / subdifferential."""

    def test_quadratic_dp(self):
        cost = QuadraticControlCost(lambda_=2.0)
        p = np.array([1.0, 2.0])
        np.testing.assert_allclose(cost.dp(p), [0.5, 1.0])

    def test_l1_dp_below_threshold(self):
        cost = L1ControlCost(lambda_=0.5)
        p = np.array([0.3, -0.2])
        np.testing.assert_allclose(cost.dp(p), [0.0, 0.0])

    def test_l1_dp_above_threshold(self):
        cost = L1ControlCost(lambda_=0.5)
        p = np.array([0.7, -0.8])
        np.testing.assert_allclose(cost.dp(p), [1.0, -1.0])

    def test_bounded_dp_unsaturated(self):
        cost = BoundedControlCost(lambda_=1.0, max_control=2.0)
        p = np.array([1.0])
        np.testing.assert_allclose(cost.dp(p), [1.0])

    def test_bounded_dp_saturated(self):
        cost = BoundedControlCost(lambda_=1.0, max_control=2.0)
        p = np.array([5.0, -5.0])
        np.testing.assert_allclose(cost.dp(p), [2.0, -2.0])


class TestControlCostProximal:
    """Tests for proximal() — prox of Lagrangian for ADMM."""

    def test_quadratic_proximal(self):
        cost = QuadraticControlCost(lambda_=2.0)
        z = np.array([3.0])
        result = cost.proximal(1.0, z)
        np.testing.assert_allclose(result, [1.0])  # 3 / (1 + 2)

    def test_l1_proximal_soft_threshold(self):
        cost = L1ControlCost(lambda_=0.5)
        z = np.array([1.0, 0.2, -0.8])
        result = cost.proximal(1.0, z)
        # soft threshold: sign(z) * max(|z| - tau*lambda, 0), clipped to [-1, 1]
        expected = np.sign(z) * np.maximum(np.abs(z) - 0.5, 0.0)
        expected = np.clip(expected, -1.0, 1.0)
        np.testing.assert_allclose(result, expected)

    def test_bounded_proximal(self):
        cost = BoundedControlCost(lambda_=1.0, max_control=2.0)
        z = np.array([1.0, 5.0])
        result = cost.proximal(0.5, z)
        # z / (1 + tau*lam), clipped to [-2, 2]
        expected = np.clip(z / 1.5, -2.0, 2.0)
        np.testing.assert_allclose(result, expected)


class TestControlCostRegularize:
    """Tests for regularize() — Moreau-Yosida smoothing."""

    def test_quadratic_regularize_returns_self(self):
        cost = QuadraticControlCost(lambda_=1.0)
        result = cost.regularize(0.1)
        assert result is cost  # already smooth

    def test_l1_regularize_returns_smooth(self):
        cost = L1ControlCost(lambda_=0.5)
        smooth = cost.regularize(0.1)
        assert smooth.is_smooth()
        assert smooth is not cost

    def test_l1_regularize_evaluate_is_smooth(self):
        """Regularized L1 should have smooth evaluate near the kink."""
        cost = L1ControlCost(lambda_=0.5)
        smooth = cost.regularize(0.1)
        # At p = 0.5 (the kink), evaluate should be smooth
        p_near = np.array([0.45, 0.5, 0.55])
        vals = smooth.evaluate(p_near)
        assert np.all(np.isfinite(vals))
        # Gradient should be continuous (no jump)
        grads = smooth.dp(p_near)
        assert np.all(np.isfinite(grads))

    def test_l1_regularize_dp_lipschitz(self):
        """Regularized dp should be Lipschitz (no discontinuity)."""
        cost = L1ControlCost(lambda_=0.5)
        smooth = cost.regularize(0.1)
        p = np.linspace(0.0, 1.0, 100)
        grads = np.array([smooth.dp(np.array([pi]))[0] for pi in p])
        # Check Lipschitz: |grad[i+1] - grad[i]| <= C * dp
        diffs = np.abs(np.diff(grads))
        dp = p[1] - p[0]
        lip_const = np.max(diffs / dp)
        assert lip_const < 1.0 / 0.1 + 1.0  # Lipschitz const <= 1/epsilon

    def test_continuation_re_regularize(self):
        """regularize().regularize() should use original base cost."""
        cost = L1ControlCost(lambda_=0.5)
        smooth1 = cost.regularize(0.1)
        smooth2 = smooth1.regularize(0.01)
        assert smooth2.epsilon == 0.01
        assert smooth2.base is cost  # base is the ORIGINAL L1, not the first smoothed

    def test_bounded_regularize(self):
        cost = BoundedControlCost(lambda_=1.0, max_control=2.0)
        smooth = cost.regularize(0.1)
        assert smooth.is_smooth()


class TestMoreauYosidaPenaltyAggregation:
    """The Moreau penalty must be counted once, not once per component.

    H_eps(p) = H(prox(p)) + |p - prox(p)|^2 / (2*eps) is a functional of the whole
    momentum vector. Base control costs disagree on whether evaluate() returns one
    value per component (L1, bounded) or a total already summed over axis=-1
    (quadratic), so adding a summed penalty to a per-component base term multiplied
    the penalty by the dimension: exact at d=1, wrong for every d>1. Every other
    test in this class is 1-D, where the defect is invisible.
    """

    EPSILON = 0.1

    @staticmethod
    def _bases():
        return {
            "l1": L1ControlCost(lambda_=0.5),
            "bounded": BoundedControlCost(lambda_=1.0, max_control=1.0),
        }

    @pytest.mark.parametrize("dimension", [1, 2, 3])
    # 0.2 sits inside the prox region (zero penalty), the rest span the
    # soft-threshold and saturated branches where the penalty is nonzero.
    @pytest.mark.parametrize("p_magnitude", [0.2, 0.52, 0.8, 2.0])
    @pytest.mark.parametrize("base_id", ["l1", "bounded"])
    def test_envelope_equals_base_total_plus_one_penalty(self, base_id, p_magnitude, dimension):
        base = self._bases()[base_id]
        smooth = base.regularize(self.EPSILON)
        p = np.full(dimension, p_magnitude)
        q = smooth._prox_h(p)

        expected = np.sum(base.evaluate(q)) + np.sum((p - q) ** 2) / (2 * self.EPSILON)
        assert float(np.sum(smooth.evaluate(p))) == pytest.approx(expected, rel=0.0, abs=1e-15)

    @pytest.mark.parametrize("p_magnitude", [0.52, 0.8, 2.0])
    @pytest.mark.parametrize("base_id", ["l1", "bounded"])
    def test_envelope_is_additive_over_components(self, base_id, p_magnitude):
        """A constant momentum vector must cost exactly d times the 1-D value.

        Reference-free: H_eps is separable here, so H_eps(full(d, v)) = d*H_eps([v])
        with no appeal to prox. A penalty counted per-component gives d^2 instead of
        d, so this separates the two aggregations without recomputing either.
        """
        smooth = self._bases()[base_id].regularize(self.EPSILON)
        one_d = float(np.sum(smooth.evaluate(np.full(1, p_magnitude))))

        for dimension in (2, 3, 5):
            got = float(np.sum(smooth.evaluate(np.full(dimension, p_magnitude))))
            assert got == pytest.approx(dimension * one_d, rel=1e-14)

    @pytest.mark.parametrize("base_id", ["l1", "bounded"])
    def test_batch_evaluate_returns_one_value_per_point(self, base_id):
        """Batch input (N, d) must reduce over components, as the callers assume.

        SeparableHamiltonian.__call__ sums evaluate()'s result only for
        single-point input; for batch it adds V and f(m) of shape (N,) directly.
        """
        base = self._bases()[base_id]
        smooth = base.regularize(self.EPSILON)
        p_batch = np.array([[0.8, 0.8], [1.2, 0.3]])
        q_batch = smooth._prox_h(p_batch)

        values = smooth.evaluate(p_batch)
        # Issue #1653: every base cost now returns a total, so the base term is used as it
        # comes. Summing it again here would collapse the batch axis.
        expected = base.evaluate(q_batch) + np.sum((p_batch - q_batch) ** 2, axis=-1) / (2 * self.EPSILON)
        assert values.shape == (2,)
        np.testing.assert_allclose(values, expected, rtol=0.0, atol=1e-15)


class TestControlCostLambda:
    """Tests for lambda_ attribute and deprecation."""

    def test_lambda_via_keyword(self):
        cost = QuadraticControlCost(lambda_=3.0)
        assert cost.lambda_ == 3.0

    def test_lambda_via_positional(self):
        """Legacy: positional control_cost still works."""
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            cost = QuadraticControlCost(control_cost=3.0)
            assert cost.lambda_ == 3.0

    def test_cannot_specify_both(self):
        with pytest.raises(ValueError, match="Cannot specify both"):
            QuadraticControlCost(control_cost=1.0, lambda_=2.0)


class TestSeparableHamiltonianDp:
    """Test that SeparableHamiltonian.dp() delegates correctly (no isinstance)."""

    def test_dp_with_quadratic(self):
        H = SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=2.0))
        x, m, p = np.array([0.5]), 0.3, np.array([1.0])
        np.testing.assert_allclose(H.dp(x=x, m=m, p=p, t=0.0), [0.5])

    def test_dp_with_l1(self):
        H = SeparableHamiltonian(control_cost=L1ControlCost(lambda_=0.5))
        x, m = np.array([0.5]), 0.3
        # Below threshold
        np.testing.assert_allclose(H.dp(x=x, m=m, p=np.array([0.3]), t=0.0), [0.0])
        # Above threshold
        np.testing.assert_allclose(H.dp(x=x, m=m, p=np.array([0.7]), t=0.0), [1.0])

    def test_dp_with_bounded(self):
        H = SeparableHamiltonian(control_cost=BoundedControlCost(lambda_=1.0, max_control=2.0))
        x, m = np.array([0.5]), 0.3
        # Unsaturated
        np.testing.assert_allclose(H.dp(x=x, m=m, p=np.array([1.0]), t=0.0), [1.0])
        # Saturated
        np.testing.assert_allclose(H.dp(x=x, m=m, p=np.array([5.0]), t=0.0), [2.0])


class TestHamiltonianBaseRegularize:
    """Test HamiltonianBase.regularize() behavior."""

    def test_smooth_hamiltonian_returns_self(self):
        H = SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0))
        assert H.regularize(0.1) is H

    def test_nonsmooth_separable_regularize(self):
        H = SeparableHamiltonian(
            control_cost=L1ControlCost(lambda_=0.5),
            coupling=lambda m: -(m**2),
            coupling_dm=lambda m: -2 * m,
        )
        Hs = H.regularize(0.1)
        assert isinstance(Hs, SeparableHamiltonian)
        assert Hs.is_smooth()
        # Coupling preserved
        assert Hs._coupling is H._coupling
        assert Hs._coupling_dm is H._coupling_dm

    def test_nonsmooth_congestion_regularize(self):
        H = CongestionHamiltonian(
            control_cost=L1ControlCost(lambda_=0.5),
            congestion_factor=lambda m: 1.0 + m,
            congestion_factor_dm=lambda m: 1.0,
        )
        Hs = H.regularize(0.1)
        assert isinstance(Hs, CongestionHamiltonian)
        assert Hs.is_smooth()

    def test_dual_hamiltonian_regularize_raises(self):
        """DualHamiltonian has no control_cost — regularize raises."""

        H = SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0))
        L = H.legendre_transform()
        H_dual = L.legendre_transform()
        # DualHamiltonian is smooth (quadratic base) so returns self
        assert H_dual.regularize(0.1) is H_dual


# ============================================================================
# Issue #904: LagrangianBase redesign
# ============================================================================


class TestSeparableLagrangian:
    """Tests for SeparableLagrangian with ControlCostBase."""

    def test_quadratic_evaluate(self):
        from mfgarchon.core.hamiltonian import SeparableLagrangian

        L = SeparableLagrangian(control_cost=QuadraticControlCost(lambda_=2.0))
        x, m = np.array([0.5]), 0.3
        # L(alpha=1) = lambda/2 * |alpha|^2 = 1.0
        np.testing.assert_allclose(L(x=x, alpha=np.array([1.0]), m=m, t=0.0), 1.0)

    def test_quadratic_optimal_control(self):
        from mfgarchon.core.hamiltonian import SeparableLagrangian

        L = SeparableLagrangian(control_cost=QuadraticControlCost(lambda_=2.0))
        x, m = np.array([0.5]), 0.3
        # alpha* = -p/lambda = -2/2 = -1
        np.testing.assert_allclose(L.optimal_control(x=x, m=m, p=np.array([2.0]), t=0.0), [-1.0])

    def test_quadratic_evaluate_hamiltonian(self):
        from mfgarchon.core.hamiltonian import SeparableLagrangian

        L = SeparableLagrangian(control_cost=QuadraticControlCost(lambda_=2.0))
        x, m = np.array([0.5]), 0.3
        # H(p=2) = |p|^2 / (2*lambda) = 4/4 = 1
        np.testing.assert_allclose(L.evaluate_hamiltonian(x=x, m=m, p=np.array([2.0]), t=0.0), 1.0)

    def test_quadratic_proximal(self):
        from mfgarchon.core.hamiltonian import SeparableLagrangian

        L = SeparableLagrangian(control_cost=QuadraticControlCost(lambda_=2.0))
        # prox_{tau*L}(z) = z / (1 + tau*lambda) = 3/3 = 1
        np.testing.assert_allclose(L.proximal(1.0, np.array([3.0])), [1.0])

    def test_l1_optimal_control(self):
        from mfgarchon.core.hamiltonian import SeparableLagrangian

        L = SeparableLagrangian(control_cost=L1ControlCost(lambda_=0.5))
        x, m = np.array([0.5]), 0.3
        # |p| = 0.7 > lambda = 0.5, so alpha* = -sign(p) = -1
        np.testing.assert_allclose(L.optimal_control(x=x, m=m, p=np.array([0.7]), t=0.0), [-1.0])

    def test_l1_evaluate_hamiltonian(self):
        from mfgarchon.core.hamiltonian import SeparableLagrangian

        L = SeparableLagrangian(control_cost=L1ControlCost(lambda_=0.5))
        x, m = np.array([0.5]), 0.3
        # H(p=0.7) = max(|0.7| - 0.5, 0) = 0.2
        np.testing.assert_allclose(L.evaluate_hamiltonian(x=x, m=m, p=np.array([0.7]), t=0.0), 0.2, atol=1e-10)

    def test_l1_control_bounds(self):
        from mfgarchon.core.hamiltonian import SeparableLagrangian

        L = SeparableLagrangian(control_cost=L1ControlCost(lambda_=0.5))
        assert L.control_bounds() == (-1.0, 1.0)

    def test_bounded_control_bounds(self):
        from mfgarchon.core.hamiltonian import SeparableLagrangian

        L = SeparableLagrangian(control_cost=BoundedControlCost(lambda_=1.0, max_control=2.0))
        assert L.control_bounds() == (-2.0, 2.0)

    def test_as_hamiltonian(self):
        from mfgarchon.core.hamiltonian import SeparableLagrangian

        L = SeparableLagrangian(
            control_cost=QuadraticControlCost(lambda_=2.0),
            coupling=lambda m: -(m**2),
        )
        H = L.as_hamiltonian()
        assert isinstance(H, SeparableHamiltonian)
        # Same control cost object
        assert H.control_cost is L.control_cost

    def test_optimal_control_matches_hamiltonian(self):
        """L.optimal_control and H.optimal_control should agree."""
        from mfgarchon.core.hamiltonian import SeparableLagrangian

        cc = L1ControlCost(lambda_=0.5)
        L = SeparableLagrangian(control_cost=cc)
        H = SeparableHamiltonian(control_cost=cc)

        x, m, p, t = np.array([0.5]), 0.3, np.array([0.7]), 0.0
        np.testing.assert_allclose(
            L.optimal_control(x=x, m=m, p=p, t=t),
            H.optimal_control(x=x, m=m, p=p, t=t),
        )


class TestLagrangianBaseNumerical:
    """Test LagrangianBase default numerical methods (non-separable case)."""

    def test_numerical_optimal_control(self):
        """Custom Lagrangian uses scipy fallback for optimal_control.

        Issue #1642 (capability B5) corrected the expected value here from +1 to -1.
        This test previously asserted the maximiser of ``p.alpha - L`` and called it alpha*:
        its stationarity condition ``p = dL/dalpha = alpha^3`` gives ``alpha = 1``, which is
        ``dH/dp`` for this even L, not the control. Under the pairing
        ``H = sup_alpha {-p.alpha - L}`` (#2375 ruling 5) the control is the maximiser of
        ``-p.alpha - L``: ``-p = alpha^3``, so ``alpha* = -1 = -dH/dp``.
        """
        from mfgarchon.core.hamiltonian import LagrangianBase

        class QuarticLagrangian(LagrangianBase):
            convex_in_alpha = True

            def __call__(self, t, x, alpha, m):
                return 0.25 * np.sum(alpha**4)

        L = QuarticLagrangian()
        x, m, p = np.array([0.0]), 0.0, np.array([1.0])
        # alpha* maximises -p.alpha - L: -p = alpha^3 -> alpha* = -1 = -dH/dp.
        np.testing.assert_allclose(L.optimal_control(x=x, m=m, p=p, t=0.0), [-1.0], atol=0.05)
        # The Hamiltonian value: H = -p.alpha* - L(alpha*) = 1 - 0.25 = 0.75.
        np.testing.assert_allclose(L.evaluate_hamiltonian(x=x, m=m, p=p, t=0.0), 0.75, atol=0.05)

    def test_numerical_proximal(self):
        """Custom Lagrangian uses scipy fallback for proximal."""
        from mfgarchon.core.hamiltonian import LagrangianBase

        class QuadLagrangian(LagrangianBase):
            convex_in_alpha = True

            def __call__(self, t, x, alpha, m):
                return 0.5 * np.sum(alpha**2)

        L = QuadLagrangian()
        # prox_{tau*L}(z) = z/(1+tau) for L=|a|^2/2
        result = L.proximal(1.0, np.array([3.0]))
        np.testing.assert_allclose(result, [1.5], atol=0.05)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_a_family_method_declared_x_before_t_is_refused_at_class_creation():
    """#2375 ruling 8 (#2378 phase 5): the family's order is (t, x, p, m) / (t, x, alpha, m).

    The library calls these methods by keyword, so an old-order subclass would still compute
    correctly from the library, and bind silently wrongly for anyone calling it positionally in the
    new order. So it is refused where it is written. The new order is accepted, and so is a method
    that takes no `t` at all; that one fails loudly at its first keyword call instead.
    """
    from mfgarchon.core.hamiltonian import DualLagrangian, HamiltonianBase, LagrangianBase

    with pytest.raises(TypeError, match=r"out of order"):

        class _OldH(HamiltonianBase):
            def __call__(self, x, m, p, t):
                return 0.0

    with pytest.raises(TypeError, match=r"out of order"):

        class _OldL(LagrangianBase):
            def __call__(self, x, alpha, m, t):
                return 0.0

    # The half-migration: t moved to the front and the rest left as it was.
    with pytest.raises(TypeError, match=r"out of order"):

        class _HalfH(HamiltonianBase):
            def __call__(self, t, x, m, p):
                return 0.0

    # An override of any public method a library family class defines, not a list of names.
    with pytest.raises(TypeError, match=r"out of order"):

        class _OldDAlpha(DualLagrangian):
            def d_alpha(self, x, alpha, m, t):
                return 0.0

    # A subclass's OWN helper is not checked: the library still calls a `potential` bound method
    # positionally as (x, t) until phase 5 part 2, so demanding (t, x) here would make the fix wrong.
    class _WithHelper(HamiltonianBase):
        def __call__(self, t, x, p, m):
            return 0.0

        def potential_at(self, x, t):
            return 0.0

    class _NewH(HamiltonianBase):
        dx_step = 0.01  # a non-callable attribute is not a method and is not checked

        def __call__(self, t, x, p, m):
            return float(np.sum(np.asarray(p) ** 2)) / 2

    assert _NewH()(t=0.0, x=np.zeros(1), p=np.array([2.0]), m=1.0) == 2.0


def test_every_library_family_method_takes_ruling_8s_order():
    """#2375 ruling 8 holds for every public method of every family class the library defines.

    The class-creation check covers overrides of the family API; this covers the library's own
    classes, including ones nested inside functions, which exist only when that function runs
    and so are invisible to anything that walks subclasses after import. The population is the
    package source, read statically, with the family found by inheritance from MFGOperatorBase.
    """
    import ast
    from pathlib import Path

    import mfgarchon
    from mfgarchon.core.hamiltonian import _out_of_ruling8_order

    package = Path(mfgarchon.__file__).parent
    classes = []
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_text())
        classes += [(path, node) for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    family = {"MFGOperatorBase"}
    grew = True
    while grew:
        grew = False
        for _, node in classes:
            bases = {getattr(b, "id", getattr(b, "attr", "")) for b in node.bases}
            if node.name not in family and bases & family:
                family.add(node.name)
                grew = True
    assert {"HamiltonianBase", "LagrangianBase", "DualLagrangian", "NetworkHamiltonian"} <= family, (
        f"the family was not found by inheritance: {sorted(family)}"
    )
    offenders = [
        f"{path.relative_to(package)}:{fn.lineno} {node.name}.{fn.name}"
        for path, node in classes
        if node.name in family
        for fn in node.body
        if isinstance(fn, ast.FunctionDef) and (fn.name == "__call__" or not fn.name.startswith("_"))
        if _out_of_ruling8_order([a.arg for a in fn.args.args + fn.args.kwonlyargs])
    ]
    assert not offenders, f"library family methods out of ruling 8's order: {offenders}"
