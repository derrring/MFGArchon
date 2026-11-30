"""
Unit tests for RegimeSwitchingIterator.

Tests the Markov-switching MFG iterator that solves K coupled HJB-FP
systems with inter-regime transition terms (#973).
"""

import pytest

import numpy as np

from mfgarchon.alg.numerical.coupling.regime_switching_iterator import (
    RegimeSwitchingIterator,
)
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.config.damping import DampingPolicy
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.mfg_problem import MFGProblem
from mfgarchon.core.regime_switching import RegimeSwitchingConfig
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.utils.solver_result import SolverResult


def _make_problem(
    coupling_strength: float = 1.0, sigma: float = 0.3, T: float = 0.5, Nt: int = 10, cls: type = MFGProblem, **kwargs
) -> MFGProblem:
    """Create a simple 1D MFG problem for one regime, as ``cls`` with ``kwargs``.

    ``T``/``Nt`` are constructor parameters because ``dt`` is a plain attribute computed
    once in ``__init__``: assigning ``problem.T`` afterwards leaves ``dt`` at its old value
    and the problem then reports a horizon its own time grid does not span. Measured:
    ``T=0.5, Nt=10`` gives ``dt=0.05``, and ``p.T = 1.0`` leaves ``dt=0.05``.
    """
    H = SeparableHamiltonian(
        control_cost=QuadraticControlCost(control_cost=1.0),
        coupling=lambda m: coupling_strength * m,
        coupling_dm=lambda m: coupling_strength,
    )
    components = MFGComponents(
        hamiltonian=H,
        u_terminal=lambda x: 0.0,
        m_initial=lambda x: 1.0,
    )
    return cls(
        geometry=TensorProductGrid(
            bounds=[(0.0, 1.0)], Nx_points=[31 + 1], boundary_conditions=no_flux_bc(dimension=1)
        ),
        T=T,
        Nt=Nt,
        volatility=sigma,
        components=components,
        **kwargs,
    )


class _AssignsTAfterItsBuild(MFGProblem):
    """Assigns ``T`` in its own ``__init__``, after ``super().__init__()`` has built the time grid from the ``T`` it
    was given, so ``dt`` does not follow: every route refuses it by name (#3018 stage 2, review 1's H1)."""

    def __init__(self, *, assigned_T: float, **kwargs):
        super().__init__(**kwargs)
        self.T = assigned_T


def _make_2regime_system():
    """Create a 2-regime system with transition matrix."""
    p1 = _make_problem(coupling_strength=1.0)
    p2 = _make_problem(coupling_strength=0.5)
    Q = np.array([[-0.1, 0.1], [0.2, -0.2]])
    config = RegimeSwitchingConfig(transition_matrix=Q)
    hjb1, hjb2 = HJBFDMSolver(p1), HJBFDMSolver(p2)
    fp1, fp2 = FPFDMSolver(p1), FPFDMSolver(p2)
    return [p1, p2], config, [hjb1, hjb2], [fp1, fp2]


class TestRegimeSwitchingInstantiation:
    """Test RegimeSwitchingIterator construction."""

    def test_basic_2regime(self):
        problems, config, hjbs, fps = _make_2regime_system()
        iterator = RegimeSwitchingIterator(
            problems=problems,
            regime_config=config,
            hjb_solvers=hjbs,
            fp_solvers=fps,
        )
        assert iterator._max_iter == 50
        assert iterator.damping == DampingPolicy.constant(0.5)

    def test_custom_parameters(self):
        problems, config, hjbs, fps = _make_2regime_system()
        iterator = RegimeSwitchingIterator(
            problems=problems,
            regime_config=config,
            hjb_solvers=hjbs,
            fp_solvers=fps,
            max_iterations=20,
            tolerance=1e-3,
            damping=DampingPolicy.constant(0.3),
        )
        assert iterator._max_iter == 20
        assert iterator._tol == 1e-3
        assert iterator.damping == DampingPolicy.constant(0.3)

    def test_mismatched_counts_raises(self):
        problems, config, hjbs, fps = _make_2regime_system()
        with pytest.raises(ValueError, match="Need 2 problems"):
            RegimeSwitchingIterator(
                problems=[problems[0]],
                regime_config=config,
                hjb_solvers=hjbs,
                fp_solvers=fps,
            )

    def test_mismatched_hjb_solvers_raises(self):
        problems, config, hjbs, fps = _make_2regime_system()
        with pytest.raises(ValueError, match="Need 2 HJB"):
            RegimeSwitchingIterator(
                problems=problems,
                regime_config=config,
                hjb_solvers=[hjbs[0]],
                fp_solvers=fps,
            )

    def test_mismatched_fp_solvers_raises(self):
        problems, config, hjbs, fps = _make_2regime_system()
        with pytest.raises(ValueError, match="Need 2 FP"):
            RegimeSwitchingIterator(
                problems=problems,
                regime_config=config,
                hjb_solvers=hjbs,
                fp_solvers=[fps[0]],
            )


class TestRegimeSwitchingSolve:
    """Test solve() method produces valid results."""

    def test_result_shapes(self):
        problems, config, hjbs, fps = _make_2regime_system()
        iterator = RegimeSwitchingIterator(
            problems=problems,
            regime_config=config,
            hjb_solvers=hjbs,
            fp_solvers=fps,
            max_iterations=3,
        )
        result = iterator.solve()
        assert len(result.U) == 2
        assert len(result.M) == 2
        Nt = problems[0].Nt
        Nx = problems[0].geometry.get_grid_shape()[0]
        assert result.U[0].shape == (Nt + 1, Nx)
        assert result.U[1].shape == (Nt + 1, Nx)
        # u_terminal is `lambda x: 0.0` in _make_problem, so EVERY regime must carry it exactly.
        # Measured max|U[-1]| = 0.0 for both. A terminal condition applied to regime 0 only keeps
        # both shapes intact, which is all the asserts above can see.
        for k in range(2):
            np.testing.assert_array_equal(result.U[k][-1, :], 0.0)

    def test_solutions_are_finite(self):
        """Every field must be spatially CONSTANT on this fixture, which subsumes finiteness.

        ``_make_problem`` gives a uniform ``m_initial = 1.0``, no potential and a no-flux BC, so
        nothing in the problem breaks translation invariance in x. A BC leak, an asymmetric
        stencil or a spurious drift all break it, while finiteness alone is nearly unfalsifiable
        here. NaN or inf fails the comparison too, so the old check is not lost.
        """
        problems, config, _, fps = _make_2regime_system()
        # The default Newton tolerance 1e-6 leaves the flat solve 1e-7 off uniform since #2308: the residual
        # lands just under tolerance where it used to sit just over. Explicit here, so the bounds below measure
        # the scheme rather than where Newton happened to stop.
        hjbs = [HJBFDMSolver(problem, newton_tolerance=1e-8) for problem in problems]
        iterator = RegimeSwitchingIterator(
            problems=problems,
            regime_config=config,
            hjb_solvers=hjbs,
            fp_solvers=fps,
            max_iterations=5,
        )
        result = iterator.solve()
        # Measured spreads (regime 0 / regime 1) with newton_tolerance=1e-8: U 1.20e-12 / 2.50e-13,
        # M 1.54e-11 / 2.98e-12 -- roughly 800x and 650x below the thresholds, and any real asymmetry is
        # O(1e-3) or larger.
        for k in range(2):
            V = np.asarray(result.U[k], dtype=float)
            M = np.asarray(result.M[k], dtype=float)
            assert np.abs(V - V.mean(axis=1, keepdims=True)).max() < 1e-9, f"values not uniform in regime {k}"
            assert np.abs(M - M.mean(axis=1, keepdims=True)).max() < 1e-8, f"densities not uniform in regime {k}"

    def test_error_history_recorded(self):
        problems, config, hjbs, fps = _make_2regime_system()
        iterator = RegimeSwitchingIterator(
            problems=problems,
            regime_config=config,
            hjb_solvers=hjbs,
            fp_solvers=fps,
            max_iterations=5,
        )
        result = iterator.solve()
        assert len(result.error_history_U) > 0
        assert len(result.error_history_U) <= 5

    def test_iterations_reported(self):
        problems, config, hjbs, fps = _make_2regime_system()
        iterator = RegimeSwitchingIterator(
            problems=problems,
            regime_config=config,
            hjb_solvers=hjbs,
            fp_solvers=fps,
            max_iterations=3,
        )
        result = iterator.solve()
        assert result.iterations > 0
        assert result.iterations <= 3


class TestRegimeSwitchingUpdateSchemes:
    """Test Jacobi vs Gauss-Seidel update schemes."""

    def test_gauss_seidel_default(self):
        problems, config, hjbs, fps = _make_2regime_system()
        iterator = RegimeSwitchingIterator(
            problems=problems,
            regime_config=config,
            hjb_solvers=hjbs,
            fp_solvers=fps,
        )
        assert iterator._update_scheme == "gauss_seidel"

    def test_jacobi_scheme(self):
        problems, config, hjbs, fps = _make_2regime_system()
        iterator = RegimeSwitchingIterator(
            problems=problems,
            regime_config=config,
            hjb_solvers=hjbs,
            fp_solvers=fps,
            update_scheme="jacobi",
            max_iterations=8,
        )
        result = iterator.solve()
        assert isinstance(result, SolverResult)
        assert result.components == 2

        # Hold the jacobi branch to the same external oracle the gauss_seidel branch has: the
        # regime masses must obey M(t) = M(0) @ expm(Qt). Measured on this fixture at 8 sweeps, both
        # fields damped from the first (#2997): 4.79e-04 for jacobi, 4.79e-04 for gauss_seidel -- the
        # same threshold transfers, with 10x margin.
        from scipy.linalg import expm

        dx = problems[0].geometry.get_grid_spacing()[0]
        masses = np.array([np.asarray(d, dtype=float).sum(axis=1) * dx for d in result.M])
        t_grid = np.arange(problems[0].Nt + 1) * problems[0].dt
        exact = np.array([masses[:, 0] @ expm(config.transition_matrix * t) for t in t_grid]).T
        rel = np.abs(masses - exact).max() / np.abs(exact).max()
        assert rel < 5e-3, f"jacobi regime masses deviate {rel:.3e} from M(0) @ expm(Qt)"


class TestRegimeSwitchingGetResults:
    """Test get_results() interface."""

    def test_get_results_after_solve(self):
        problems, config, hjbs, fps = _make_2regime_system()
        iterator = RegimeSwitchingIterator(
            problems=problems,
            regime_config=config,
            hjb_solvers=hjbs,
            fp_solvers=fps,
            max_iterations=3,
        )
        result = iterator.solve()
        U, M = iterator.get_results()
        # Every regime's, on the result's component axis (#2997): it was regime 0's alone before.
        assert U.shape == M.shape == (2, problems[0].Nt + 1, *problems[0].geometry.get_grid_shape())
        assert U is result.U
        assert M is result.M

    def test_get_results_before_solve_raises(self):
        problems, config, hjbs, fps = _make_2regime_system()
        iterator = RegimeSwitchingIterator(
            problems=problems,
            regime_config=config,
            hjb_solvers=hjbs,
            fp_solvers=fps,
        )
        with pytest.raises(RuntimeError, match="No solution computed"):
            iterator.get_results()


class TestRegimeSwitchingCrossTermSign:
    """Inter-regime coupling sign (#1251, 2026-06-10 audit).

    The DPP chain term ``sum_j Q[k,j](v^k - v^j)`` sits on the HJB LHS, and the HJB
    solver subtracts the source (``Phi_U -= source_term``), so the source must equal
    ``-cross``. A ``+cross`` source flips the inter-regime value coupling.

    The FP side carries the same signs -- inflow adds, outflow removes -- but since
    Issue #1681 they arrive on two different channels: the inflow through ``source_term``,
    the outflow through the integrating factor, because a lagged sink defeats the scheme's
    positivity. What has to stay pinned is the sign of each, not which channel it used.
    """

    def _iterator(self):
        problems, config, hjbs, fps = _make_2regime_system()
        return (
            RegimeSwitchingIterator(problems=problems, regime_config=config, hjb_solvers=hjbs, fp_solvers=fps),
            problems,
            config.transition_matrix,
        )

    def test_hjb_source_is_negative_cross_term(self):
        iterator, problems, Q = self._iterator()
        Nt, N = problems[0].Nt, 5
        x = np.linspace(0.0, 1.0, N)
        v0, v1 = 2.0, 1.0
        Us_full = [v0 * np.ones((Nt + 1, N)), v1 * np.ones((Nt + 1, N))]

        src0 = iterator._make_hjb_source(0, 2, Q, Us_full, [None, None])
        np.testing.assert_allclose(src0(0.0, x), -Q[0, 1] * (v0 - v1) * np.ones(N))

        src1 = iterator._make_hjb_source(1, 2, Q, Us_full, [None, None])
        np.testing.assert_allclose(src1(0.0, x), -Q[1, 0] * (v1 - v0) * np.ones(N))

    def test_fp_inflow_enters_the_source_with_a_positive_sign(self):
        iterator, problems, Q = self._iterator()
        Nt, N = problems[0].Nt, 5
        x = np.linspace(0.0, 1.0, N)
        m0, m1 = 0.7, 0.3
        Ms = [m0 * np.ones((Nt + 1, N)), m1 * np.ones((Nt + 1, N))]

        src0 = iterator._make_fp_source(0, 2, Q, Ms)
        # At t=0 the integrating factor is 1, so the source is the bare inflow.
        np.testing.assert_allclose(src0(0.0, x), Q[1, 0] * m1 * np.ones(N))
        assert (src0(0.0, x) > 0).all(), "inflow must be non-negative; the scheme's positivity rests on it"

    def test_inflow_is_pre_scaled_by_the_integrating_factor_at_every_t(self):
        """Both halves of the substitution, pinned as an identity rather than an error bound.

        ``m^k = exp(-q_k t) n^k`` only reproduces the intended equation if the source carries
        ``exp(+q_k t)``. Dropping that scaling while keeping the recovery factor damps the
        INFLOW instead of the outflow -- silently wrong physics, and the whole unit suite
        passed under it. The closed-form test could not see it because at t=0 the factor is 1
        and this class had checked nowhere else. So assert the factor directly, at t>0.
        """
        iterator, problems, Q = self._iterator()
        Nt, N = problems[0].Nt, 5
        x = np.linspace(0.0, 1.0, N)
        m0, m1 = 0.7, 0.3
        Ms = [m0 * np.ones((Nt + 1, N)), m1 * np.ones((Nt + 1, N))]

        q_0 = iterator._outflow_rate(0, 2, Q)
        src0 = iterator._make_fp_source(0, 2, Q, Ms)
        for t in (problems[0].dt, 3 * problems[0].dt, problems[0].T):
            np.testing.assert_allclose(
                src0(t, x),
                np.exp(q_0 * t) * Q[1, 0] * m1 * np.ones(N),
                err_msg=f"source at t={t} is not exp(+q_k t)-scaled; the substitution is half-applied",
            )
        # And the two halves must cancel: source * recovery == the un-substituted inflow.
        t_grid = np.arange(Nt + 1) * problems[0].dt
        scaled = np.array([src0(t, x) for t in t_grid])
        np.testing.assert_allclose(
            iterator._undo_integrating_factor(0, q_0, scaled),
            Q[1, 0] * m1 * np.ones((Nt + 1, N)),
        )

    def test_fp_outflow_is_a_decay_with_the_rate_the_generator_names(self):
        """Same sign as before #1681 (mass leaves regime k), now on the factor channel."""
        iterator, problems, Q = self._iterator()
        q_0 = iterator._outflow_rate(0, 2, Q)
        assert q_0 == pytest.approx(Q[0, 1]), "outflow rate must be the off-diagonal row sum"
        assert q_0 > 0, "a positive q_k is what makes the factor exp(-q_k t) a sink"

        # A constant field must come back monotonically reduced, by exactly exp(-q_0 t).
        Nt, N = problems[0].Nt, 5
        N_k = np.ones((Nt + 1, N))
        recovered = iterator._undo_integrating_factor(0, q_0, N_k)
        t_grid = np.arange(Nt + 1) * problems[0].dt
        np.testing.assert_allclose(recovered, np.exp(-q_0 * t_grid)[:, None] * N_k)
        assert recovered[-1].max() < recovered[0].min(), "outflow sign flipped: regime k gained mass"

    def test_source_and_factor_reconstruct_the_original_right_hand_side(self):
        """The split is a change of channel, not of equation.

        ``d/dt[exp(-q t) n] = exp(-q t) (n' - q n)``, so with ``n' = L n + exp(q t) * inflow``
        the recovered ``m`` solves ``m' = L m + inflow - q m`` -- the right-hand side this
        class pinned before #1681. Checked at t=0, where the factor is 1 and the two forms
        must agree term by term.
        """
        iterator, problems, Q = self._iterator()
        Nt, N = problems[0].Nt, 5
        x = np.linspace(0.0, 1.0, N)
        m0, m1 = 0.7, 0.3
        Ms = [m0 * np.ones((Nt + 1, N)), m1 * np.ones((Nt + 1, N))]

        inflow = iterator._make_fp_source(0, 2, Q, Ms)(0.0, x)
        outflow = iterator._outflow_rate(0, 2, Q) * m0 * np.ones(N)
        np.testing.assert_allclose(inflow - outflow, (Q[1, 0] * m1 - Q[0, 1] * m0) * np.ones(N))


class TestRegimeFPDriftConvention:
    """FP drift-convention routing (#1315, Refs #1043).

    After the v0.18.6 rename ``drift_field`` is the velocity ``alpha*``, not the value
    function. For a smooth separable ``H`` the FP solver must receive ``U`` via
    ``potential_field`` and derive ``alpha*`` itself; passing ``U`` as ``drift_field`` bypasses
    ``resolve_fp_drift_kwargs`` and converges to a wrong equilibrium (silent-wrong-physics).
    This pins the per-regime FP solve to route ``U`` via ``potential_field`` so the bypass
    cannot silently reopen.
    """

    def test_fp_receives_U_via_potential_field_not_drift(self):
        problems, config, hjbs, fps = _make_2regime_system()
        iterator = RegimeSwitchingIterator(
            problems=problems,
            regime_config=config,
            hjb_solvers=hjbs,
            fp_solvers=fps,
            max_iterations=1,
        )

        captured: list[tuple[int, list[str]]] = []
        for k, fp in enumerate(fps):
            original = fp.solve_fp_system

            def spy(*args, _original=original, _k=k, **kwargs):
                captured.append((_k, sorted(kwargs)))
                return _original(*args, **kwargs)

            fp.solve_fp_system = spy

        iterator.solve()

        assert captured, "FP solver was never called"
        for k, keys in captured:
            assert "potential_field" in keys, (
                f"regime {k}: value function not routed via potential_field (kwargs={keys}); "
                "#1315 drift-convention bypass reopened"
            )
            assert "drift_field" not in keys, (
                f"regime {k}: value function wrongly passed as drift_field (velocity alpha*); "
                "#1315 silent-wrong-equilibrium"
            )


class TestDiagonalOutflowIsNotALaggedSource:
    """Issue #1681: the diagonal transition term must not reach the FP solver as a source.

    ``d_t m^k - L^k[m^k] = sum_j Q[j,k] m^j - q_k m^k``. A positivity-preserving ``L^k``
    keeps ``m^k >= 0`` against a **non-negative** source; the second term is neither
    non-negative nor proportional to the density the current step actually has, and
    passing it lagged drove ``divergence_upwind`` to ``-1.0e-03`` on a plain LQ problem.
    The fix carries it in an integrating factor instead, so these tests pin the split,
    not the symptom.
    """

    def _solve(self, Nt=10, T=1.0, max_iterations=8):
        problems = [_make_problem(coupling_strength=c, sigma=0.1, T=T, Nt=Nt) for c in (1.0, 0.5)]
        Q = np.array([[-0.1, 0.1], [0.2, -0.2]])
        iterator = RegimeSwitchingIterator(
            problems=problems,
            regime_config=RegimeSwitchingConfig(transition_matrix=Q),
            hjb_solvers=[HJBFDMSolver(p) for p in problems],
            fp_solvers=[FPFDMSolver(p) for p in problems],
            max_iterations=max_iterations,
            tolerance=1e-4,
            damping=DampingPolicy.constant(0.5),
        )
        return problems, Q, iterator.solve()

    def test_every_regime_density_stays_non_negative(self):
        """The invariant the lagged sink broke. Reverting the split reddens this."""
        _problems, _Q, result = self._solve()
        for k, dens in enumerate(result.M):
            M = np.asarray(dens, dtype=float)
            assert np.isfinite(M).all(), f"regime {k}: non-finite density"
            assert M.min() >= 0.0, (
                f"regime {k}: density went to {M.min():.4e}. The diagonal outflow is back in "
                "the FP source term (Issue #1681); divergence_upwind cannot preserve "
                "positivity against a lagged negative source."
            )

    def test_regime_masses_track_the_markov_chain_closed_form(self):
        """External oracle: mass transfer obeys ``M(t) = M(0) expm(Qt)``, independent of x.

        Integrating the FP system over a no-flux domain kills the transport term, so the
        regime masses solve the Markov chain's own ODE. That is not a second discretisation
        of the same scheme -- it is the continuous law the scheme is supposed to reproduce,
        so this cannot go tautological the way a path-A-vs-path-B agreement test does.
        """
        from scipy.linalg import expm

        problems, Q, result = self._solve()
        dx = problems[0].geometry.get_grid_spacing()[0]
        masses = np.array([np.asarray(d, dtype=float).sum(axis=1) * dx for d in result.M])
        t_grid = np.arange(problems[0].Nt + 1) * problems[0].dt
        exact = np.array([masses[:, 0] @ expm(Q * t) for t in t_grid]).T

        rel = np.abs(masses - exact).max() / np.abs(exact).max()
        # 1.45e-03 measured at this fixture (Nt=10, 8 Picard iterations, both fields damped from the
        # first, #2997). The residual is the lagged INFLOW plus the piecewise-constant-in-time source,
        # and it does not clean up under dt-refinement alone at fixed iteration count -- recorded, not
        # hidden. At 3 iterations the damped first sweep still carries an eighth of the cold start's
        # mass, which is m(0)'s at every level: 9.54e-03.
        assert rel < 5e-3, f"regime masses deviate {rel:.3e} from M(0) @ expm(Qt)"

        # Direction is part of the claim: stationary pi = [2/3, 1/3] from equal initial
        # masses means regime 0 must GAIN and regime 1 must LOSE. A sign-flipped transfer
        # would keep the magnitude and fail here.
        assert masses[0, -1] > masses[0, 0], "regime 0 should gain mass (pi_0 = 2/3)"
        assert masses[1, -1] < masses[1, 0], "regime 1 should lose mass (pi_1 = 1/3)"

    def test_outflow_horizon_beyond_float64_accuracy_is_refused(self):
        """The integrating factor spans exp(q_k T); past the limit it must stop, not degrade.

        The horizon comes from the CONSTRUCTOR, not from assigning ``p.T`` afterwards: ``dt`` is
        computed once in ``__init__`` (#1797), so a post-hoc ``p.T = 100.0`` on a problem built at
        ``T=0.5`` leaves the real time grid spanning 0.5 and the trigger would be a fiction the
        guard happens to read off the stale attribute. An earlier version of this test did exactly
        that -- the same trap this class's closed-form fixture was repaired for.
        """
        problems = [_make_problem(coupling_strength=c, sigma=0.1, T=10.0, Nt=10) for c in (1.0, 0.5)]
        assert problems[0].Nt * problems[0].dt == pytest.approx(problems[0].T), "fixture horizon is inconsistent"
        Q = np.array([[-8.0, 8.0], [1.0, -1.0]])  # q_0 * T = 80 > 50
        with pytest.raises(ValueError, match=r"q_k\*Nt\*dt"):
            RegimeSwitchingIterator(
                problems=problems,
                regime_config=RegimeSwitchingConfig(transition_matrix=Q),
                hjb_solvers=[HJBFDMSolver(p) for p in problems],
                fp_solvers=[FPFDMSolver(p) for p in problems],
            )

    # Every route by which inhomogeneous data can reach the FP solve. The first version of
    # this pin covered only `geometry`, and review proved the other routes walked past the
    # guard and returned m(T,x) = 0.180967 / 0.163746 against an intended 0.2 -- exactly
    # g*exp(-q_k T) at two different rates. Since #2525 a BC the FP reads from the shared
    # problem / geometry is an exit (#2512, convention row 5): the FP absorbs. (On the
    # `problem_components` route the HJB does not read that BC at all when the geometry carries
    # one, #2530.) So the one route left carrying FP data is the solver's own kwarg -- which
    # also outranks geometry, so a guard reading geometry still misses it. Both channels a BC
    # carries data on are pinned there: a segment value, and the `default_bc` fall-through (#1686).
    @pytest.mark.parametrize("channel", ["segment_value", "default_bc_fallthrough"])
    def test_inhomogeneous_fp_boundary_data_is_refused(self, channel):
        """The factor is exact only for homogeneous BCs; inhomogeneous data must not solve."""
        from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions

        def fp_bc():
            if channel == "segment_value":
                # Segment-only: `dirichlet_bc(value=0.2)` would also put 0.2 on default_value, so a
                # guard blind to segments would still pass it.
                return BoundaryConditions(
                    dimension=1,
                    segments=[BCSegment(name="right", bc_type=BCType.DIRICHLET, value=0.2, boundary="x_max")],
                    default_bc=BCType.DIRICHLET,
                    default_value=0.0,
                    domain_bounds=[[0.0, 1.0]],
                )
            return BoundaryConditions(
                dimension=1,
                segments=[BCSegment(name="left0", bc_type=BCType.DIRICHLET, value=0.0, boundary="x_min")],
                default_bc=BCType.DIRICHLET,
                default_value=0.2,
                domain_bounds=[[0.0, 1.0]],
            )

        problems = [_make_problem(coupling_strength=c, sigma=0.1, T=1.0, Nt=10) for c in (1.0, 0.5)]
        Q = np.array([[-0.1, 0.1], [0.2, -0.2]])
        with pytest.raises(ValueError, match=r"not verifiably zero"):
            RegimeSwitchingIterator(
                problems=problems,
                regime_config=RegimeSwitchingConfig(transition_matrix=Q),
                hjb_solvers=[HJBFDMSolver(p) for p in problems],
                fp_solvers=[FPFDMSolver(p, boundary_conditions=fp_bc()) for p in problems],
            )

    @pytest.mark.parametrize("route", ["geometry", "problem_components", "default_bc_fallthrough"])
    def test_a_shared_dirichlet_is_an_exit_and_carries_no_fp_data(self, route):
        """The routes that used to carry FP data: each is the shared BC, which the FP reads as
        absorbing, so the factor is exact and the iterator constructs (#2525). The FP solver's own
        BC is what is checked, so this also pins that the guard sees the translated object."""
        from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, dirichlet_bc
        from mfgarchon.geometry.boundary.bc_utils import describe_inhomogeneous_bc_data

        problems = [_make_problem(coupling_strength=c, sigma=0.1, T=1.0, Nt=10) for c in (1.0, 0.5)]
        for p in problems:
            if route == "geometry":
                p.geometry.boundary_conditions = dirichlet_bc(value=0.2, dimension=1)
            elif route == "problem_components":
                # A components BC is a second declaration of the grid's, and must agree with it (#2530): one BC on both.
                # A components BC that differs from the grid's is refused by name, pinned in test_one_bc_owner_2530.py.
                shared = dirichlet_bc(value=0.2, dimension=1)
                p.geometry.boundary_conditions = shared
                p.components.boundary_conditions = shared
            else:
                p.geometry.boundary_conditions = BoundaryConditions(
                    dimension=1,
                    segments=[BCSegment(name="left0", bc_type=BCType.DIRICHLET, value=0.0, boundary="x_min")],
                    default_bc=BCType.DIRICHLET,
                    default_value=0.2,
                    domain_bounds=[[0.0, 1.0]],
                )
        fps = [FPFDMSolver(p) for p in problems]
        assert all(describe_inhomogeneous_bc_data(fp.boundary_conditions, bc_types=None) == [] for fp in fps)
        RegimeSwitchingIterator(
            problems=problems,
            regime_config=RegimeSwitchingConfig(transition_matrix=np.array([[-0.1, 0.1], [0.2, -0.2]])),
            hjb_solvers=[HJBFDMSolver(p) for p in problems],
            fp_solvers=fps,
        )

    def test_homogeneous_boundary_data_still_constructs(self):
        """Negative control: the guard must not refuse the configurations that are exact.

        Without this, a guard that raised unconditionally would pass the test above and look
        correct -- the failure mode that keeps recurring in this repo's own tooling.
        """
        from mfgarchon.geometry.boundary import dirichlet_bc, no_flux_bc

        Q = np.array([[-0.1, 0.1], [0.2, -0.2]])
        for label, bc in (
            ("no_flux", no_flux_bc),
            ("zero dirichlet", lambda dimension: dirichlet_bc(value=0.0, dimension=dimension)),
        ):
            problems = [_make_problem(coupling_strength=c, sigma=0.1, T=1.0, Nt=10) for c in (1.0, 0.5)]
            for p in problems:
                p.geometry.boundary_conditions = bc(dimension=1)
            (
                RegimeSwitchingIterator(
                    problems=problems,
                    regime_config=RegimeSwitchingConfig(transition_matrix=Q),
                    hjb_solvers=[HJBFDMSolver(p) for p in problems],
                    fp_solvers=[FPFDMSolver(p) for p in problems],
                ),
                f"{label} must construct",
            )


class TestGuardsAreRecheckedAtSolveTime:
    """#1802 round-3: the transform runs in solve(), so the guards must too.

    Construction-time-only guards were reachable two ways, both returning
    ``g*exp(-q_k t)`` at the boundary instead of ``g`` -- 0.180967 and 0.163746 against an
    intended 0.2, where main returns 0.200000. Round 1 and 2 found object-and-channel
    escapes; these are temporal, and they survived both fixes.

    ``fp_semi_lagrangian_adjoint.py`` already declines to cache the geometry's BC for this
    reason, and #2475 records the same bypass for ``_validate_bc_support``.
    """

    def _system(self, Q):
        problems = [_make_problem(coupling_strength=c, sigma=0.1, T=1.0, Nt=10) for c in (1.0, 0.5)]
        fps = [FPFDMSolver(p) for p in problems]
        it = RegimeSwitchingIterator(
            problems=problems,
            regime_config=RegimeSwitchingConfig(transition_matrix=Q),
            hjb_solvers=[HJBFDMSolver(p) for p in problems],
            fp_solvers=fps,
            max_iterations=1,
            tolerance=1e-4,
            damping=DampingPolicy.constant(1.0),
        )
        return it, problems, fps

    def test_boundary_conditions_swapped_after_construction_are_refused(self):
        from mfgarchon.geometry.boundary import dirichlet_bc

        it, _problems, fps = self._system(np.array([[-0.1, 0.1], [0.2, -0.2]]))
        for fp in fps:  # construction passed on clean no-flux; now dirty it
            fp.boundary_conditions = dirichlet_bc(value=0.2, dimension=1)
        with pytest.raises(ValueError, match=r"not verifiably zero"):
            it.solve()

    def test_transition_matrix_filled_in_place_after_construction_is_refused(self):
        """No attribute assignment anywhere -- the shape of a rate sweep reusing an iterator.

        ``validate()`` accepts Q = 0 (non-negative off-diagonals, zero row sums), and q_k = 0
        makes the boundary check skip every regime, so construction passes. The generator is a
        plain ndarray held by reference.
        """
        from mfgarchon.geometry.boundary import dirichlet_bc

        Q = np.zeros((2, 2))
        problems = [_make_problem(coupling_strength=c, sigma=0.1, T=1.0, Nt=10) for c in (1.0, 0.5)]
        it = RegimeSwitchingIterator(
            problems=problems,
            regime_config=RegimeSwitchingConfig(transition_matrix=Q),
            hjb_solvers=[HJBFDMSolver(p) for p in problems],
            # The FP's own BC: since #2525 a shared Dirichlet is an exit and carries no FP data.
            fp_solvers=[FPFDMSolver(p, boundary_conditions=dirichlet_bc(value=0.2, dimension=1)) for p in problems],
            max_iterations=1,
            tolerance=1e-4,
            damping=DampingPolicy.constant(1.0),
        )
        Q[:] = [[-0.1, 0.1], [0.2, -0.2]]  # in place: the iterator holds this same array
        with pytest.raises(ValueError, match=r"not verifiably zero"):
            it.solve()

    def test_horizon_guard_is_also_rechecked_when_Q_is_filled_in_place(self):
        """Built at q_k*T = 0, solved at 200 against a limit of 50."""
        Q = np.zeros((2, 2))
        problems = [_make_problem(coupling_strength=c, sigma=0.1, T=10.0, Nt=10) for c in (1.0, 0.5)]
        it = RegimeSwitchingIterator(
            problems=problems,
            regime_config=RegimeSwitchingConfig(transition_matrix=Q),
            hjb_solvers=[HJBFDMSolver(p) for p in problems],
            fp_solvers=[FPFDMSolver(p) for p in problems],
            max_iterations=1,
        )
        Q[:] = [[-8.0, 8.0], [1.0, -1.0]]
        with pytest.raises(ValueError, match=r"q_k\*Nt\*dt"):
            it.solve()

    def test_a_clean_system_still_solves(self):
        """Negative control: re-checking must not refuse what it accepted at construction."""
        it, _problems, _fps = self._system(np.array([[-0.1, 0.1], [0.2, -0.2]]))
        result = it.solve()
        assert len(result.M) == 2
        for d in result.M:
            assert np.asarray(d, dtype=float).min() >= 0.0


class TestHorizonGuardMeasuresTheGridNotTheAttribute:
    """The guard must read Nt*dt, the horizon the factor spans, not problem.T (#1797).

    Every other horizon fixture in this file has ``T == Nt*dt`` -- one of them asserts it --
    so reverting the guard to ``q_k * p.T`` left the whole suite green. These two cases are
    the only ones where the quantities disagree, which is the only place the change is
    observable.

    ``_undo_integrating_factor`` builds ``np.arange(Nt+1) * dt``, and the FP time-steppers
    top out at the same ``Nt*dt``. Since #3018's stage 2 no route is built on a problem whose ``T`` disagrees with its
    grid: ``T`` set after construction, or by a subclass after ``super().__init__()``, is refused by name. So the guard
    is pinned on the grid's horizon, and the stale ``T`` on its refusal.
    """

    def _problems(self, *, built_T, Nt, assigned_T):
        # dt does not follow; the time grid still spans built_T
        return [
            _make_problem(
                coupling_strength=c, sigma=0.1, T=built_T, Nt=Nt, cls=_AssignsTAfterItsBuild, assigned_T=assigned_T
            )
            for c in (1.0, 0.5)
        ]

    def _build(self, problems, Q):
        return RegimeSwitchingIterator(
            problems=problems,
            regime_config=RegimeSwitchingConfig(transition_matrix=Q),
            hjb_solvers=[HJBFDMSolver(p) for p in problems],
            fp_solvers=[FPFDMSolver(p) for p in problems],
            max_iterations=1,
        )

    def test_a_stale_T_is_refused_before_a_horizon_is_measured(self):
        """A subclass that sets T = 100 after building the grid from T = 10 is refused by name when the first route is
        built, before the guard measures a horizon; built with T = 10 and q_k = 1, the grid's 10 builds. Mutant: the
        record compared with what MFGProblem.__init__ consumed removed (the stale T then reaches the guard)."""
        problems = self._problems(built_T=10.0, Nt=10, assigned_T=100.0)
        assert problems[0].Nt * problems[0].dt == pytest.approx(10.0)
        assert pytest.approx(100.0) == problems[0].T, "the fixture must actually disagree"
        with pytest.raises(NotImplementedError, match=r"refuses T changed after MFGProblem\.__init__ returned"):
            self._build(problems, np.array([[-1.0, 1.0], [1.0, -1.0]]))  # q_k = 1.0
        self._build(self._plain_problems(T=10.0, Nt=10), np.array([[-1.0, 1.0], [1.0, -1.0]]))

    def test_the_real_grid_horizon_is_still_refused_past_the_limit(self):
        """q_k*Nt*dt = 80 > 50 on a grid built with T = 10 -- the guard must fire on the grid quantity."""
        problems = self._plain_problems(T=10.0, Nt=10)
        with pytest.raises(ValueError, match=r"q_k\*Nt\*dt"):
            self._build(problems, np.array([[-8.0, 8.0], [1.0, -1.0]]))

    def _plain_problems(self, *, T, Nt):
        return [_make_problem(coupling_strength=c, sigma=0.1, T=T, Nt=Nt) for c in (1.0, 0.5)]
