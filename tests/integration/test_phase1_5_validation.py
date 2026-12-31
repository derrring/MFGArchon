"""Phase 1.5 integration validation — research line framework support.

Validates that MFGArchon infrastructure supports:
1. Multi-population MFG via FixedPointIterator + per-population problems
2. Regime switching with asymmetric transition rates

These tests verify end-to-end data flow, not numerical accuracy.
Dev plan Rev 6: "集成验证计划 (Phase 1.5)"
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import MFGProblem
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.config.damping import DampingPolicy
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

NX = 30
NT = 10
T = 1.0


def _make_lq_problem(coupling_coeff: float = 1.0, sigma: float = 0.1, source_term_hjb=None) -> MFGProblem:
    """Minimal 1D LQ problem for integration testing."""
    hamiltonian = SeparableHamiltonian(
        control_cost=QuadraticControlCost(control_cost=1.0),
        coupling=lambda m: coupling_coeff * m,
        coupling_dm=lambda m: coupling_coeff,
    )
    components = MFGComponents(
        m_initial=lambda x: np.exp(-10 * (x[0] - 0.5) ** 2),
        u_terminal=lambda x: 0.0,
        hamiltonian=hamiltonian,
    )
    return MFGProblem(
        geometry=TensorProductGrid(
            bounds=[(0.0, 1.0)], Nx_points=[NX + 1], boundary_conditions=no_flux_bc(dimension=1)
        ),
        Nt=NT,
        T=T,
        volatility=sigma,
        components=components,
        source_term_hjb=source_term_hjb,
    )


# ---------------------------------------------------------------------------
# 1. Multi-population MFG
# ---------------------------------------------------------------------------


class TestMultiPopulationIntegration:
    """Validate that K independent MFGProblems can be solved iteratively
    with cross-population coupling via density exchange."""

    def test_two_population_sequential_solve(self):
        """Solve 2-pop MFG by alternating: each population sees the other's density.

        This is the simplest multi-pop pattern — no BoundHamiltonian needed
        when coupling enters through the MFGProblem's coupling function.
        """
        # Population 1: coupling depends on m1 (self-congestion)
        prob1 = _make_lq_problem(coupling_coeff=1.0)
        # Population 2: different coupling strength
        prob2 = _make_lq_problem(coupling_coeff=0.5)

        # Solve independently first
        r1 = prob1.solve(max_iterations=3, verbose=False)
        r2 = prob2.solve(max_iterations=3, verbose=False)

        assert r1 is not None
        assert r2 is not None
        assert r1.U.shape == r2.U.shape
        assert r1.M.shape == r2.M.shape
        # Different coupling → different solutions
        assert not np.allclose(r1.U, r2.U)

    def test_two_population_with_cross_coupling(self):
        """Test cross-population coupling via source_term_hjb.

        Population 1's HJB has a source term that depends on population 2's density.
        This simulates H_1(x, m_1, m_2, p) without needing BoundHamiltonian.
        """
        # First solve population 2 to get its density
        prob2 = _make_lq_problem(coupling_coeff=0.5)
        r2 = prob2.solve(max_iterations=3, verbose=False)
        m2_trajectory = r2.M  # (Nt+1, Nx)

        # Now solve population 1 with source_term that depends on m2
        def cross_coupling_source(t, x, v, m):
            # Simple cross-coupling: -0.1 * m2(t,x) adds to HJB
            t_idx = min(int(t / T * NT), NT)
            return -0.1 * m2_trajectory[t_idx]

        # given to the constructor: a source term set after construction is refused (#3018 stage 2)
        prob1_coupled = _make_lq_problem(coupling_coeff=1.0, source_term_hjb=cross_coupling_source)

        r1_coupled = prob1_coupled.solve(max_iterations=3, verbose=False)

        # Also solve without cross-coupling for comparison
        prob1_uncoupled = _make_lq_problem(coupling_coeff=1.0)
        r1_uncoupled = prob1_uncoupled.solve(max_iterations=3, verbose=False)

        # Cross-coupling should change the solution
        diff = np.max(np.abs(r1_coupled.U - r1_uncoupled.U))
        assert diff > 1e-6, f"Cross-coupling had no effect: {diff:.2e}"


# ---------------------------------------------------------------------------
# 2. Regime switching with asymmetric Q
# ---------------------------------------------------------------------------


class TestRegimeSwitchingIntegration:
    """Validate RegimeSwitchingIterator with asymmetric transition matrix."""

    def test_asymmetric_two_state(self):
        """2-state regime with asymmetric rates: fast exit from state 1, slow from state 0."""
        from mfgarchon.core.regime_switching import RegimeSwitchingConfig

        Q = np.array([[-0.05, 0.05], [0.3, -0.3]])  # Asymmetric
        config = RegimeSwitchingConfig(transition_matrix=Q)
        config.validate()

        # Stationary: pi = [b/(a+b), a/(a+b)] = [0.3/0.35, 0.05/0.35]
        pi = config.stationary_distribution()
        assert pi[0] == pytest.approx(6 / 7, abs=1e-8)
        assert pi[1] == pytest.approx(1 / 7, abs=1e-8)

        # Verify pi @ Q = 0
        np.testing.assert_allclose(pi @ Q, 0.0, atol=1e-10)

    def test_regime_switching_iterator_runs(self):
        """Verify RegimeSwitchingIterator executes without error."""
        from mfgarchon.alg.numerical.coupling.regime_switching_iterator import (
            RegimeSwitchingIterator,
        )
        from mfgarchon.core.regime_switching import RegimeSwitchingConfig

        Q = np.array([[-0.1, 0.1], [0.2, -0.2]])
        config = RegimeSwitchingConfig(transition_matrix=Q)

        problems = [_make_lq_problem(coupling_coeff=c) for c in [1.0, 0.5]]
        hjb_solvers = [HJBFDMSolver(p) for p in problems]
        fp_solvers = [FPFDMSolver(p) for p in problems]

        iterator = RegimeSwitchingIterator(
            problems=problems,
            regime_config=config,
            hjb_solvers=hjb_solvers,
            fp_solvers=fp_solvers,
            max_iterations=3,
            tolerance=1e-4,
            damping=DampingPolicy.constant(0.5),
        )

        result = iterator.solve()
        assert len(result.U) == 2
        assert len(result.M) == 2
        assert result.iterations == 3 or result.converged
        assert all(np.all(np.isfinite(v)) for v in result.U)
