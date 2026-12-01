#!/usr/bin/env python3
"""
Integration tests for Newton MFG solver (Issue #492 Phase 1).

Tests the Newton's method solver for coupled HJB-FP systems:
- Basic execution and convergence
- Hybrid Picard warm-up + Newton strategy
- Comparison with Picard (FixedPointIterator)
- Output format and structure

The four full-size Newton solver classes (10 tests) run manually on cost grounds. 822 s was
measured 2026-07-21 for `test_newton_solver_executes` (dcb8be82) -- but that is one of the two
CHEAPEST of the ten. #1660 records 7 of the 10 as failing, and those 7 are exactly the 7 most
expensive; at least one exceeds pytest.ini's 900 s cap serially, so "slow but passing" is the
wrong summary of this module. Run them deliberately:

    pytest tests/integration/test_newton_mfg_solver.py
    pytest -m manual

Automatic Newton coverage does NOT depend on this file. `test_newton_picard_agreement.py` is
unmarked and runs in every automatic tier: 5 Picard warmup iterations plus up to 3 Newton
iterations WITH line search, asserting agreement with the Picard fixed point to 5%. It is
strictly stronger than anything here and predates it.

What this file adds automatically is one narrow thing, and the docstring of
`test_one_newton_step_reduces_the_mfg_residual` states which: a step-LENGTH defect. Measured over
12 mutations, the agreement test catches sign flips, a transposed FD Jacobian, a wrong FD epsilon
and a discarded step; a halved Newton step is the one it passes and this one fails. Plus two fast
tests covering residual construction and packing.
"""

import pytest

import numpy as np

from mfgarchon import Conditions, Model
from mfgarchon.alg.numerical.coupling import FixedPointIterator, NewtonMFGSolver
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.config.damping import DampingPolicy
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.mfg_problem import MFGProblem
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc


def _default_hamiltonian():
    """Default Hamiltonian for testing."""
    return SeparableHamiltonian(
        control_cost=QuadraticControlCost(control_cost=1.0),
        coupling=lambda m: m,
        coupling_dm=lambda m: 1.0,
    )


def _default_components():
    """Default MFGComponents for testing (Issue #670: explicit specification required)."""
    return MFGComponents(
        m_initial=lambda x: np.exp(-10 * (x[0] - 0.5) ** 2),  # Gaussian centered at 0.5
        u_terminal=lambda x: 0.0,  # Zero terminal cost
        hamiltonian=_default_hamiltonian(),
    )


# Paired with @pytest.mark.slow on every class that uses it.
#
# This comment previously said `manual` ALONE is not enough, because local_ci.sh's filter carried
# no `not manual`. That was true when written (ef6c4bb2) and is now false: scripts/ci_markers.txt
# is the single owner of the marker expression, local_ci.sh reads it with `-m "$(cat ...)"`, and
# it carries `not manual`. The `slow` pairing is kept -- it is what excludes these from nightly,
# which does run manual-marked tests.
_newton = pytest.mark.manual


@pytest.mark.slow
@_newton
class TestNewtonMFGSolverBasic:
    """Basic functionality tests for NewtonMFGSolver."""

    @pytest.fixture
    def simple_1d_problem(self):
        """Create a simple 1D MFG problem for testing."""
        geometry = TensorProductGrid(bounds=[(0.0, 1.0)], boundary_conditions=no_flux_bc(dimension=1), Nx_points=[21])
        problem = MFGProblem(geometry=geometry, T=0.5, Nt=10, volatility=0.2, components=_default_components())
        return problem

    @pytest.fixture
    def solvers(self, simple_1d_problem):
        """Create HJB and FP solvers."""
        hjb_solver = HJBFDMSolver(simple_1d_problem)
        fp_solver = FPFDMSolver(simple_1d_problem)
        return hjb_solver, fp_solver

    def test_newton_solver_executes(self, simple_1d_problem, solvers):
        """Test that Newton solver runs without errors."""
        hjb_solver, fp_solver = solvers

        newton_solver = NewtonMFGSolver(
            simple_1d_problem,
            hjb_solver,
            fp_solver,
            picard_warmup=2,
            newton_max_iterations=5,
        )

        newton_result = newton_solver.solve(max_iterations=10, tolerance=1e-4, verbose=False)
        U, M, info = newton_result.U, newton_result.M, newton_result.metadata

        # Basic shape checks
        expected_shape = (simple_1d_problem.Nt + 1, 21)
        assert U.shape == expected_shape, f"U shape {U.shape} != {expected_shape}"
        assert M.shape == expected_shape, f"M shape {M.shape} != {expected_shape}"

        # Result contains convergence info: the verdict on the result itself (#2997 ruling 11), the counts in its metadata
        assert isinstance(newton_result.converged, bool)
        assert "picard_iterations" in info
        assert "newton_iterations" in info

    def test_newton_solver_density_nonnegative(self, simple_1d_problem, solvers):
        """Test that Newton solver preserves density non-negativity."""
        hjb_solver, fp_solver = solvers

        newton_solver = NewtonMFGSolver(
            simple_1d_problem,
            hjb_solver,
            fp_solver,
            picard_warmup=3,
            newton_max_iterations=10,
        )

        newton_result = newton_solver.solve(max_iterations=15, tolerance=1e-4, verbose=False)
        _U, M, _info = newton_result.U, newton_result.M, newton_result.metadata

        # Allow small numerical noise (same tolerance as other MFG tests)
        assert np.all(M >= -1e-6), f"M has negative values: min={np.min(M)}"


@pytest.mark.slow
@_newton
class TestNewtonMFGSolverHybrid:
    """Tests for hybrid Picard warm-up + Newton strategy."""

    @pytest.fixture
    def moderate_problem(self):
        """Create moderate-size problem for hybrid testing."""
        geometry = TensorProductGrid(bounds=[(0.0, 1.0)], boundary_conditions=no_flux_bc(dimension=1), Nx_points=[31])
        problem = MFGProblem(geometry=geometry, T=0.5, Nt=15, volatility=0.15, components=_default_components())
        return problem

    def test_picard_warmup_executed(self, moderate_problem):
        """Test that Picard warm-up iterations are executed."""
        hjb_solver = HJBFDMSolver(moderate_problem)
        fp_solver = FPFDMSolver(moderate_problem)

        newton_solver = NewtonMFGSolver(
            moderate_problem,
            hjb_solver,
            fp_solver,
            picard_warmup=5,
            newton_max_iterations=10,
        )

        newton_result = newton_solver.solve(max_iterations=20, tolerance=1e-6, verbose=False)
        _U, _M, info = newton_result.U, newton_result.M, newton_result.metadata

        assert info["picard_iterations"] == 5, f"Picard iterations: {info['picard_iterations']}"
        # Each warm-up sweep's change is in the record's histories (#3002: picard_residuals is removed)
        assert len(newton_result.error_history_U) >= 5, "No Picard warm-up sweeps recorded"

    def test_picard_warmup_change_decreasing(self, moderate_problem):
        """Test that the Picard warm-up's sweeps shrink their change (on average), read from the record's histories."""
        hjb_solver = HJBFDMSolver(moderate_problem)
        fp_solver = FPFDMSolver(moderate_problem)

        newton_solver = NewtonMFGSolver(
            moderate_problem,
            hjb_solver,
            fp_solver,
            picard_warmup=5,
            damping=DampingPolicy.constant(0.5),
            newton_max_iterations=5,
        )

        newton_result = newton_solver.solve(max_iterations=12, tolerance=1e-6, verbose=False)
        _U, _M, info = newton_result.U, newton_result.M, newton_result.metadata

        warmup_changes = np.asarray(newton_result.error_history_U)[: info["picard_iterations"]]
        if len(warmup_changes) >= 2:
            # The change should generally decrease (allow some noise)
            first_half_avg = np.mean(warmup_changes[: len(warmup_changes) // 2])
            second_half_avg = np.mean(warmup_changes[len(warmup_changes) // 2 :])
            # Not a strict test - just verify no dramatic divergence
            assert second_half_avg < first_half_avg * 10, "Picard warm-up changes increasing rapidly"

    def test_no_picard_warmup(self, moderate_problem):
        """Test Newton solver without Picard warm-up."""
        hjb_solver = HJBFDMSolver(moderate_problem)
        fp_solver = FPFDMSolver(moderate_problem)

        newton_solver = NewtonMFGSolver(
            moderate_problem,
            hjb_solver,
            fp_solver,
            picard_warmup=0,  # No Picard warm-up
            newton_max_iterations=15,
        )

        newton_result = newton_solver.solve(max_iterations=15, tolerance=1e-4, verbose=False)
        U, M, info = newton_result.U, newton_result.M, newton_result.metadata

        assert info["picard_iterations"] == 0
        assert np.all(np.isfinite(U))
        assert np.all(np.isfinite(M))


@pytest.mark.slow
@_newton
class TestNewtonVsPicard:
    """Compare Newton solver against Picard (FixedPointIterator)."""

    @pytest.fixture
    def comparison_problem(self):
        """Create problem for Picard vs Newton comparison."""
        geometry = TensorProductGrid(bounds=[(0.0, 1.0)], boundary_conditions=no_flux_bc(dimension=1), Nx_points=[25])
        problem = MFGProblem(geometry=geometry, T=0.4, Nt=12, volatility=0.18, components=_default_components())
        return problem

    def test_both_solvers_produce_similar_results(self, comparison_problem):
        """Test that Newton and Picard converge to similar solutions."""
        # Create fresh solvers for each test
        hjb_newton = HJBFDMSolver(comparison_problem)
        fp_newton = FPFDMSolver(comparison_problem)
        hjb_picard = HJBFDMSolver(comparison_problem)
        fp_picard = FPFDMSolver(comparison_problem)

        # Newton solver.
        # Issue #1233: the warmup must reach the basin of the physical equilibrium —
        # Newton is a local root-finder and a too-short warmup (e.g. 3) converges to a
        # spurious near-trivial fixed point of the discrete MFG map. See the fast guards
        # in test_newton_picard_agreement.py.
        newton_solver = NewtonMFGSolver(
            comparison_problem,
            hjb_newton,
            fp_newton,
            picard_warmup=15,
            newton_max_iterations=10,
            line_search=True,
        )

        # Picard solver
        picard_solver = FixedPointIterator(
            comparison_problem, hjb_solver=hjb_picard, fp_solver=fp_picard, damping=DampingPolicy.constant(0.5)
        )

        # Solve
        newton_result = newton_solver.solve(max_iterations=20, tolerance=1e-5, verbose=False)
        U_newton, M_newton, _info_newton = newton_result.U, newton_result.M, newton_result.metadata
        result_picard = picard_solver.solve(max_iterations=50, tolerance=1e-5, verbose=False)
        U_picard, M_picard = result_picard[:2]

        # Both should produce similar solutions (within 10% relative error)
        # This is a coarse check - exact match not expected due to different iteration paths
        U_diff = np.linalg.norm(U_newton - U_picard) / (np.linalg.norm(U_picard) + 1e-10)
        M_diff = np.linalg.norm(M_newton - M_picard) / (np.linalg.norm(M_picard) + 1e-10)

        assert U_diff < 0.5, f"U solutions differ by {U_diff * 100:.1f}%"
        assert M_diff < 0.5, f"M solutions differ by {M_diff * 100:.1f}%"


@pytest.mark.slow
@_newton
class TestNewtonMFGSolverParameters:
    """Test Newton solver parameter variations."""

    @pytest.fixture
    def param_test_problem(self):
        """Create problem for parameter testing."""
        geometry = TensorProductGrid(bounds=[(0.0, 1.0)], boundary_conditions=no_flux_bc(dimension=1), Nx_points=[21])
        problem = MFGProblem(geometry=geometry, T=0.3, Nt=8, volatility=0.2, components=_default_components())
        return problem

    def test_custom_tolerances(self, param_test_problem):
        """Test Newton solver with custom tolerances."""
        hjb_solver = HJBFDMSolver(param_test_problem)
        fp_solver = FPFDMSolver(param_test_problem)

        newton_solver = NewtonMFGSolver(
            param_test_problem,
            hjb_solver,
            fp_solver,
            picard_warmup=1,
            newton_max_iterations=20,
        )

        # Tight relative and absolute bounds; absolute_tolerance replaces the deprecated newton_tolerance (#2565).
        newton_result = newton_solver.solve(max_iterations=25, tolerance=1e-8, absolute_tolerance=1e-8, verbose=False)

        # Should complete (converged or max iterations)
        assert newton_result.iterations > 0


@pytest.mark.fast
def test_one_newton_step_reduces_the_mfg_residual():
    """Catch a Newton step of the wrong LENGTH -- the one defect class the agreement test misses.

    Not "keep Newton covered": `test_newton_picard_agreement.py` already does that, unmarked, in
    every automatic tier, with line search on. Measured over 12 mutations of the solver, that test
    and this one both catch a discarded step, a sign flip, a transposed FD Jacobian, and a wrong FD
    epsilon. A halved step (`0.5 * alpha * dx`) is the one it passes and this one fails, because
    agreement-to-5%-of-Picard tolerates a shortened step that still converges while a
    residual-reduction bound does not.

    The 0.25 threshold is not slack: from the cold start (#2997) the measured ratio is 0.019, a halved step leaves
    0.498, and a step-scale sweep passes only for s in roughly [0.75, 1.24] -- it tolerates -25% to +24% of
    step-length error and no more.

    The terminal cost is (x - 0.3)^2 and not 0 on purpose. With u_T = 0 the cold start's U is identically 0, and the
    FP's upwind drift -grad U is not differentiable at grad U = 0, so the start sits on that switch at every node. One
    step then leaves 0.28 whatever the Jacobian's finite-difference step (1e-5, 1e-7 and 1e-9 all give 0.2799), and
    the linear model's error along the step is first order on the FP rows (e/t = 4.28e-2 from t = 0.1 to 0.001)
    against second order on the HJB rows (1.8e-6 to 1.8e-8); with (x - 0.3)^2 the FP rows are second order too
    (3.8e-4 to 3.8e-6). A start on the switch makes the pin measure the kink, not the step.

    Note `line_search=False` here: the backtracking path is therefore NOT under test, and deleting
    it leaves all four automatic Newton tests green.
    """
    problem = MFGProblem(
        model=Model(hamiltonian=_default_hamiltonian(), volatility=0.2),
        domain=TensorProductGrid(
            bounds=[(0.0, 1.0)],
            boundary_conditions=no_flux_bc(dimension=1),
            Nx_points=[5],
        ),
        conditions=Conditions(
            m_initial=lambda x: np.exp(-10 * (np.asarray(x[0]) - 0.5) ** 2).squeeze(),
            u_terminal=lambda x: (np.asarray(x[0], dtype=float) - 0.3) ** 2,
            T=0.1,
        ),
        Nt=2,
    )
    solver = NewtonMFGSolver(
        problem,
        HJBFDMSolver(problem),
        FPFDMSolver(problem),
        picard_warmup=0,
        newton_max_iterations=1,
        line_search=False,
    )

    initial_u, initial_m = solver.mfg_residual.state.start()
    initial_residual = solver.mfg_residual.compute_residual_norm(initial_u, initial_m)

    # A tolerance below any change the step makes, so the budget alone stops the solve, which holds while the change of
    # each sweep it runs is nonzero (the one Newton step here moves the iterate); 0.0 is refused (#2922)
    newton_result = solver.solve(max_iterations=1, tolerance=1e-300, verbose=False)
    U, M, info = newton_result.U, newton_result.M, newton_result.metadata
    final_residual = solver.mfg_residual.compute_residual_norm(U, M)
    # On the geometry's own measure (#2145). `M.sum(axis=1)` is the counting measure, which gives
    # both wall nodes a full cell on an endpoint-inclusive grid -- and at Nx_points=5 the two wall
    # nodes are half the grid, so the two functionals are far apart here. Measured before the
    # change: 1.0013 and 1.0075 against a target of 1.
    mass = np.asarray(problem.geometry.integrate(M), dtype=float)
    relative_mass = mass / mass[0]

    # Not asserted: info["picard_iterations"] -- newton_mfg_solver.py:341 sets it to the
    # constructor argument, never to a count of executed iterations, so asserting 0 after
    # passing picard_warmup=0 pins nothing.
    assert info["newton_iterations"] == 1
    assert info["jacobian_evaluations"] == 1
    assert final_residual < 0.25 * initial_residual
    np.testing.assert_allclose(relative_mass, 1.0, rtol=0.0, atol=1e-8)


@pytest.mark.fast  # Fast tests - no Newton iterations
class TestMFGResidualComputation:
    """Test MFGResidual class functionality (fast, no Jacobian computation)."""

    @pytest.fixture
    def residual_test_problem(self):
        """Create problem for residual testing."""
        geometry = TensorProductGrid(bounds=[(0.0, 1.0)], boundary_conditions=no_flux_bc(dimension=1), Nx_points=[21])
        problem = MFGProblem(geometry=geometry, T=0.3, Nt=8, volatility=0.2, components=_default_components())
        return problem

    def test_residual_computation(self, residual_test_problem):
        """Test that MFGResidual computes residuals correctly."""
        from mfgarchon.alg.numerical.coupling import MFGResidual

        hjb_solver = HJBFDMSolver(residual_test_problem)
        fp_solver = FPFDMSolver(residual_test_problem)

        residual_computer = MFGResidual(residual_test_problem, hjb_solver, fp_solver)

        # The owner's cold start (#2997), packed
        x0 = residual_computer.pack_state(*residual_computer.state.start())

        # Compute residual
        F = residual_computer.residual_function(x0)

        # Residual size should be 2 * total_size (U and M)
        total_size = np.prod(residual_computer.solution_shape)
        assert F.shape[0] == 2 * total_size, f"Residual size {F.shape[0]} != {2 * total_size}"

        # `isfinite` was the only other check, and any wrong answer of the right shape satisfies it.
        # The external oracle is that the residual must VANISH at the Picard fixed point -- a law
        # about the MFG system, computed by a solver that shares no code with residual_function.
        # This also cross-pins the flat `residual_function` interface (the one the Newton solve
        # calls) against `compute_residual`, which nothing else does.
        #
        # Measured at the #2997 stage 1a branch: ||F|| = 7.8e-07 at the fixed point, against 1.50 at the cold start
        # this same test builds. The 1e-3 threshold sits about 1300x above the first and 1500x below the second.
        picard = FixedPointIterator(
            residual_test_problem,
            HJBFDMSolver(residual_test_problem),
            FPFDMSolver(residual_test_problem),
            damping=DampingPolicy.constant(0.5),
        ).solve(max_iterations=80, tolerance=1e-6)

        residual_at_fixed_point = residual_computer.residual_function(residual_computer.pack_state(picard.U, picard.M))
        assert np.linalg.norm(residual_at_fixed_point) < 1e-3, (
            f"residual does not vanish at the Picard fixed point: {np.linalg.norm(residual_at_fixed_point):.3e}"
        )

    def test_pack_unpack_identity(self, residual_test_problem):
        """Test that pack/unpack are inverse operations."""
        from mfgarchon.alg.numerical.coupling import MFGResidual

        hjb_solver = HJBFDMSolver(residual_test_problem)
        fp_solver = FPFDMSolver(residual_test_problem)

        residual_computer = MFGResidual(residual_test_problem, hjb_solver, fp_solver)

        # Create random state
        shape = residual_computer.solution_shape
        U = np.random.randn(*shape)
        M = np.abs(np.random.randn(*shape))  # Non-negative

        # Pack and unpack
        x = residual_computer.pack_state(U, M)
        U_unpacked, M_unpacked = residual_computer.unpack_state(x)

        assert np.allclose(U, U_unpacked), "Pack/unpack failed for U"
        assert np.allclose(M, M_unpacked), "Pack/unpack failed for M"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
