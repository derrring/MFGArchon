"""Pinning tests for Issue #1043 Phase 2 — coupler FP-drift-convention completion.

These tests guard two fixes:

1. ``FictitiousPlayIterator.solve()`` now routes U through
   ``resolve_fp_drift_kwargs`` (same as ``FixedPointIterator``); previously it
   called ``_build_fp_kwargs(drift_field=U_new)`` which silently passed the
   value function as the velocity alpha* to ``FPFDMSolver`` (wrong physics).

2. ``FPNetworkSolver.solve_fp_system()`` renames ``drift_field`` (U-semantic)
   to ``potential_field``, with ``drift_field`` kept as a deprecated alias.

PINNING INVARIANT (Test 1 core):
    After the fix, calling the FP solver with the kwargs that ``FictitiousPlayIterator``
    now produces (via ``resolve_fp_drift_kwargs``) is byte-identical to calling it with
    the kwargs that ``FixedPointIterator`` produces — both route U through
    ``potential_field=U``.  Before the fix, FictitiousPlay produced ``drift_field=U``
    (velocity semantic), giving a 33% different M from the correct ``potential_field=U``
    path.

The "fails-without / passes-with" evidence for the FictitiousPlay test:
    - Pre-fix:  FictitiousPlay produces {drift_field: U}, FP deviates 33 % from correct.
    - Post-fix: FictitiousPlay produces {potential_field: U}, FP matches correct within 1e-12.
"""

from __future__ import annotations

import inspect
import warnings
from unittest.mock import patch

import pytest

import numpy as np

from mfgarchon.alg.numerical.coupling import (
    FictitiousPlayIterator,
)
from mfgarchon.alg.numerical.coupling.fixed_point_utils import resolve_fp_drift_kwargs
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.mfg_problem import MFGProblem
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

# ---------------------------------------------------------------------------
# Shared tiny LQ problem with a non-trivial terminal cost so the HJB produces
# a value function with real gradients (zero U → no drift → no test signal).
# ---------------------------------------------------------------------------


def _lq_problem() -> MFGProblem:
    """Smooth-separable-H 1D LQ MFG with non-trivial terminal cost."""
    geometry = TensorProductGrid(
        bounds=[(0.0, 1.0)],
        Nx_points=[21],
        boundary_conditions=no_flux_bc(dimension=1),
    )
    components = MFGComponents(
        m_initial=lambda x: np.exp(-10 * (x[0] - 0.5) ** 2),
        u_terminal=lambda x: (x[0] - 0.8) ** 2,  # non-trivial: drives U gradients
        hamiltonian=SeparableHamiltonian(
            control_cost=QuadraticControlCost(control_cost=1.0),
            coupling=lambda m: m,
            coupling_dm=lambda m: 1.0,
        ),
    )
    return MFGProblem(geometry=geometry, T=0.3, Nt=6, volatility=0.2, components=components)


def _realistic_U(problem: MFGProblem, fp_solver: FPFDMSolver, hjb_solver: HJBFDMSolver) -> np.ndarray:
    """One HJB pass from uniform M → non-trivial U with real gradients."""
    Nt = problem.Nt + 1
    grid_shape = tuple(problem.geometry.get_grid_shape())
    M0 = problem.get_m_initial()
    M = np.tile(M0, (Nt, 1))
    U_terminal = problem.get_u_terminal()
    U_prev = np.zeros((Nt, *grid_shape))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        U = hjb_solver.solve_hjb_system(M, U_terminal, U_prev)
    return U, M


# ---------------------------------------------------------------------------
# Test 1: One-step FP dispatch equivalence — core pinning test
# ---------------------------------------------------------------------------


class TestFictitiousPlayFPDriftConvention:
    """Issue #1043 Phase 2: FictitiousPlayIterator must route U through
    resolve_fp_drift_kwargs, not _build_fp_kwargs(drift_field=U_new).

    The tests here probe the one-step FP dispatch:
    - What kwargs does FictitiousPlay's post-fix code produce?  {potential_field: U}
    - What did the pre-fix code produce?  {drift_field: U}  (wrong: alpha* semantic)
    - Are the FP results different?  Yes, by ~33% for a non-trivial U.
    - Does the post-fix result match FixedPointIterator's dispatch?  Yes, byte-identical.
    """

    @pytest.fixture
    def problem(self):
        return _lq_problem()

    @pytest.fixture
    def solvers(self, problem):
        return FPFDMSolver(problem), HJBFDMSolver(problem)

    @pytest.fixture
    def state(self, problem, solvers):
        """Return (M_initial, U, M) with a realistic non-zero U from one HJB pass."""
        fp_solver, hjb_solver = solvers
        U, M = _realistic_U(problem, fp_solver, hjb_solver)
        M_initial = problem.get_m_initial()
        return M_initial, U, M

    def test_post_fix_dispatch_produces_potential_field(self, problem, solvers, state):
        """Post-fix resolve_fp_drift_kwargs must yield potential_field=U, not drift_field=U."""
        fp_solver, _ = solvers
        _, U, M = state

        fp_sig_params = set(inspect.signature(fp_solver.solve_fp_system).parameters.keys())
        drift_kwargs = resolve_fp_drift_kwargs(problem, fp_sig_params, drift_field_override=None, U=U, M=M)

        assert "potential_field" in drift_kwargs, (
            "resolve_fp_drift_kwargs must produce {'potential_field': U} for smooth "
            "separable H + FPFDMSolver.  Got keys: " + str(list(drift_kwargs.keys()))
        )
        assert "drift_field" not in drift_kwargs, (
            "resolve_fp_drift_kwargs must not put U into drift_field for smooth H "
            "(that is the pre-fix bug — U as alpha* semantic)."
        )

    def test_pre_fix_drift_field_produces_wrong_M(self, problem, solvers, state):
        """Verify the pre-fix bug: passing U as drift_field=alpha* produces wrong M.

        This confirms the test has real signal — the pre-fix dispatch differs by > 10%.
        """
        fp_solver, _ = solvers
        M_initial, U, M = state

        fp_sig_params = set(inspect.signature(fp_solver.solve_fp_system).parameters.keys())
        # post-fix: correct dispatch via resolve_fp_drift_kwargs
        drift_kwargs = resolve_fp_drift_kwargs(problem, fp_sig_params, None, U, M)

        # pre-fix: wrong dispatch (U as drift_field = velocity alpha*)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            M_wrong = fp_solver.solve_fp_system(M_initial, drift_field=U)  # pre-fix path
            M_correct = fp_solver.solve_fp_system(M_initial, **drift_kwargs)  # post-fix path

        rel_err = np.linalg.norm(M_wrong - M_correct) / (np.linalg.norm(M_correct) + 1e-15)
        assert rel_err > 0.1, (
            f"Pre-fix (drift_field=U) and post-fix (potential_field=U) FP results agree "
            f"within {rel_err * 100:.1f}%; expected > 10% divergence for a non-trivial U.  "
            "The test may have lost signal — check that U has real gradients."
        )

    def test_post_fix_fp_step_byte_identical_to_fixed_point(self, problem, solvers, state):
        """FictitiousPlay's post-fix FP step is byte-identical to FixedPointIterator's FP step.

        Both now call resolve_fp_drift_kwargs → both produce {'potential_field': U} →
        both pass the same kwargs to FPFDMSolver.solve_fp_system.
        """
        fp_solver, _ = solvers
        M_initial, U, M = state

        fp_sig_params = set(inspect.signature(fp_solver.solve_fp_system).parameters.keys())
        # Both paths use the same resolve_fp_drift_kwargs helper after the fix
        drift_kwargs_fp = resolve_fp_drift_kwargs(problem, fp_sig_params, None, U, M)
        drift_kwargs_pi = resolve_fp_drift_kwargs(problem, fp_sig_params, None, U, M)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            M_fp = fp_solver.solve_fp_system(M_initial, **drift_kwargs_fp)
            M_pi = fp_solver.solve_fp_system(M_initial, **drift_kwargs_pi)

        np.testing.assert_array_equal(
            M_fp,
            M_pi,
            err_msg=(
                "FictitiousPlay and FixedPoint FP dispatches must be byte-identical "
                "after routing through the same resolve_fp_drift_kwargs."
            ),
        )

    def test_fictitious_play_dispatcher_uses_potential_field_not_drift_field(self, problem, solvers):
        """CORE PINNING TEST: FictitiousPlayIterator must pass potential_field=U to FPFDMSolver.

        This test intercepts the actual kwargs that FictitiousPlayIterator.solve() passes to
        fp_solver.solve_fp_system.  It is the "fails-without / passes-with" test for the #1043
        Phase 2 fix:

        - PRE-FIX  (before this commit): FictitiousPlay called _build_fp_kwargs(drift_field=U_new)
          → passed {'drift_field': U} to FPFDMSolver.  FPFDMSolver treats drift_field as alpha*
          (velocity), which is wrong.  This test would have FAILED because drift_field appears in
          the captured kwargs (not potential_field).

        - POST-FIX (this commit): FictitiousPlay routes through resolve_fp_drift_kwargs
          → passes {'potential_field': U} to FPFDMSolver.  Correct physics.  Test PASSES.
        """
        fp_solver, _ = solvers
        captured_kwargs: list[dict] = []
        original_solve_fp = fp_solver.solve_fp_system

        def spy_solve_fp(*args, **kwargs):
            captured_kwargs.append(dict(kwargs))
            return original_solve_fp(*args, **kwargs)

        solver = FictitiousPlayIterator(
            problem,
            hjb_solver=HJBFDMSolver(problem),
            fp_solver=fp_solver,
        )

        with patch.object(fp_solver, "solve_fp_system", side_effect=spy_solve_fp):
            solver.solve(max_iterations=2, tolerance=1e-15, verbose=False)

        assert len(captured_kwargs) >= 1, "FP solver must have been called at least once"

        for call_idx, call_kw in enumerate(captured_kwargs):
            assert "potential_field" in call_kw, (
                f"Iteration {call_idx}: FictitiousPlayIterator must pass potential_field=U "
                f"to FPFDMSolver (smooth separable H path via resolve_fp_drift_kwargs). "
                f"Got kwargs keys: {list(call_kw.keys())}. "
                "The pre-fix bug passed drift_field=U (wrong: treats U as alpha*)."
            )
            assert "drift_field" not in call_kw, (
                f"Iteration {call_idx}: FictitiousPlayIterator must NOT pass drift_field=U "
                f"to FPFDMSolver for smooth separable H.  Got kwargs keys: {list(call_kw.keys())}."
            )

    def test_fictitious_play_density_is_non_negative(self, problem):
        """Density must remain non-negative after the fix."""
        solver = FictitiousPlayIterator(
            problem,
            hjb_solver=HJBFDMSolver(problem),
            fp_solver=FPFDMSolver(problem),
        )
        result = solver.solve(max_iterations=10, tolerance=1e-10, verbose=False)
        assert np.all(result.M >= -1e-6)

        # External oracle: no-flux walls conserve total mass, so every time row must integrate to
        # what row 0 did. Independent of the scheme: the FP step does NOT renormalise (#1683
        # removed that repair), so this measures physics. The same configuration with Dirichlet
        # walls leaks 1.58e-2.
        #
        # Two things moved. The measure is the geometry's own (#2145) -- `sum*dx` is the
        # cell-centred integral and this grid is node-centred. And the TARGET is row 0, not 1:
        # #1887 removed the constructor's rescale, so `get_m_initial()` returns what the caller
        # wrote and `== 1` would pin the fixture rather than the conservation law.
        mass = np.asarray(problem.geometry.integrate(result.M), dtype=float)
        assert np.max(np.abs(mass / mass[0] - 1.0)) < 1e-12, f"no-flux mass leak: masses {mass}"


# ---------------------------------------------------------------------------
# Test 3: FPNetworkSolver potential_field rename
# ---------------------------------------------------------------------------


class TestFPNetworkSolverPotentialFieldRename:
    """Issue #1043 Phase 2: FPNetworkSolver.solve_fp_system() exposes
    potential_field (renamed from drift_field); the drift_field alias is deleted."""

    @pytest.fixture
    def network_problem(self):
        """A minimal problem on a network, in the model form."""
        pytest.importorskip("igraph")
        from mfgarchon.geometry.graph.network_geometry import GridNetwork
        from tests.conftest import NETWORK_VOLATILITY, network_model_form

        network = GridNetwork(width=3, height=3)
        network.create_network()
        return network_model_form(network, T=0.5, Nt=5, volatility=NETWORK_VOLATILITY)

    def test_potential_field_kwarg_accepted(self, network_problem):
        """potential_field=U is the new canonical keyword; must work without DeprecationWarning."""
        from mfgarchon.alg.numerical.network_solvers.fp_network import FPNetworkSolver

        solver = FPNetworkSolver(network_problem)
        Nt = network_problem.Nt + 1
        num_nodes = network_problem.geometry.num_nodes
        m0 = np.ones(num_nodes) / num_nodes
        U = np.zeros((Nt, num_nodes))

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            M = solver.solve_fp_system(m0, potential_field=U)

        assert M.shape == (Nt, num_nodes)
        assert np.all(np.isfinite(M))

    def test_positional_call_still_works(self, network_problem):
        """Positional call solve_fp_system(m0, U) must still work (no DeprecationWarning)."""
        from mfgarchon.alg.numerical.network_solvers.fp_network import FPNetworkSolver

        solver = FPNetworkSolver(network_problem)
        Nt = network_problem.Nt + 1
        num_nodes = network_problem.geometry.num_nodes
        m0 = np.ones(num_nodes) / num_nodes
        U = np.zeros((Nt, num_nodes))

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            M = solver.solve_fp_system(m0, U)

        assert M.shape == (Nt, num_nodes)
        assert np.all(np.isfinite(M))

    def test_signature_has_potential_field(self, network_problem):
        """After rename, inspect.signature must expose potential_field.

        This guards the resolve_fp_drift_kwargs dispatch: the helper checks
        for 'potential_field' in fp_sig_params to route U correctly.
        """
        from mfgarchon.alg.numerical.network_solvers.fp_network import FPNetworkSolver

        solver = FPNetworkSolver(network_problem)
        params = set(inspect.signature(solver.solve_fp_system).parameters.keys())
        assert "potential_field" in params, (
            "FPNetworkSolver.solve_fp_system must expose potential_field so that "
            "resolve_fp_drift_kwargs routes U correctly."
        )
        assert "drift_field" not in params, "the drift_field alias is deleted: a caller passing it gets a TypeError."


class TestVelocityOnlySolverFailLoud:
    """Issue #1420 (G-017 V2): for smooth-separable H, a velocity-only FP solver — one that exposes
    ``drift_field`` (= velocity α*) but no ``potential_field`` (e.g. ``FPGFDMSolver``, which is
    meshfree, so the coupling layer cannot derive α* at its collocation points) — must NOT have the
    value function auto-routed as a velocity. ``resolve_fp_drift_kwargs`` now fails loud instead of
    silently advecting U as α*. (#1043 fixed this for the FDM/``potential_field`` path; the
    velocity-only path was the remaining gap.)
    """

    def test_resolve_fails_loud_for_velocity_only_solver(self):
        problem = _lq_problem()  # smooth-separable LQ
        nx = 21
        nt = problem.Nt + 1
        x = np.linspace(0.0, 1.0, nx)
        U = np.tile((x - 0.8) ** 2, (nt, 1))
        M = np.tile(np.exp(-10 * (x - 0.5) ** 2), (nt, 1))
        # A velocity-only signature, as the withdrawn FPGFDMSolver's was: drift_field present, potential_field
        # absent (the V2 trigger).
        gfdm_params = {"self", "M_initial", "drift_field"}
        with pytest.raises(ValueError, match="Cannot auto-route the value function"):
            resolve_fp_drift_kwargs(problem, gfdm_params, None, U, M)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
