"""A golden baseline of the HJB-GFDM solve, and the two checks that a solve responds to the control cost.

The HJB-GFDM solve at lambda=1 is compared with a stored array to ``atol=1e-8``, a floor for last-bit differences
between the machine that wrote the fixture and the one that reads it. Solving with lambda=1 and with lambda=2 must
give different U, on the coupled FDM solve and on the GFDM one. The coupled FDM solve has no stored baseline: its
expected value would be the solve's own output.

If the GFDM baseline is meant to change, regenerate it with ``python tests/regression/test_solver_golden_baseline.py``
and review the difference.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from mfgarchon.alg.numerical.hjb_solvers import HJBGFDMSolver
from mfgarchon.config import DampingPolicy, MFGSolverConfig, PicardConfig
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.mfg_problem import MFGProblem
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

# NOTE: solver_golden_gfdm_hjb.npz was regenerated 2026-10-12 for #2599. HJB-GFDM's Newton tested convergence,
# and measured its line search, on the PDE residual alone, where the step solves the residual with its boundary
# rows: Armijo's merit was not the function the Newton direction descends, and 290 of the 300 iterations on this
# no-flux fixture backtracked to its floor, with no trial moved by a projection. On this fixture every
# step ran all 30 iterations and stopped at a residual (boundary rows included) of 6.3e-01, 5.6e-01, ..., 2.8e-04,
# against a tolerance of 1e-6: the old fixture was not a root. Now every step converges in 2 or 3 iterations, to
# at most 9.4e-10. max|dU| 2.353e-02, in 210 of 231 elements. Both `*_is_sensitive_to_control_cost` gates still pass.
#
# NOTE: solver_golden_gfdm_hjb.npz was regenerated for #1894 on 2026-08-11. The Jacobian's diffusion block was
# restating the interior three-point stencil while the residual applies a BC-aware Laplacian, so
# both boundary rows were wrong by an amount proportional to sigma^2. The RESIDUAL is untouched, so
# the root this fixture approaches is unchanged; what moved is where a deliberately truncated
# iteration (max_iterations=3) stands after three sweeps with a corrected Newton step. Measured:
# 92 of 231 elements, max absolute difference 3.49e-08. The correctness argument is external -- a
# directional finite difference of the residual, in
# tests/unit/test_alg/test_hjb_jacobian_matches_residual_1894.py.
# NOTE: solver_golden_gfdm_hjb.npz was regenerated for #1745. The inner HJB Newton used to declare
# convergence on the STEP norm and never checked the residual, so the previous baselines pinned
# a less-converged answer. Measured at THIS configuration, before and after:
#
#     final HJB residual   2.151e-05  ->  2.262e-07     (95x smaller)
#     median residual      3.005e-04  ->  2.090e-05     (14x smaller)
#     inner iterations           105  ->        185     (the cost)
#
# The U difference is ~3.9e-07 absolute, 4.2e-04 relative -- below the ~4e-4 lambda/alpha drift
# this gate exists to catch, and `test_baseline_is_sensitive_to_control_cost` still passes, so
# regenerating did not make the gate vacuous. Regenerated because the new answer is measurably
# closer to a root, not because it was in the way.
#
_GFDM_FIXTURE = Path(__file__).parent / "fixtures" / "solver_golden_gfdm_hjb.npz"


def _make_lq_problem(control_cost: float = 1.0) -> MFGProblem:
    """Deterministic small 1D LQ MFG (the paper-path FDM convention, lambda configurable).

    The initial density is normalised HERE, on the grid's own measure. It used to arrive raw and be
    rescaled by the constructor; #1887 removed that rescale -- normalising is the caller's job and
    this fixture is a caller. Doing it explicitly keeps the golden locking a probability density, so
    the fixture's numbers stay interpretable and the diff against the previous baseline is the
    scheme change alone. Left raw, `m_initial` would carry mass 0.3236 and every stored value would
    shrink by ~3x, burying the wall-localised difference this gate exists to see.
    """
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1))
    raw = np.exp(-30 * (np.asarray(grid.coordinates[0]) - 0.5) ** 2)
    scale = float(grid.integrate(raw))
    components = MFGComponents(
        hamiltonian=SeparableHamiltonian(
            control_cost=QuadraticControlCost(control_cost=control_cost),
            coupling=lambda m: 0.1 * m,
            coupling_dm=lambda m: 0.1,
        ),
        m_initial=lambda x: np.exp(-30 * (x[0] - 0.5) ** 2) / scale,
        u_terminal=lambda x: 0.0,
    )
    return MFGProblem(geometry=grid, T=0.2, Nt=10, volatility=0.3, components=components)


def _solve(problem: MFGProblem):
    """Three sweeps at a constant damping of 0.5: the baseline is of the two solvers, not of the default damping."""
    config = MFGSolverConfig(picard=PicardConfig(damping=DampingPolicy.constant(0.5)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return problem.solve(max_iterations=3, tolerance=1e-12, verbose=False, config=config)


def test_baseline_is_sensitive_to_control_cost():
    """The coupled FDM solve responds to the control cost: lambda=1 and lambda=2 give different U."""
    u1 = np.asarray(_solve(_make_lq_problem(1.0)).U)
    u2 = np.asarray(_solve(_make_lq_problem(2.0)).U)
    assert np.max(np.abs(u1 - u2)) > 1e-6, "the coupled FDM solve does not respond to control_cost"


# ---------------------------------------------------------------------------
# GFDM golden — the largest #1071 read surface (29 of 60 sites in hjb_gfdm).
# Direct HJBGFDMSolver.solve_hjb_system (the FDM-routed solve() above does NOT
# exercise GFDM). Even more lambda-sensitive than the FDM path (~1.9e-2).
# ---------------------------------------------------------------------------


def _make_gfdm_problem(control_cost: float = 1.0) -> MFGProblem:
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1))
    components = MFGComponents(
        hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=control_cost)),
        m_initial=lambda x: 1.0,
        u_terminal=lambda x: 0.0,
    )
    return MFGProblem(geometry=grid, T=0.2, Nt=10, volatility=0.3, components=components)


def _solve_gfdm(problem: MFGProblem) -> np.ndarray:
    pts = np.linspace(0.0, 1.0, 21).reshape(-1, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = HJBGFDMSolver(problem, collocation_points=pts, delta=0.2)
        U_T = 0.5 * (pts[:, 0] - 0.5) ** 2
        M = np.ones((11, 21)) / 21
        return np.asarray(solver.solve_hjb_system(M_density=M, U_terminal=U_T))


def test_gfdm_hjb_matches_golden_baseline():
    """The lambda=1 HJB-GFDM solve is byte-identical (within cross-platform tol) to the golden."""
    U = _solve_gfdm(_make_gfdm_problem(1.0))
    ref = np.load(_GFDM_FIXTURE)
    # atol=1e-8: GFDM's least-squares stencil solves carry slightly more cross-platform last-bit
    # noise than the FDM path; still 6 orders below the ~1.9e-2 lambda/alpha drift it must catch.
    np.testing.assert_allclose(U, ref["U"], rtol=0, atol=1e-8, err_msg="HJB-GFDM U drifted from the golden baseline")


def test_gfdm_baseline_is_sensitive_to_control_cost():
    """Sanity: the GFDM gate responds to the lambda/alpha derivation it protects."""
    u1 = _solve_gfdm(_make_gfdm_problem(1.0))
    u2 = _solve_gfdm(_make_gfdm_problem(2.0))
    assert np.max(np.abs(u1 - u2)) > 1e-6, "GFDM gate insensitive to control_cost — golden vacuous"


if __name__ == "__main__":
    # Regenerate the golden fixtures (run after an INTENTIONAL, reviewed baseline change).
    _GFDM_FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(_GFDM_FIXTURE, U=_solve_gfdm(_make_gfdm_problem(1.0)))
    print(f"regenerated {_GFDM_FIXTURE}")
