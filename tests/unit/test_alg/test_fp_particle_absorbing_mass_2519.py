"""An absorbing particle wall returns the density of the survivors, and the coupled solve reads it so (#2188, #2519).

A kernel estimate integrates to about 1 whatever particle count built it, so each level is scaled by its survivors'
share. That the absorbed share is the equation's is the exit fixtures' in `test_fp_particle_bc_oracles_2512.py`.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling.fixed_point_iterator import FixedPointIterator
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
from mfgarchon.alg.numerical.hjb_solvers.hjb_fdm import HJBFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import dirichlet_bc, no_flux_bc


def _problem(d, n, nt, bc, u_terminal=0.0) -> MFGProblem:
    return MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0), coupling=lambda m: m),
            volatility=0.4,
        ),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)] * d, Nx_points=[n] * d, boundary_conditions=bc),
        conditions=Conditions(u_terminal=lambda x: u_terminal, m_initial=lambda x: 1.0, T=1.0),
        Nt=nt,
    )


@pytest.mark.parametrize("path", ["grid drift", "callable drift"])
def test_every_level_carries_the_survivors_share_of_the_first(path):
    """At four steps the first absorbs a sixth of the particles, so a count taken one step late shows."""
    problem = _problem(2, 15, 4, dirichlet_bc(dimension=2, value=0.0))
    x, y = np.meshgrid(*problem.geometry.coordinates, indexing="ij")
    m0 = np.sin(np.pi * x) * np.sin(np.pi * y)
    drift = {} if path == "grid drift" else {"drift_field": lambda t, x, m: np.zeros_like(np.asarray(x[0]))}
    solver = FPParticleSolver(problem, num_particles=8000, seed=0)
    M = solver.solve_fp_system(m0, show_progress=False, **drift)
    alive = np.array([len(p) for p in solver.M_particles_trajectory], dtype=float)
    share = alive / alive[0]
    assert share[1] < 0.9
    got = problem.geometry.integrate(M) / problem.geometry.integrate(m0)
    np.testing.assert_allclose(got[: len(share)], share, rtol=0, atol=0.1)


@pytest.mark.parametrize(
    ("d", "absorbing", "preserve_indices"),
    [(1, False, False), (1, True, False), (1, True, True), (2, True, True)],
    ids=["no flux", "absorbing", "absorbing, preserve_indices", "2-D, absorbing, preserve_indices"],
)
def test_a_coupled_solve_reports_the_absorbed_share_as_its_mass_error(d, absorbing, preserve_indices):
    """`mass_conservation_error` is one less the survivors' share, whichever way the trajectory marks the absorbed:
    dropped, or NaN rows under ``preserve_indices``."""
    problem = _problem(d, 21, 15, dirichlet_bc(dimension=d, value=0.0) if absorbing else no_flux_bc(dimension=d))
    fp = FPParticleSolver(problem, num_particles=800, seed=7, preserve_indices=preserve_indices)
    result = FixedPointIterator(problem, hjb_solver=HJBFDMSolver(problem), fp_solver=fp).solve(
        max_iterations=2, tolerance=1e-3
    )
    last = np.asarray(fp.M_particles_trajectory[-1], dtype=float)
    survivors = int(np.isfinite(last.reshape(len(last), -1)).all(axis=1).sum())
    assert (survivors < 800) is absorbing
    assert result.mass_conservation_error == pytest.approx(1.0 - survivors / 800, abs=1e-12)


def test_a_coupled_exit_cost_reaches_the_hjb_and_the_fp_absorbs():
    """One shared ``dirichlet_bc(value=0.5)`` is u = 0.5 at both walls for the HJB, and m = 0 there for the FP: its
    walls absorb. The terminal value is the exit cost, so every level holds it at the walls."""
    problem = _problem(1, 21, 10, dirichlet_bc(dimension=1, value=0.5), u_terminal=0.5)
    fp = FPParticleSolver(problem, num_particles=4000, seed=0)
    result = FixedPointIterator(problem, hjb_solver=HJBFDMSolver(problem), fp_solver=fp).solve(
        max_iterations=3, tolerance=1e-3
    )
    np.testing.assert_array_equal(np.asarray(result.U)[:, [0, -1]], 0.5)
    mass = np.asarray(problem.geometry.integrate(np.asarray(result.M)))
    assert np.all(np.diff(mass) <= 1e-12)
    assert mass[-1] < 0.5 * mass[0]


def test_an_explicit_nonzero_dirichlet_value_is_refused():
    """Handed to the FP solver, DIRICHLET(g) is the density m = g, which an absorbing wall does not impose."""
    problem = _problem(1, 11, 4, dirichlet_bc(dimension=1, value=0.7))
    with pytest.raises(NotImplementedError, match="#2519"):
        FPParticleSolver(problem, num_particles=100, boundary_conditions=dirichlet_bc(dimension=1, value=0.7))
