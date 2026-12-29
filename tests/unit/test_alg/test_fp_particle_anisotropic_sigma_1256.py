"""The particles' noise is the volatility the solve was given, and their drift the one it was given (#1248, #1256).

One step is dX = alpha dt + Sigma dW, so with constant coefficients and no wall in reach the cloud's mean moves by
alpha T and its covariance grows by Sigma Sigma^T T.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPParticleSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

_N, _T, _NT = 20000, 0.5, 20


def _problem(d, n):
    return MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=0.1),
        domain=TensorProductGrid(bounds=[(-3.0, 3.0)] * d, Nx_points=[n] * d, boundary_conditions=no_flux_bc(d)),
        conditions=Conditions(m_initial=lambda x: 6.0**-d, u_terminal=lambda x: 0.0, T=_T),
        Nt=_NT,
    )


@pytest.mark.parametrize("path", ["grid drift", "callable drift"])
def test_a_volatility_given_to_the_solve_replaces_the_problems(path):
    """The solve's sigma is 0.3 and the problem's 0.1: var(X_T) - var(X_0) = 0.09 T, and the mean moves by 0.4 T."""
    solver = FPParticleSolver(_problem(1, 61), num_particles=_N, seed=0)
    x = np.linspace(-3.0, 3.0, 61)
    drift = (
        {"potential_field": np.tile(-0.4 * x, (_NT + 1, 1))}
        if path == "grid drift"
        else {"drift_field": lambda t, x, m: np.full(np.shape(x[0]), 0.4)}
    )
    solver.solve_fp_system(np.exp(-50.0 * x**2), volatility=0.3, show_progress=False, **drift)
    first, last = (np.asarray(solver.M_particles_trajectory[k], dtype=float).ravel() for k in (0, _NT))
    assert np.var(last) - np.var(first) == pytest.approx(0.09 * _T, rel=0.05)
    assert np.mean(last) - np.mean(first) == pytest.approx(0.4 * _T, rel=0.05)


@pytest.mark.parametrize("given", ["one matrix", "a matrix per node"])
def test_the_covariance_of_a_free_cloud_is_sigma_sigma_t(given):
    """Sigma is not symmetric, so Sigma^T Sigma T, which a transposed noise would give, misses by 0.005."""
    sigma = np.array([[0.3, 0.1], [0.0, 0.2]])
    solver = FPParticleSolver(_problem(2, 16), num_particles=_N, seed=0, density_mode="query_only")
    solver.solve_fp_system(
        initial_particles=np.zeros((_N, 2)),
        drift_field=lambda t, x, m: np.zeros_like(x[0]),
        volatility=sigma if given == "one matrix" else np.broadcast_to(sigma, (16, 16, 2, 2)).copy(),
        volatility_kind="tensor",
        drift_needs_density=False,
        show_progress=False,
    )
    got = np.cov(np.asarray(solver.M_particles_trajectory[-1], dtype=float).T)
    np.testing.assert_allclose(got, sigma @ sigma.T * _T, rtol=0, atol=0.0025)
