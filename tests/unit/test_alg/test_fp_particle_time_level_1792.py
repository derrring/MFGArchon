"""The forward sweep reads its drift at its own time: the step from t_n reads `U[t_n]`, or a velocity's level t_n (#1792).

A mirrored index, or one a level late, stays in range and raises nothing, and a drift constant in time cannot show it. So
`U` is a quadratic well whose centre moves from 0.2 to 0.8 over [0, T], and the mass must follow it. The 1-D, the n-D and
the GPU path each index `U`, and the n-D path a velocity handed in place of it.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc


@pytest.mark.parametrize("path", ["1-D", "1-D drift", "2-D", "2-D drift", "GPU"])
def test_the_density_follows_a_moving_well(path):
    """With U = (k/2)|x - c(t)|^2 the drift is k (c(t) - x), so a step of the scheme moves the mean x of the mass by
    dt k (c(t_n) - x): from x = c at t = 0 it trails the centre, which moves at speed v, by (v / k)(1 - (1 - k dt)^n).
    Read a level late, U would leave it (1 - k dt) times as far behind. The other axis's well stands."""
    d, n = (2, 21) if path.startswith("2-D") else (1, 41)
    k, nt, T = 5.0, 40, 2.0
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=0.02),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)] * d, Nx_points=[n] * d, boundary_conditions=no_flux_bc(d)),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=T),
        Nt=nt,
    )
    t = np.linspace(0.0, T, nt + 1)
    centre = 0.2 + 0.3 * t
    axes = np.meshgrid(*[np.linspace(0.0, 1.0, n)] * d, indexing="ij")
    rest = sum((a - 0.5) ** 2 for a in axes[1:])
    if path.endswith("drift"):
        middle = [0.5] * (d - 1)
        b = [np.stack([k * (c - a) for c, a in zip([c0, *middle], axes, strict=True)], axis=-1) for c0 in centre]
        drift = {"drift_field": np.stack(b)}
    else:
        drift = {"potential_field": np.stack([0.5 * k * ((axes[0] - c) ** 2 + rest) for c in centre])}
    solver = FPParticleSolver(problem, num_particles=5000, seed=0)
    if path == "GPU":
        pytest.importorskip("torch")
        from mfgarchon.backends.torch_backend import TorchBackend

        solver.backend = TorchBackend(device="cpu")
    solver.solve_fp_system(np.exp(-200.0 * ((axes[0] - 0.2) ** 2 + rest)), show_progress=False, **drift)
    mean = np.array([np.asarray(p, dtype=float).reshape(-1, d)[:, 0].mean() for p in solver.M_particles_trajectory])
    lag = 0.3 / k * (1.0 - (1.0 - k * T / nt) ** np.arange(nt + 1))
    np.testing.assert_allclose(mean, centre - lag, rtol=0, atol=0.005)
