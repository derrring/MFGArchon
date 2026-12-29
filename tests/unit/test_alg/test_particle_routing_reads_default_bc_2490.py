"""Walls that ``default_bc`` makes absorbing absorb the particles, whatever the segments say (#2490)."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPParticleSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions, no_flux_bc


@pytest.mark.parametrize(
    "segments",
    [[], [BCSegment(name="wall", bc_type=BCType.REFLECTING, value=0.0, boundary="x_min")]],
    ids=["no segment", "a reflecting x_min"],
)
def test_walls_that_default_bc_makes_absorbing_absorb(segments):
    """x_max is governed by the default. Read by the segments alone, the BC would go down the path that only reflects.
    The particles start in [0.8, 0.95] and drift right at speed 3 for t = 0.2: every one leaves."""
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=0.05),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[41], boundary_conditions=no_flux_bc(1)),
        conditions=Conditions(u_terminal=lambda x: 0.0, m_initial=lambda x: 1.0, T=0.2),
        Nt=5,
    )
    bc = BoundaryConditions(segments=segments, dimension=1, default_bc=BCType.DIRICHLET)
    solver = FPParticleSolver(problem, num_particles=200, seed=0, boundary_conditions=bc)
    solver.solve_fp_system(
        initial_particles=np.random.default_rng(0).uniform(0.8, 0.95, (200, 1)),
        drift_field=lambda t, x, m: np.full(np.shape(x[0]), 3.0),
        drift_needs_density=False,
        show_progress=False,
    )
    assert solver.total_absorbed == 200
