"""The GPU particle path refuses what its loop cannot do, instead of returning the density of another problem (#1910).

Its steps fold or wrap at the two ends of the grid, so an absorbing wall would reflect and an obstacle would be crossed.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import dirichlet_bc, no_flux_bc
from mfgarchon.geometry.implicit import DifferenceDomain, Hyperrectangle


@pytest.mark.parametrize(
    ("bc", "domain", "named"),
    [
        (dirichlet_bc(0.0, dimension=1), None, "absorbing"),
        (
            no_flux_bc(dimension=1),
            DifferenceDomain(Hyperrectangle(np.array([[0.0, 1.0]])), Hyperrectangle(np.array([[0.4, 0.6]]))),
            "implicit_domain",
        ),
    ],
    ids=["an absorbing wall", "an obstacle"],
)
def test_the_gpu_path_refuses_what_its_loop_cannot_do(bc, domain, named):
    pytest.importorskip("torch")
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=0.15),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[41], boundary_conditions=bc),
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.5),
        Nt=15,
    )
    solver = FPParticleSolver(problem, num_particles=2000, seed=0, backend="torch", implicit_domain=domain)
    x = np.linspace(0.0, 1.0, 41)
    with pytest.raises(NotImplementedError, match=named):
        solver.solve_fp_system(np.exp(-200 * (x - 0.2) ** 2), potential_field=np.zeros((16, 41)))
