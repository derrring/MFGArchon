"""#3252: the density FP-FDM returns for a volatility that grows with it, against an exact solution."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

pytestmark = pytest.mark.filterwarnings("ignore:initial density mass")

#: The radius of the density's support at t = 0 and at t = 1, inside a domain of half width 0.5
R_0, R_1 = 0.25, 0.42


def _barenblatt(x, r):
    """The solution of mass 1 of m_t = (c^2/2) (m^3)_xx (Barenblatt), where r^4 grows at the rate 24 c^2 / pi^2."""
    return 2.0 / (np.pi * r) * np.sqrt(np.maximum(1.0 - (np.asarray(x) - 0.5) ** 2 / r**2, 0.0))


def test_a_volatility_that_grows_with_the_density_gives_barenblatts_solution():
    """The time step is far above dx^2 / sigma^2, where a step that reads sigma at the density it starts from is
    unstable: it returns a wrong density of the right mass, at an L1 distance of 0.4 from the exact one."""
    c = np.pi * np.sqrt((R_1**4 - R_0**4) / 24.0)
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0)), volatility=lambda t, x, m: c * m),
        domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[51], boundary_conditions=no_flux_bc(dimension=1)),
        conditions=Conditions(m_initial=lambda x: _barenblatt(x[0], R_0), u_terminal=lambda x: 0.0 * x[0], T=1.0),
        Nt=25,
    )
    x = np.linspace(0.0, 1.0, 51)
    at_T = FPFDMSolver(problem).solve_fp_system(_barenblatt(x, R_0))[-1]
    assert np.abs(at_T - _barenblatt(x, R_1)).sum() / 50 < 0.05
