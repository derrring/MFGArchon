"""An array over time that a solver is handed has the problem's Nt + 1 levels. One with another number of levels was
solved over another horizon, or read by its first rows. FP-FDM's are in `test_fp_fdm_exact_solutions.py`."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fem import FPFEMSolver, HJBFEMSolver
from mfgarchon.alg.numerical.fp_solvers import FPFVMSolver, FPParticleSolver, FPSLSolver
from mfgarchon.alg.numerical.gfdm_components import TaylorLeastSquares
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver, HJBGFDMSolver, HJBSemiLagrangianSolver
from mfgarchon.alg.numerical.network_solvers.fp_network import FPNetworkSolver
from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver, NetworkPolicyIterationHJBSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.extensions.topology import NetworkHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.graph.network_geometry import GridNetwork
from mfgarchon.geometry.meshes.mesh_1d import Mesh1D

pytestmark = pytest.mark.filterwarnings("ignore")

NT, N = 4, 9
NODES = np.linspace(0.0, 1.0, N)


def _problem(where):
    hamiltonian = NetworkHamiltonian() if where == "network" else SeparableHamiltonian(QuadraticControlCost())
    if where == "network":
        domain = GridNetwork(3, 3)
        domain.create_network()
    elif where == "mesh":
        domain = Mesh1D(bounds=(0.0, 1.0), num_elements=N - 1)
        domain.generate_mesh()
        domain.boundary_conditions = no_flux_bc(dimension=1)
    else:
        domain = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[N], boundary_conditions=no_flux_bc(dimension=1))
    return MFGProblem(
        model=Model(hamiltonian=hamiltonian, volatility=0.3),
        domain=domain,
        conditions=Conditions(m_initial=lambda x: 1.0 / N, u_terminal=lambda x: 0.0, T=0.2),
        Nt=NT,
    )


def _particles(problem):
    return FPParticleSolver(problem, num_particles=200, seed=0)


def _points(problem):
    return HJBGFDMSolver(problem, collocation_points=NODES[:, None], stencil=TaylorLeastSquares(k_neighbors=5))


#: where, the solver, and the argument
FP = [
    ("grid", FPFVMSolver, "potential_field"),
    ("grid", FPFVMSolver, "drift_field"),
    ("grid", FPSLSolver, "potential_field"),
    ("grid", _particles, "potential_field"),
    ("mesh", FPFEMSolver, "potential_field"),
    ("network", FPNetworkSolver, "potential_field"),
]
HJB = [
    ("grid", HJBFDMSolver, "M_density"),
    ("grid", HJBFDMSolver, "cross_density"),
    ("grid", HJBSemiLagrangianSolver, "M_density"),
    ("grid", _points, "M_density"),
    ("mesh", HJBFEMSolver, "M_density"),
    ("mesh", HJBFEMSolver, "U_coupling_prev"),
    ("network", NetworkHJBSolver, "M_density"),
    ("network", NetworkPolicyIterationHJBSolver, "M_density"),
]


@pytest.mark.parametrize(
    ("where", "make", "argument"), FP + HJB, ids=lambda part: getattr(part, "__name__", str(part)).strip("_")
)
def test_another_number_of_levels_is_refused(where, make, argument):
    solver = make(_problem(where))

    def solve(levels):
        given = {argument: np.ones((levels, N))}
        if (where, make, argument) in FP:
            return solver.solve_fp_system(np.full(N, 1 / N), **given)
        right = np.ones((NT + 1, N))
        given = {"M_density": right, "U_terminal": np.zeros(N), "U_coupling_prev": right} | given
        if argument == "U_coupling_prev":
            given["use_newton"] = False  # the one branch that reads it
        return solver.solve_hjb_system(**given)

    assert len(solve(NT + 1)) == NT + 1
    for levels in (NT, NT + 2, 2 * NT + 1):
        with pytest.raises(ValueError, match=rf"{argument}.*\b{levels}\b"):
            solve(levels)
