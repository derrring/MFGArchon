"""
Save a solution to an HDF5 file and read it back.

``result.save_hdf5(path)`` writes U, M, the convergence history and the solve's verdict, compressed. The grid's
coordinates are written only when they are given. ``SolverResult.load_hdf5(path)`` reads the file back into a result.

    python examples/basic/utilities/hdf5_save_load_demo.py
"""

from pathlib import Path

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.utils.io.hdf5_utils import get_hdf5_info
from mfgarchon.utils.solver_result import SolverResult

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "basic"


def create_problem() -> MFGProblem:
    """A crowd that dislikes density and wants to be at x = 0.5 at the end."""
    domain = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[41], boundary_conditions=no_flux_bc(dimension=1))
    hamiltonian = SeparableHamiltonian(
        control_cost=QuadraticControlCost(control_cost=1.0),
        coupling=lambda m: 0.5 * m,
        coupling_dm=lambda m: 0.5,
    )

    def gaussian(x):
        return np.exp(-50 * (x[0] - 0.5) ** 2)

    mass = domain.integrate(gaussian(domain.meshgrid()))
    conditions = Conditions(
        u_terminal=lambda x: (x[0] - 0.5) ** 2,
        m_initial=lambda x: gaussian(x) / mass,
        T=1.0,
    )
    return MFGProblem(model=Model(hamiltonian=hamiltonian, volatility=0.2), domain=domain, conditions=conditions, Nt=20)


def main() -> None:
    problem = create_problem()
    result = problem.solve(verbose=False)
    assert result.converged

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "hdf5_demo_solution.h5"
    result.save_hdf5(
        path,
        x_grid=problem.geometry.coordinates[0],
        t_grid=np.linspace(0.0, problem.T, problem.Nt + 1),
    )
    print(f"\nSaved: {path} ({path.stat().st_size / 1024:.0f} KB)")

    print("What the file holds, without loading the arrays:")
    for name, value in get_hdf5_info(path).items():
        print(f"  {name}: {value}")

    loaded = SolverResult.load_hdf5(path)
    assert np.array_equal(loaded.U, result.U)
    assert np.array_equal(loaded.M, result.M)
    assert loaded.converged == result.converged
    assert loaded.iterations == result.iterations
    print(f"\nLoaded: {loaded}")
    print("U and M are the arrays that were saved, number for number.")


if __name__ == "__main__":
    main()
