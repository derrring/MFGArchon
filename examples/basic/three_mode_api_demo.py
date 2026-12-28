"""
Three ways to choose the solvers of a coupled solve.

- Auto:   ``problem.solve()``                              the library picks the scheme from the domain
- Safe:   ``problem.solve(scheme=...)``                    you name a scheme, the library builds both halves for it
- Expert: ``problem.solve(hjb_solver=..., fp_solver=...)`` you build both halves, each with its own settings

On a ``TensorProductGrid`` the automatic choice is the upwind finite-difference pair. This script reaches that pair in
all three ways and checks that the solutions are the same. docs/user/numerical_methods.md says what each scheme is for.

    python examples/basic/three_mode_api_demo.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.types import NumericalScheme

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "basic"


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

    results = {
        "Auto": problem.solve(verbose=False),
        "Safe": problem.solve(scheme=NumericalScheme.FDM_UPWIND, verbose=False),
        "Expert": problem.solve(hjb_solver=HJBFDMSolver(problem), fp_solver=FPFDMSolver(problem), verbose=False),
    }

    grid = problem.geometry
    print(f"\n{'mode':<8} {'converged':<10} {'sweeps':<7} {'mass at t = 0':<14} {'mass at t = T'}")
    for mode, result in results.items():
        assert result.converged
        first, last = grid.integrate(result.M[0]), grid.integrate(result.M[-1])
        print(f"{mode:<8} {result.converged!s:<10} {result.iterations:<7} {first:<14.10f} {last:.10f}")

    auto = results["Auto"]
    for mode in ("Safe", "Expert"):
        assert np.array_equal(results[mode].U, auto.U)
        assert np.array_equal(results[mode].M, auto.M)
    print("\nThe three solutions are the same, number for number: three routes to one solver pair.")
    print("On another domain the automatic choice is another pair: on a Mesh2D it is finite elements.")

    x = grid.coordinates[0]
    t = np.linspace(0.0, problem.T, problem.Nt + 1)
    _, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, values, name in ((axes[0], auto.U, "u(t, x)"), (axes[1], auto.M, "m(t, x)")):
        for n in (0, problem.Nt // 2, problem.Nt):
            ax.plot(x, values[n], label=f"t = {t[n]:.1f}")
        ax.set_xlabel("x")
        ax.set_ylabel(name)
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "three_mode_api_demo.png"
    plt.savefig(output_path, dpi=150)
    print(f"Saved: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
