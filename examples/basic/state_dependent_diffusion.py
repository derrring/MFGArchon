"""
A volatility that varies with the place or with the crowd.

``Model(volatility=...)`` takes a function ``(t, x, m)``. It returns σ, the volatility of dX = α dt + σ dW, and not the
diffusion σ²/2. Three crowds, equal but for their noise:

    σ = 0.2                    the same everywhere
    σ = 0.1 + 0.2 x            the noise grows from left to right
    σ = 0.05 + 0.2 / (1 + m)   the noise falls where the crowd is dense

Both equations use it: ½ σ² ∂²u/∂x² in the value function's, ½ ∂²(σ² m)/∂x² in the density's.

A limit: the density's step reads σ at the density it starts from. With a σ that falls as m grows, as here, that is
stable. With a σ that grows with m, such as σ = c m, it is stable only for Δt up to about Δx²/σ², and beyond that the
density oscillates in time while the solve still reports ``converged=True`` (#3224). Check such a solve with a larger Nt.

    python examples/basic/state_dependent_diffusion.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "basic"
VOLATILITIES = {
    "0.2": 0.2,
    "0.1 + 0.2 x": lambda t, x, m: 0.1 + 0.2 * x[0],
    "0.05 + 0.2/(1 + m)": lambda t, x, m: 0.05 + 0.2 / (1.0 + m),
}


def create_problem(volatility) -> MFGProblem:
    """A crowd that dislikes density and wants to be at x = 0.5 at the end."""
    domain = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[51], boundary_conditions=no_flux_bc(dimension=1))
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
    return MFGProblem(
        model=Model(hamiltonian=hamiltonian, volatility=volatility), domain=domain, conditions=conditions, Nt=50
    )


def main() -> None:
    _, axes = plt.subplots(1, 2, figsize=(12, 4))
    print(f"\n{'volatility':<20} {'sweeps':<7} {'mass at t = T':<14} {'m(T) at x = 0':<14} {'m(T) at x = 1'}")
    for name, volatility in VOLATILITIES.items():
        problem = create_problem(volatility)
        result = problem.solve(verbose=False)
        assert result.converged
        grid, m_T = problem.geometry, result.M[-1]
        print(f"{name:<20} {result.iterations:<7} {grid.integrate(m_T):<14.10f} {m_T[0]:<14.4f} {m_T[-1]:.4f}")
        axes[0].plot(grid.coordinates[0], m_T, label=f"sigma = {name}")
        axes[1].plot(grid.coordinates[0], result.U[0], label=f"sigma = {name}")
        if name == "0.1 + 0.2 x":
            assert m_T[-1] > m_T[0]
    print("\nWhere the noise grows to the right, more of the crowd ends at the right wall than at the left one.")

    for ax, label in ((axes[0], "m(T, x)"), (axes[1], "u(0, x)")):
        ax.set_xlabel("x")
        ax.set_ylabel(label)
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "state_dependent_diffusion.png"
    plt.savefig(output_path, dpi=150)
    print(f"Saved: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
