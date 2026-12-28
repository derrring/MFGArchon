"""
Noise that is stronger along a corridor than across it: a diagonal volatility matrix.

Each agent moves as dX = α dt + Σ dW with Σ = diag(σ_x, σ_y), so the equations carry A = ΣΣᵀ = diag(σ_x², σ_y²):

    -∂u/∂t + ½|∇u|² - ½ (σ_x² ∂²u/∂x² + σ_y² ∂²u/∂y²) = λ m
     ∂m/∂t - ∇·(m ∇u) - ½ (σ_x² ∂²m/∂x² + σ_y² ∂²m/∂y²) = 0

``Model`` takes Σ itself, not A: ``volatility=np.diag([σ_x, σ_y])`` with ``volatility_kind="tensor"``. The same crowd is
solved once more with a scalar volatility, the noise equal in both directions, and the final spreads are compared.

    python examples/basic/diagonal_tensor_mfg.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "basic"
SIGMA_X, SIGMA_Y = 0.3, 0.1  # Along the corridor and across it
SIGMA_EQUAL = 0.2
CROWD_AVERSION = 0.2


def create_problem(**volatility) -> MFGProblem:
    """A crowd at the left of the corridor [0, 1] x [0, 0.6] that wants to be at (0.7, 0.3) at the end."""
    corridor = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 0.6)], Nx_points=[31, 19], boundary_conditions=no_flux_bc(dimension=2)
    )
    hamiltonian = SeparableHamiltonian(
        control_cost=QuadraticControlCost(control_cost=1.0),
        coupling=lambda m: CROWD_AVERSION * m,
        coupling_dm=lambda m: CROWD_AVERSION,
    )

    def gaussian(x):
        return np.exp(-50 * ((x[0] - 0.3) ** 2 + (x[1] - 0.3) ** 2))

    mass = corridor.integrate(gaussian(corridor.meshgrid()))
    conditions = Conditions(
        u_terminal=lambda x: (x[0] - 0.7) ** 2 + (x[1] - 0.3) ** 2,
        m_initial=lambda x: gaussian(x) / mass,
        T=0.5,
    )
    model = Model(hamiltonian=hamiltonian, **volatility)
    return MFGProblem(model=model, domain=corridor, conditions=conditions, Nt=20)


def spread(grid: TensorProductGrid, m: np.ndarray) -> tuple[float, float]:
    """The standard deviation of the density along each axis."""
    deviations = []
    for coordinate in grid.meshgrid():
        mean = grid.integrate(m * coordinate)
        deviations.append(float(np.sqrt(grid.integrate(m * (coordinate - mean) ** 2))))
    return deviations[0], deviations[1]


def main() -> None:
    problems = {
        f"diag({SIGMA_X}, {SIGMA_Y})": create_problem(volatility=np.diag([SIGMA_X, SIGMA_Y]), volatility_kind="tensor"),
        f"{SIGMA_EQUAL} in both": create_problem(volatility=SIGMA_EQUAL),
    }

    results, spreads = {}, {}
    print(f"\n{'volatility':<16} {'sweeps':<7} {'mass at t = T':<14} {'spread in x':<12} {'spread in y'}")
    for name, problem in problems.items():
        result = problem.solve(verbose=False)
        assert result.converged
        grid = problem.geometry
        results[name], spreads[name] = result, spread(grid, result.M[-1])
        print(
            f"{name:<16} {result.iterations:<7} {grid.integrate(result.M[-1]):<14.10f} "
            f"{spreads[name][0]:<12.4f} {spreads[name][1]:.4f}"
        )

    tensor, equal = spreads.values()
    assert tensor[0] > equal[0]
    assert tensor[1] < equal[1]
    print("\nThe diagonal matrix leaves the crowd wider along the corridor and narrower across it.")

    fig, axes = plt.subplots(len(results), 3, figsize=(15, 6), layout="constrained")
    for row, (name, result) in zip(axes, results.items(), strict=True):
        problem = problems[name]
        X, Y = problem.geometry.meshgrid()
        for ax, n in zip(row, (0, problem.Nt // 2, problem.Nt), strict=True):
            fig.colorbar(ax.contourf(X, Y, result.M[n], levels=20, cmap="viridis"), ax=ax)
            ax.set_title(f"m at t = {n * problem.dt:.2f}, volatility {name}")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_aspect("equal")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "diagonal_tensor_mfg.png"
    plt.savefig(output_path, dpi=150)
    print(f"Saved: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
