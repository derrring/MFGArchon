"""
Three prices for moving: quadratic, capped, and fuel.

The control cost L(α) decides how an agent answers to the slope p = ∂u/∂x of the value function:

    quadratic   L = ½ α²                       α* = -p, proportional to the slope
    capped      L = ½ α²  with |α| ≤ 0.5       α* = -p, cut off at speed 0.5
    fuel (L1)   L = 0.3 |α|  with |α| ≤ 1      α* = -sign(p) where |p| > 0.3, and 0 elsewhere

Fuel is bang-bang: full speed or none. The best response then jumps when the slope crosses 0.3, and the sweeps of a
coupled game need not settle. ``regularize(epsilon)`` gives the cost's Moreau-Yosida regularization, whose response goes
from none to full speed over a slope of width epsilon. It is another cost, close to the first for a small epsilon.

    python examples/advanced/mfg_l1_control.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import BoundedControlCost, L1ControlCost, QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "advanced"
CONTROL_COSTS = {
    "quadratic": QuadraticControlCost(control_cost=1.0),
    "capped": BoundedControlCost(control_cost=1.0, max_control=0.5),
    "fuel": L1ControlCost(control_cost=0.3).regularize(0.1),
}


def create_problem(control_cost) -> MFGProblem:
    """A crowd at x = 0.2 that wants to be at x = 0.7 at the end and dislikes density a little."""
    domain = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[51], boundary_conditions=no_flux_bc(dimension=1))
    hamiltonian = SeparableHamiltonian(
        control_cost=control_cost,
        coupling=lambda m: 0.05 * m,
        coupling_dm=lambda m: 0.05,
    )

    def gaussian(x):
        return np.exp(-100 * (x[0] - 0.2) ** 2)

    mass = domain.integrate(gaussian(domain.meshgrid()))
    conditions = Conditions(
        u_terminal=lambda x: 2 * (x[0] - 0.7) ** 2,
        m_initial=lambda x: gaussian(x) / mass,
        T=1.0,
    )
    return MFGProblem(model=Model(hamiltonian=hamiltonian, volatility=0.1), domain=domain, conditions=conditions, Nt=50)


def main() -> None:
    _, axes = plt.subplots(1, 3, figsize=(16, 4))
    print(
        f"\n{'cost':<10} {'sweeps':<7} {'mass at t = T':<14} {'mean position at t = T':<23} {'highest speed at t = 0'}"
    )
    for name, cost in CONTROL_COSTS.items():
        problem = create_problem(cost)
        result = problem.solve(verbose=False)
        assert result.converged
        grid = problem.geometry
        x = grid.coordinates[0]
        slope = np.gradient(result.U[0], x)
        speed = cost.optimal_control(slope[:, np.newaxis])[:, 0]
        mean = grid.integrate(x * result.M[-1])
        print(
            f"{name:<10} {result.iterations:<7} {grid.integrate(result.M[-1]):<14.10f} {mean:<23.3f} "
            f"{np.abs(speed).max():.3f}"
        )

        p = np.linspace(-1.5, 1.5, 301)
        axes[0].plot(p, cost.optimal_control(p[:, np.newaxis])[:, 0], label=name)
        axes[1].plot(x, speed, label=name)
        axes[2].plot(x, result.M[-1], label=name)

    for ax, x_label, y_label in (
        (axes[0], "slope p", "optimal control"),
        (axes[1], "x", "control at t = 0"),
        (axes[2], "x", "m(T, x)"),
    ):
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "mfg_l1_control.png"
    plt.savefig(output_path, dpi=150)
    print(f"Saved: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
