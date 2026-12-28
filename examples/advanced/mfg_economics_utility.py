"""
Agents who maximise a utility: hand the library its negative.

The library minimises a cost, and it has no switch for the direction. An economist's agent maximises

    V(t, x) = max E[ ∫ ( -½ α² - c m ) dt + G(X_T) ],

which is the same problem as minimising the cost of the opposite sign, with u = -V:

    u(t, x) = min E[ ∫ ( ½ α² + c m ) dt - G(X_T) ].

So every utility changes sign once, where the problem is written, and the value function changes it back at the end:
``u_terminal = -G``, a disutility of crowding ``c m`` as the coupling ``+c m``, and ``V = -result.U``. Agents then climb
V: the best control is α* = -∂u/∂x = ∂V/∂x.

Forgetting the sign gives no error. It solves another problem, and the second solve shows which: the agents flee the
place that G rewards.

    python examples/advanced/mfg_economics_utility.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "advanced"
CROWDING = 0.2
START, BEST_PLACE = 0.4, 0.7


def terminal_utility(x):
    """G: being at x = 0.7 at the end is worth the most."""
    return -((x[0] - BEST_PLACE) ** 2)


def create_problem(u_terminal) -> MFGProblem:
    domain = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[51], boundary_conditions=no_flux_bc(dimension=1))
    hamiltonian = SeparableHamiltonian(
        control_cost=QuadraticControlCost(control_cost=1.0),
        coupling=lambda m: CROWDING * m,  # A cost, so a disutility enters with a plus sign
        coupling_dm=lambda m: CROWDING,
    )

    def gaussian(x):
        return np.exp(-100 * (x[0] - START) ** 2)

    mass = domain.integrate(gaussian(domain.meshgrid()))
    conditions = Conditions(u_terminal=u_terminal, m_initial=lambda x: gaussian(x) / mass, T=1.0)
    return MFGProblem(
        model=Model(hamiltonian=hamiltonian, volatility=0.15), domain=domain, conditions=conditions, Nt=50
    )


def main() -> None:
    problem = create_problem(u_terminal=lambda x: -terminal_utility(x))
    result = problem.solve(verbose=False)
    assert result.converged

    forgotten = create_problem(u_terminal=terminal_utility).solve(verbose=False)
    assert forgotten.converged

    grid = problem.geometry
    x = grid.coordinates[0]
    V = -result.U
    assert np.allclose(V[-1], terminal_utility((x,)))

    start = grid.integrate(x * result.M[0])
    end = grid.integrate(x * result.M[-1])
    end_forgotten = grid.integrate(x * forgotten.M[-1])
    assert end_forgotten < start < end
    print(f"\nThe best place is x = {BEST_PLACE}. The crowd's mean position starts at {start:.3f}.")
    print(f"  u_terminal = -G:                 it ends at {end:.3f}, nearer to the best place")
    print(f"  u_terminal = +G, sign forgotten: it ends at {end_forgotten:.3f}, further from it")

    _, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(x, V[0], label="V(0, x) = -u(0, x)")
    axes[0].plot(x, V[-1], label="V(T, x) = G(x)")
    axes[0].set_ylabel("value to an agent")
    axes[1].plot(x, result.M[0], "k--", label="t = 0")
    axes[1].plot(x, result.M[-1], label="t = T, u_terminal = -G")
    axes[1].plot(x, forgotten.M[-1], label="t = T, sign forgotten")
    axes[1].set_ylabel("m")
    for ax in axes:
        ax.axvline(BEST_PLACE, color="gray", linestyle=":")
        ax.set_xlabel("x")
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "mfg_economics_utility.png"
    plt.savefig(output_path, dpi=150)
    print(f"Saved: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
