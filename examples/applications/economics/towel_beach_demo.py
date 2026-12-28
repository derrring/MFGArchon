"""
Towel on the beach: how a crowd shares a place that everyone wants.

Agents choose where to lie on a beach [0, L]. They want to be near the ice cream stall at x_s and dislike a crowd:

    running cost   ½ α² + |x - x_s| + λ log m(x)
                   walking   distance   crowding

    -∂u/∂t + ½ (∂u/∂x)² - (σ²/2) ∂²u/∂x² = |x - x_s| + λ log m
     ∂m/∂t - ∂/∂x (m ∂u/∂x) - (σ²/2) ∂²m/∂x² = 0

What to expect. In a crowd at rest without noise nobody gains by moving, so |x - x_s| + λ log m is the same wherever
there is anyone, and

    m(x) = C exp(-|x - x_s| / λ).

The crowd peaks at the stall for every λ > 0: a higher crowd aversion λ flattens the peak and never turns it into a
hole. The noise rounds the tip. The script solves for three values of λ and draws this curve beside each solution.

The Hamiltonian is a class of its own here, since the cost depends on the place and on the density:
H(x, p, m) = ½ p² - |x - x_s| - λ log m.

    python examples/applications/economics/towel_beach_demo.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import HamiltonianBase
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "applications"
BEACH_LENGTH = 10.0
STALL = 5.0
CROWD_AVERSIONS = (0.5, 1.0, 2.0)


class TowelBeachHamiltonian(HamiltonianBase):
    """H(x, p, m) = ½ p² - |x - x_s| - λ log m."""

    def __init__(self, stall: float, crowd_aversion: float):
        super().__init__()
        self.stall = stall
        self.crowd_aversion = crowd_aversion

    def __call__(self, t, x, p, m):
        """One number per point: p has shape (d,) or (N, d), m is a number or has shape (N,)."""
        return 0.5 * np.sum(np.square(p), axis=-1) - np.abs(x[0] - self.stall) - self.crowd_aversion * np.log(m)

    def dp(self, t, x, p, m):
        """dH/dp = p."""
        return p


def create_problem(crowd_aversion: float) -> MFGProblem:
    """A crowd of mass 1 that starts evenly spread, with no terminal cost."""
    beach = TensorProductGrid(
        bounds=[(0.0, BEACH_LENGTH)], Nx_points=[101], boundary_conditions=no_flux_bc(dimension=1)
    )
    conditions = Conditions(
        u_terminal=lambda x: 0.0 * x[0],
        m_initial=lambda x: 1.0 / BEACH_LENGTH + 0.0 * x[0],
        T=5.0,
    )
    model = Model(hamiltonian=TowelBeachHamiltonian(STALL, crowd_aversion), volatility=0.3)
    return MFGProblem(model=model, domain=beach, conditions=conditions, Nt=50)


def main() -> None:
    _, axes = plt.subplots(1, len(CROWD_AVERSIONS), figsize=(15, 4), sharey=True)
    peaks = []
    print(
        f"\n{'lambda':<8} {'sweeps':<7} {'mass at t = T':<14} {'densest place':<14} {'density there':<14} {'curve at rest'}"
    )
    for ax, crowd_aversion in zip(axes, CROWD_AVERSIONS, strict=True):
        problem = create_problem(crowd_aversion)
        result = problem.solve(max_iterations=200, tolerance=1e-4, verbose=False)
        assert result.converged

        beach = problem.geometry
        x = beach.coordinates[0]
        m = result.M[problem.Nt // 2]  # Halfway: away from the even start and from the free end
        at_rest = np.exp(-np.abs(x - STALL) / crowd_aversion)
        at_rest /= beach.integrate(at_rest)
        peaks.append(m.max())
        assert x[m.argmax()] == STALL
        print(
            f"{crowd_aversion:<8} {result.iterations:<7} {beach.integrate(result.M[-1]):<14.10f} "
            f"{x[m.argmax()]:<14.1f} {m.max():<14.3f} {at_rest.max():.3f}"
        )

        ax.plot(x, m, label="solution at t = T/2")
        ax.plot(x, at_rest, "k--", linewidth=1, label="at rest, without noise")
        ax.axvline(STALL, color="orange", linestyle=":", label="stall")
        ax.set_title(f"lambda = {crowd_aversion}")
        ax.set_xlabel("x")
        ax.legend()
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("m")
    plt.tight_layout()

    assert peaks == sorted(peaks, reverse=True)
    print("\nThe crowd is densest at the stall for each lambda, and flatter the more it dislikes itself.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "towel_beach_demo.png"
    plt.savefig(output_path, dpi=150)
    print(f"Saved: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
