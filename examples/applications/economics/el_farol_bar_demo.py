"""
El Farol Bar Problem: Discrete State Mean Field Game.

This example demonstrates the classic coordination game in MFG theory, where agents
decide whether to attend a bar based on expected attendance. The bar is enjoyable
only if attendance is below a threshold (60%), creating a self-referential paradox.

Mathematical Formulation:
    States: {0 = home, 1 = bar}, the two nodes of a network with one edge.
    Population fraction at bar: m₁(t) ∈ [0,1], with m₀ + m₁ = 1.

    The network MFG of `NetworkHamiltonian` (docs/user/tutorial_network_mfg.md), on that graph:
        -du_i/dt - D (Δ_G u)_i + H_i(t, u, m) = 0,   u(T) = 0,
        H_i = ½ max(u_i - u_j, 0)² - V_i - f_i(m),   j the other node,
    and the Fokker-Planck equation forward from m(0) = (½, ½), along the rates max(u_i - u_j, 0), with D = σ²/2
    and σ = VOLATILITY = 1.0.

    Payoff at the bar, entering as f₁(m) = -payoff(m₁), and f₀ = 0:
        payoff(m₁) = G if m₁ < m_threshold (good time)
                     B if m₁ ≥ m_threshold (bad time),
    smoothed by a logistic step of width STEP_WIDTH = 0.05.

    The equilibrium is reached by fictitious play over the two network solvers (`solve_equilibrium`): each sweep solves
    the HJB equation against the averaged density M, then the FP equation along that value's rates, the best response
    BR, and averages M with BR at weight 1/(k+1). It stops when max|BR - M| < 1e-4. The bar's cost rises with its
    attendance, so the coupling is monotone in the Lasry-Lions sense. Under monotonicity a density and its best
    response lie on opposite sides of the equilibrium (Yu, Cheng, Liu and Zhao, "Convergence analysis and acceleration
    of fictitious play for general mean-field games via the best response", arXiv:2411.07989, Prop. 3.11, stated there
    on a continuous state space), and the steep step makes the best response jump: a damped Picard loop with a fixed
    weight of 0.2 or 0.6 does not settle here. A fixed weight small enough does
    settle, as Yu et al. prove under their assumptions (Thm. 3.19), in far more sweeps. For fictitious play as run
    here, weight 1/(k+1), they bound the best response's gain by O(1/k) (Thm. 3.19, eq. (76) with alpha = 1, stated
    on the torus under their assumptions); for its continuous-time process on a monotone finite-state MFG the
    exploitability decays as O(1/t) (Perrin, Perolat, Lauriere,
    Geist, Elie and Pietquin, "Fictitious Play for Mean Field Games: Continuous Time Analysis and Applications",
    arXiv:2007.03458, Thm. 1). The equilibrium attendance settles near the threshold.

Key Features:
    - Discrete state space (binary choice)
    - Threshold-based payoff with phase transition
    - The equilibrium reached by fictitious play over the two network solvers

References:
    - Arthur, W. B. (1994). "Inductive reasoning and bounded rationality."
    - Lasry & Lions (2007): Mean field games

Example Usage:
    python examples/applications/economics/el_farol_bar_demo.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.network_solvers.fp_network import FPNetworkSolver
from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver
from mfgarchon.extensions.topology import NetworkHamiltonian
from mfgarchon.geometry.graph.network_geometry import CustomNetwork
from mfgarchon.utils.mfg_logging import configure_research_logging, get_logger

# Configure logging
configure_research_logging("el_farol_bar_demo", level="INFO")
logger = get_logger(__name__)

# Output directory
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "applications"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# sigma, whose D = sigma^2/2 both network solvers read, and the width of the payoff's smoothed step
VOLATILITY = 1.0
STEP_WIDTH = 0.05


def create_el_farol_problem(
    threshold: float = 0.6,
    good_payoff: float = 10.0,
    bad_payoff: float = -5.0,
    home_utility: float = 0.0,
    T: float = 10.0,
    Nt: int = 201,
    volatility: float = VOLATILITY,
) -> MFGProblem:
    """
    Create El Farol Bar MFG problem as 2-node network.

    Args:
        threshold: Attendance threshold for overcrowding (default 0.6 = 60%)
        good_payoff: Payoff when attendance < threshold
        bad_payoff: Payoff when attendance ≥ threshold
        home_utility: Utility of staying home (baseline)
        T: Time horizon
        Nt: Number of time steps
        volatility: σ, whose D = σ²/2 both network solvers read

    Returns:
        MFGProblem on a 2-node network (home, bar)
    """
    # Create 2-node network: home (0) <--> bar (1)
    network = CustomNetwork(np.array([[0.0, 1.0], [1.0, 0.0]]))
    network.create_network()

    def terminal_value_func(x: int) -> float:
        """Terminal cost (zero for both states)."""
        return 0.0

    def initial_density_func(x: int) -> float:
        """Start with 50% home, 50% bar."""
        return 0.5

    def node_potential_func(t: float, node: int) -> float:
        """Running cost at each node (before interaction)."""
        if node == 0:  # Home
            return -home_utility  # Negative utility = positive cost
        else:  # Bar
            return 0.0  # Base cost for being at bar

    def node_interaction_func(t: float, node: int, m: np.ndarray) -> float:
        """
        Interaction cost based on bar attendance.

        Args:
            node: Current node (0=home, 1=bar)
            m: Density distribution [m_home, m_bar]
            t: Current time

        Returns:
            Interaction cost (negative of payoff)
        """
        if node == 0:  # Home - no interaction
            return 0.0
        else:  # Bar - threshold-based payoff
            m_bar = m[1]  # Attendance fraction at bar

            # Smooth approximation of threshold function
            transition = 1.0 / (1.0 + np.exp(-(m_bar - threshold) / STEP_WIDTH))
            payoff = good_payoff - (good_payoff - bad_payoff) * transition

            return -payoff  # Cost = -payoff

    hamiltonian = NetworkHamiltonian(
        node_potential_func=node_potential_func, node_interaction_func=node_interaction_func
    )
    return MFGProblem(
        model=Model(hamiltonian=hamiltonian, volatility=volatility),
        domain=network,
        conditions=Conditions(m_initial=initial_density_func, u_terminal=terminal_value_func, T=T),
        Nt=Nt,
    )


def solve_equilibrium(problem: MFGProblem, max_iterations: int = 300, tolerance: float = 1e-4):
    """
    The MFG equilibrium by fictitious play. At sweep k, U is the HJB solution against the averaged density M, the best
    response BR is the FP solution along U's rates, and M is averaged with BR at weight 1/(k+1). The value is not
    averaged: the HJB solve reads M alone.

    The coupling iterators do not take a network yet (#2568), so the loop is written here.

    Returns:
        (U, M, iterations, residual_history), each residual max|BR - M| at a sweep, and U the value against the M
        returned.

    Raises:
        RuntimeError: if max|BR - M| is not below ``tolerance`` within ``max_iterations`` sweeps.
    """
    # The HJB's ODE tolerance bounds how fast max|BR - M| falls: at its default, 1e-6, the residual slows and wanders
    # near the stopping tolerance, and at 1e-10 it falls as 1/k
    hjb = NetworkHJBSolver(problem, tolerance=1e-10)
    fp = FPNetworkSolver(problem, scheme="implicit")
    m_0 = np.ravel(problem.get_m_initial())
    u_T = np.ravel(problem.get_u_terminal())
    M = np.tile(m_0, (problem.Nt + 1, 1))
    residual_history = []
    for iteration in range(1, max_iterations + 1):
        U = hjb.solve_hjb_system(M_density=M, U_terminal=u_T)
        best_response = fp.solve_fp_system(m_0, potential_field=U, show_progress=False)
        residual_history.append(float(np.max(np.abs(best_response - M))))
        if residual_history[-1] < tolerance:
            return U, M, iteration, residual_history
        weight = 1.0 / (iteration + 1)
        M = weight * best_response + (1.0 - weight) * M
    raise RuntimeError(
        f"Fictitious play did not converge in {max_iterations} sweeps: the last max|BR - M| is "
        f"{residual_history[-1]:.2e}, above {tolerance:.0e}."
    )


def plot_results(t_grid, m_bar, u_home, u_bar, threshold=0.6):
    """
    Visualize El Farol Bar dynamics.

    Args:
        t_grid: Time grid
        m_bar: Bar attendance trajectory m(t)
        u_home: Value function for staying home
        u_bar: Value function for going to bar
        threshold: Overcrowding threshold
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1: Bar attendance over time
    ax = axes[0, 0]
    ax.plot(t_grid, m_bar, "b-", linewidth=2, label="Bar attendance m(t)")
    ax.axhline(threshold, color="r", linestyle="--", linewidth=1.5, label=f"Threshold ({threshold})")
    ax.fill_between(t_grid, 0, threshold, alpha=0.2, color="green", label="Good (uncrowded)")
    ax.fill_between(t_grid, threshold, 1, alpha=0.2, color="red", label="Bad (crowded)")
    ax.set_xlabel("Time t", fontsize=12)
    ax.set_ylabel("Attendance fraction", fontsize=12)
    ax.set_title("Bar Attendance Dynamics", fontsize=14, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])

    # Panel 2: Value functions
    ax = axes[0, 1]
    ax.plot(t_grid, u_home, "g-", linewidth=2, label="u₀(t) [home]")
    ax.plot(t_grid, u_bar, "b-", linewidth=2, label="u₁(t) [bar]")
    ax.set_xlabel("Time t", fontsize=12)
    ax.set_ylabel("Value function", fontsize=12)
    ax.set_title("Optimal Values: Home vs Bar", fontsize=14, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    # Panel 3: Value difference (decision signal). The values are costs, so the state with the lower one is preferred.
    ax = axes[1, 0]
    value_diff = u_bar - u_home
    ax.plot(t_grid, value_diff, "purple", linewidth=2)
    ax.axhline(0, color="k", linestyle="-", linewidth=0.8)
    ax.fill_between(t_grid, 0, value_diff, where=(value_diff > 0), alpha=0.3, color="green", label="Home preferred")
    ax.fill_between(t_grid, value_diff, 0, where=(value_diff < 0), alpha=0.3, color="blue", label="Bar preferred")
    ax.set_xlabel("Time t", fontsize=12)
    ax.set_ylabel("u₁ - u₀", fontsize=12)
    ax.set_title("Decision Signal: Bar vs Home", fontsize=14, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    # Panel 4: Phase diagram (attendance vs value difference)
    ax = axes[1, 1]
    sc = ax.scatter(m_bar, value_diff, c=t_grid, cmap="viridis", s=20, alpha=0.7)
    ax.axvline(threshold, color="r", linestyle="--", linewidth=1.5, label="Threshold")
    ax.axhline(0, color="k", linestyle="-", linewidth=0.8)
    ax.set_xlabel("Bar attendance m(t)", fontsize=12)
    ax.set_ylabel("Value difference u₁ - u₀", fontsize=12)
    ax.set_title("Phase Portrait", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Time", fontsize=10)

    plt.tight_layout()
    return fig


def main():
    """
    Solve El Farol Bar problem and visualize results.
    """
    logger.info("=" * 70)
    logger.info("El Farol Bar Problem: Discrete State Mean Field Game")
    logger.info("=" * 70)

    # Create problem
    logger.info("\n[1/3] Creating El Farol Bar problem...")
    problem = create_el_farol_problem(
        threshold=0.6,  # 60% capacity
        good_payoff=10.0,
        bad_payoff=-5.0,
        home_utility=0.0,
        T=10.0,
        Nt=201,
    )

    logger.info(f"  Time horizon: T = {problem.T}")
    logger.info("  Attendance threshold: 60%")
    logger.info("  Payoff: 10.0 (good) vs -5.0 (bad)")
    logger.info("  Network: 2 nodes (home <--> bar)")

    # Solve by fictitious play over the two network solvers
    logger.info("\n[2/3] Solving MFG system...")
    U, M, iterations, residuals = solve_equilibrium(problem, max_iterations=300, tolerance=1e-4)

    logger.info(f"  Sweeps: {iterations}")
    logger.info(f"  Final max|BR - M|: {residuals[-1]:.2e}")

    # Extract trajectories
    t_grid = np.linspace(0, problem.T, problem.Nt + 1)
    m_bar = M[:, 1]  # Fraction at bar (node 1)
    u_home = U[:, 0]  # Value of home (node 0)
    u_bar = U[:, 1]  # Value of bar (node 1)

    # Summary statistics
    logger.info("\n[3/3] Analysis:")
    mean_attendance = np.mean(m_bar)
    time_above_threshold = np.mean(m_bar > 0.6)
    logger.info(f"  Mean attendance: {mean_attendance:.1%}")
    logger.info(f"  Time overcrowded: {time_above_threshold:.1%}")
    logger.info(f"  Attendance range: [{m_bar.min():.1%}, {m_bar.max():.1%}]")

    # Visualize
    logger.info("\nGenerating visualizations...")
    fig = plot_results(t_grid, m_bar, u_home, u_bar, threshold=0.6)

    output_path = OUTPUT_DIR / "el_farol_bar_dynamics.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info(f"  Saved: {output_path}")

    plt.show()

    logger.info("\n" + "=" * 70)
    logger.info("El Farol Bar Demo Complete!")
    logger.info("=" * 70)
    logger.info("\nAt the equilibrium:")
    logger.info(f"  Attendance goes from {m_bar[0]:.1%} at t = 0 to {m_bar[-1]:.1%} at t = T,")
    logger.info(f"  above the {0.6:.0%} threshold for {time_above_threshold:.1%} of the time steps.")


if __name__ == "__main__":
    main()
