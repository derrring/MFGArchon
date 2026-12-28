#!/usr/bin/env python3
"""
A mean field game on three networks, each solved with three pairs of solvers.

Agents start spread evenly over 25 nodes and walk along the edges until T = 1. The terminal cost is lower at a node with
more neighbours, so they are drawn to the hubs, and a running cost that grows with the density at a node keeps them
apart. On a network the control is the rate at which an agent leaves a node along each edge, and it is paid for by
half its square.

The networks have the same number of nodes and different graphs:

- a 5 x 5 grid, whose nodes have 2 to 4 neighbours;
- a random network (Erdos-Renyi), each edge drawn with the same probability;
- a scale-free network (Barabasi-Albert), whose few hubs have many neighbours.

The coupling iterators take no network yet (#2568), so the fixed point is written here: the value function given the
density, the density given the value function, and a damped update of the two. Each pair of solvers discretises time in
its own way, so their answers differ by an amount that falls with the time step, and the example checks that they do
not differ by more.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.network_solvers.fp_network import FPNetworkSolver
from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver, NetworkPolicyIterationHJBSolver
from mfgarchon.extensions.topology import NetworkHamiltonian
from mfgarchon.geometry.graph.network_geometry import GridNetwork, RandomNetwork, ScaleFreeNetwork

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "applications"
NODES = 25
STEPS = 40
MAX_SWEEPS = 40
TOLERANCE = 1e-5

# The HJB solver, the FP solver's scheme and its keywords
PAIRS = {
    "Runge-Kutta, explicit FP": (NetworkHJBSolver, "explicit", {"cfl_factor": 0.3}),
    "Runge-Kutta, implicit FP": (NetworkHJBSolver, "implicit", {}),
    "policy iteration, implicit FP": (NetworkPolicyIterationHJBSolver, "implicit", {}),
}


def networks():
    """The three graphs by name, the two random ones from a fixed seed."""
    grid = GridNetwork(5, 5)
    grid.create_network()
    random = RandomNetwork(NODES, connection_prob=0.15)
    random.create_network(seed=42)
    scale_free = ScaleFreeNetwork(NODES, num_edges_per_node=3)
    scale_free.create_network(seed=42)
    return {"grid": grid, "random": random, "scale-free": scale_free}


def problem_on(network, degree):
    """Hubs are cheap to end at, and a crowded node costs 1.5 m^2 per unit of time to stay at."""
    return MFGProblem(
        model=Model(
            hamiltonian=NetworkHamiltonian(node_interaction_func=lambda t, node, m: 1.5 * m[node] ** 2),
            volatility=np.sqrt(0.2),
        ),
        domain=network,
        conditions=Conditions(m_initial=lambda x: 1.0 / NODES, u_terminal=lambda x: -2.0 * degree[x], T=1.0),
        Nt=STEPS,
    )


def solve(problem, hjb, fp, damping=0.6):
    """
    The damped fixed point. A sweep maps the pair (U, M) to (U_new, M_new); the pair returned is the last sweep's
    output, and it is returned only when it differs from the sweep's input by less than TOLERANCE.
    """
    m_0, u_T = np.ravel(problem.get_m_initial()), np.ravel(problem.get_u_terminal())
    U, M = np.tile(u_T, (STEPS + 1, 1)), np.tile(m_0, (STEPS + 1, 1))
    for sweep in range(1, MAX_SWEEPS + 1):
        U_new = hjb.solve_hjb_system(M_density=M, U_terminal=u_T)
        M_new = fp.solve_fp_system(m_0, potential_field=U_new, show_progress=False)
        change = max(np.abs(new - old).max() / np.abs(new).max() for new, old in ((U_new, U), (M_new, M)))
        if change < TOLERANCE:
            return U_new, M_new, sweep
        U, M = damping * U_new + (1 - damping) * U, damping * M_new + (1 - damping) * M
    raise RuntimeError(f"the fixed point did not converge in {MAX_SWEEPS} sweeps: the last change is {change:.1e}")


def main():
    results = {}
    for name, network in networks().items():
        degree = np.array([network.network_data.get_node_degree(node) for node in range(NODES)])
        problem = problem_on(network, degree)
        print(f"\n{name}: {degree.sum() // 2} edges, {degree.min()} to {degree.max()} neighbours")
        densities = {}
        for pair, (hjb_solver, scheme, keywords) in PAIRS.items():
            _, M, sweeps = solve(problem, hjb_solver(problem), FPNetworkSolver(problem, scheme=scheme, **keywords))
            assert np.allclose(M.sum(axis=1), 1.0), "a network without exits keeps its mass"
            densities[pair] = M
            hub = degree.argmax()
            print(f"  {pair:30} {sweeps} sweeps, density at the largest hub {M[0, hub]:.3f} -> {M[-1, hub]:.3f}")
        first, *others = densities.values()
        spread = max(np.abs(M - first).max() for M in others) / first.max()
        print(f"  the three pairs differ by {spread:.1%} of the largest density")
        assert spread < 0.1, "the three pairs solve the same problem"
        results[name] = degree, first

    figure, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for axis, (name, (degree, M)) in zip(axes, results.items(), strict=True):
        axis.scatter(degree, M[-1], label="t = T")
        axis.axhline(1.0 / NODES, color="grey", linestyle="--", label="t = 0")
        axis.set(title=name, xlabel="neighbours of the node")
    axes[0].set_ylabel("density at the node")
    axes[0].legend()
    figure.suptitle("Where the agents end")
    figure.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_DIR / "network_mfg_comparison.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
