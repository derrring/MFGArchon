# Mean Field Games on Networks

A network MFG lives on a graph: agents sit at its nodes and move along its edges. It is declared the way an MFG on a
grid is, with `MFGProblem(model=..., domain=..., conditions=...)`. The domain is a network geometry, and the model's
Hamiltonian is a `NetworkHamiltonian`. This page builds one and solves it with each network solver.

## The equations

On a graph with edge weights $w_{ij}$ and graph Laplacian $L = \mathrm{diag}\bigl(\sum_j w_{ij}\bigr) - A$, the value $u_i(t)$
and the density $m_i(t)$ at node $i$ solve

$$
-\partial_t u_i - D\,(\Delta_G u)_i + H_i(t, u, m) = 0, \qquad \Delta_G = -L, \qquad D = \tfrac{1}{2}\sigma^2,
$$

backward from $u(T) = u_T$, and the Fokker–Planck equation forward from $m(0) = m_0$, in which the density diffuses by
$D\,\Delta_G m$ and moves along the transition rates $\alpha^*_{ij} = w_{ij} \max(u_i - u_j, 0)$, from each node toward
its cheaper neighbours. The default Hamiltonian is the one-sided control cost less the node potential $V$ and the
congestion $f$:

$$
H_i = \tfrac{1}{2} \sum_j w_{ij} \max(u_i - u_j, 0)^2 - V_i(t) - f_i(m), \qquad f_i(m) = \tfrac{1}{2} m_i^2 .
$$

## A network

```python
import numpy as np

from mfgarchon.geometry.graph.network_geometry import GridNetwork

network = GridNetwork(width=4, height=3)
network.create_network()
n = network.num_nodes  # 12
```

`RandomNetwork(num_nodes, connection_prob)`, `ScaleFreeNetwork(num_nodes)` and `CustomNetwork(adjacency_matrix)` are
built the same way, with `create_network()`. A network's graph is undirected: an adjacency matrix that is not symmetric
beyond rounding is refused.

## Declaring the problem

```python
from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.extensions.topology import NetworkHamiltonian

hamiltonian = NetworkHamiltonian(node_potential_func=lambda t, node: 0.1 * node)
problem = MFGProblem(
    model=Model(hamiltonian=hamiltonian, volatility=0.3),
    domain=network,
    conditions=Conditions(m_initial=lambda x: 1.0 / n, u_terminal=lambda x: 0.0, T=1.0),
    Nt=20,
)
```

- **The conditions** are read at each node, with the node as `x`, an `int`; each returns one number at each node, and may
  also take `t`. The initial mass is the node sum, here 1; a density whose sum is not 1 is warned about, not rescaled.
- **The Hamiltonian's fields** are `node_potential_func(t, node)`, `node_interaction_func(t, node, m)`, which takes the
  whole density and replaces the default congestion, and `hamiltonian_func(t, node, neighbors, p, m)`, the whole $H$,
  which only `NetworkHJBSolver` reads: the FP solver and policy iteration refuse it (#1545).
- **A discount** is `Model(discount_rate=)`, a number or a function of `t` and `x`, with the node as `x`.
- **Refused when the problem is built:** a Hamiltonian that is not a `NetworkHamiltonian`, a subclass of one (#2901),
  `Model(coupling_cost=...)` and `Model(terminal_coupling=...)`. A network solver refuses, when it is built, a
  `population_index` other than 0, and a source the problem was given that it does not read.
- The components form, `MFGProblem(geometry=network, components=MFGComponents(...), T=..., Nt=..., volatility=...)`,
  declares the same problem.

## Node boundary conditions

A network's node boundary conditions belong to its geometry:

```python
from mfgarchon.geometry.boundary.applicator_graph import GraphBCConfig, GraphBCType, NodeBC

exit_at_11 = GraphBCConfig(node_bcs=[NodeBC(nodes=[11], bc_type=GraphBCType.ABSORBING, value=0.0)])
with_an_exit = GridNetwork(width=4, height=3, boundary_conditions=exit_at_11)
with_an_exit.create_network()
```

An `ABSORBING` node is an exit: the FP solver holds its density at 0 after the initial level, and policy iteration holds
its value at `value` before $T$, as at a `DIRICHLET` node; the row at $T$ is `U_terminal`. The other nodes' values read a
held value within the same step. A `CUSTOM` rule is applied to the solved values, so the other nodes read its result one
step later, an error of first order in $\Delta t$. A value or rule that takes `t` is read at the time of the level it is
written on. The solvers read the conditions from the geometry when they apply them. `NetworkHJBSolver` applies none, and refuses a geometry that has any.

## Solving

Each solver takes the other equation's field as an input. The value function, given a density history:

```python
from mfgarchon.alg.numerical.network_solvers.hjb_network import NetworkHJBSolver, NetworkPolicyIterationHJBSolver

nt = problem.Nt
M = np.full((nt + 1, n), 1.0 / n)
u_T = np.ravel(problem.get_u_terminal())
U = NetworkHJBSolver(problem).solve_hjb_system(M_density=M, U_terminal=u_T)
U_pi = NetworkPolicyIterationHJBSolver(problem).solve_hjb_system(M_density=M, U_terminal=u_T)
assert U.shape == (nt + 1, n)
```

`NetworkHJBSolver` integrates the value ODE with `scipy`'s `solve_ivp` (`scheme="RK45"` by default); policy iteration
solves it backward in time by policy evaluation, a first-order scheme, so the two agree to $O(\Delta t)$.

The density, given a value function:

```python
from mfgarchon.alg.numerical.network_solvers.fp_network import FPNetworkSolver

m_0 = np.ravel(problem.get_m_initial())
M = FPNetworkSolver(problem).solve_fp_system(m_0, potential_field=U, show_progress=False)
assert M.shape == (nt + 1, n)
```

## The diffusion

The three solvers read $D = \sigma^2/2$ from the problem's volatility, at each solve, through one owner. A solve handed
`volatility=` reads that instead. `FPNetworkSolver(diffusion_coefficient=...)` must agree with the problem's volatility,
and is refused otherwise; a `Model`'s volatility defaults to 0.1.

## A coupled solve

The coupling iterators, `FixedPointIterator` among them, take a problem on a grid or a mesh, and refuse one on a network
(#2568). To solve the coupled system on a network, alternate the two solvers above yourself:
`examples/applications/economics/el_farol_bar_demo.py` does so by fictitious play, and
`examples/applications/networks/network_mfg_comparison_example.py` by a damped fixed point for each pair of solvers.
