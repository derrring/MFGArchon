- **Policy iteration on a network solves each step with the held nodes in it** (`NetworkPolicyIterationHJBSolver`). The
  value of a `DIRICHLET` or `ABSORBING` node was written after the step was solved, so the other nodes had read another
  value of that node.
- **`FPNetworkSolver` reads a node condition at the time of the level it is applied to.** A `SOURCE` value or a `CUSTOM`
  rule that depends on `t` was read one step early.
- **A network whose adjacency matrix is not symmetric is refused** (`NetworkData`, and so `CustomNetwork`). Without
  networkx installed, one whose edge weighs otherwise in each direction was built, and a density gained or lost mass on it.
- **`NetworkHamiltonian.dm`, given `node_interaction_func` and a `population_index`, varies that population's density**, and
  not the first one's.
