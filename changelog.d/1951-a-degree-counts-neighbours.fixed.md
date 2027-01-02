- **A node's degree is how many neighbours it has** (Issue #1951). `get_node_degree`, `average_degree` and `max_degree` of a
  network's data, and `node_degrees` of the networkx backend, summed the weights of the edges, so they were another number
  where an edge does not weigh 1. The sums are in `network_data.degree_matrix`.
- **A network from `CustomNetwork.from_networkx` can be solved on** (Issue #1951). It holds a sparse array, which
  `get_neighbors` of its data could not read, and the network solvers raised an `AttributeError`.
