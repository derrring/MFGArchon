- **A Hamiltonian that declares `reads_a_batch = False` is read at one point at a time by its default `dp` and `dm`.** They
  handed `__call__` the batch first, and a body that reads `p[0]` gave the first row's momentum at every point in 1-D, with no
  error. A problem refuses such a body when it is built.
- The default `dm` refuses several densities at one point, where it read their mean.
