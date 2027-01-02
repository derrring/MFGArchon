- **The differences of a `HamiltonianBase` read a batch as its class says** (#2719, #3089). `dp`, `dm` and `dx` hand
  `__call__` the points whole, as the solvers do, or one at a time where the class declares `reads_a_batch = False`. `dp` and
  `dm` used to try the first and go on to the second where that raised, and gave a wrong row without an error where it did
  not. A value that is not one per point is refused. A body that reads one point and does not declare it is not noticed in a
  direct call, of `dx` now as of the other two; a problem refuses it when it is built.
- The step of `HamiltonianBase.dm` is at most a hundredth of the density, where it was up to all of it. Below a density of
  1e-6 it is 1e-6 as before and reads a negative density. `dm` refuses several densities for one point, of which it took the
  mean (#3089).
- **A solve that stops because the density blew up always returns its result** (#3171). Where the Fokker-Planck solver's first
  time level had no positive mass, an error about the initial density took its place. `mass_conservation_error` is `None` there.
- `FPFDMSolver` warns of a backward diffusion along any direction of a volatility tensor that reads the density, where it falls
  by more than a hundredth of the trace, and no longer along the axes alone (#3366).
- **`to_numpy` copies a JAX array** (#1924), of `backends.compat` and of the JAX backend. It gave a read-only view, through which
  PyTorch could change the JAX array.
- The refusal of an input that is non-finite where the solvers read it names the first such value, and the node, the density and the
  value function of that read (#2982).
- **A line of sight past an obstacle is read more finely wherever it may cross one** (#2884). It was read at ten points, so a GFDM
  stencil could reach through a corner or a wall thinner than their gap.
