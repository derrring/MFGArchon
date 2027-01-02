- **The differences of a `HamiltonianBase` have one reading** (#2719, #3089). `dp`, `dm` and `dx` hand `__call__` the points
  whole, as the solvers do, and refuse a value that is not one per point. They used to fall back to one point at a time where
  the batch raised, and returned a wrong row without an error where it did not. The step of `dm` is at most a hundredth
  of the density, where it was up to all of it; below a density of 1e-6 it is 1e-6 as before, and a term like log m gives NaN.
  `dm` refuses several densities for one point, of which it took the mean.
  `CongestionHamiltonian.dm` and `SeparableHamiltonian.dm` without a `coupling_dm` are the difference of the Hamiltonian's
  value; the first left the coupling out, and a right problem was refused when it was built.
- **A solve that stops because the density blew up always returns its result** (#3171). Where the Fokker-Planck solver's first
  time level had no positive mass, an error about the initial density took its place. `mass_conservation_error` is `None` there.
- `FPFDMSolver` warns of a backward diffusion in any direction of a volatility tensor that reads the density, and no longer
  along the axes alone (#3366).
- **`to_numpy` copies a JAX array** (#1924), of `backends.compat` and of the JAX backend. It gave a read-only view, through which
  PyTorch could change the JAX array.
- The refusal of an input that is non-finite where the solvers read it names the first such value, and the node, the density and the
  value function of that read (#2982).
- **A line of sight past an obstacle is read more finely wherever it may cross one** (#2884). It was read at ten points, so a GFDM
  stencil could reach through a corner or a wall thinner than their gap.
