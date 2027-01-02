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
