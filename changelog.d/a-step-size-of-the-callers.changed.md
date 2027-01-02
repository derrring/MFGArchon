- `reinitialize(method="pde", dtau=)` takes a pseudo-time step of any size. Above the size up to which its step is monotone it
  warns, where it refused above half the least spacing. One that is not positive and finite is refused.
- `FPFDMSolver` takes a time step past the limit of a tensor volatility's explicit step, where it refused, and warns of it at
  most once. Past it the density can be wrong while the solve converges.
