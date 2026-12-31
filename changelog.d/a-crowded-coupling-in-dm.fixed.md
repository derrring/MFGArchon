- **A `CongestionHamiltonian` given `coupling` and `congestion_factor_dm`, and no `coupling_dm`, is accepted by a
  problem.** Its `dm` left the coupling's derivative out, so the check of a problem's construction refused it. It takes finite
  differences there now.
- **`SeparableHamiltonian.dx` reads a batch**, as every other Hamiltonian's does.
- **A control cost of your own returns one value per point, and one number for a single momentum.** A cost whose
  `evaluate` returns shape `(1,)` at one point is refused when the problem is built. `SeparableHamiltonian` and
  `CongestionHamiltonian` used to sum that axis away. `np.sum(p**2, axis=-1)` returns the right shape.
