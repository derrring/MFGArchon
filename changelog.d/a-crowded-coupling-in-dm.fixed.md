- **A `CongestionHamiltonian` given `coupling` and `congestion_factor_dm`, and no `coupling_dm`, is accepted by a
  problem.** Its `dm` left the coupling's derivative out, so the check of a problem's construction refused it. It takes finite
  differences there now.
- **`SeparableHamiltonian.dx` reads a batch**, as every other Hamiltonian's does.
