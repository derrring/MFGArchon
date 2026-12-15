- **`HamiltonianBase.physical_sigma`** (Issue #3092). Pass the volatility to `HamiltonianBase.evaluate(state,
  volatility)`, which takes it as an argument. A `SeparableHamiltonian`, `QuadraticMFGHamiltonian` or
  `DualHamiltonian` refuses the write once constructed; on another class, nothing in the library reads it.
