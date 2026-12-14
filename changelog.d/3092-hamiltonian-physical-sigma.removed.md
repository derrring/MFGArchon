- **`HamiltonianBase.physical_sigma`** (Issue #3092). Pass the volatility to `HamiltonianBase.evaluate(state,
  volatility)`, which takes it as an argument: setting it on an instance is a write the library's Hamiltonians
  refuse once constructed.
