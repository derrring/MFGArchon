- **`create_hamiltonian`** (#3108). It built a Hamiltonian from the name of its type, and dropped every keyword that type did
  not read: `create_hamiltonian("quadratic", potential=V)` was solved without `V`, with no error. Recompute an answer
  whose call handed it such a keyword. Build the class, which refuses a keyword it does not read. The classes are in
  `mfgarchon.core.hamiltonian`:

  | removed | use |
  |---|---|
  | `create_hamiltonian("quadratic", control_cost=c)`, or no name | `SeparableHamiltonian(QuadraticControlCost(control_cost=c))` |
  | `create_hamiltonian("l1", control_cost=c)` | `SeparableHamiltonian(L1ControlCost(control_cost=c))` |
  | `create_hamiltonian("bounded", control_cost=c, max_control=a)` | `SeparableHamiltonian(BoundedControlCost(control_cost=c, max_control=a))` |
  | `create_hamiltonian("separable", ...)` | `SeparableHamiltonian(...)`; `control_cost` has no default there, and was `QuadraticControlCost()` |
  | `create_hamiltonian("default", ...)` | `QuadraticMFGHamiltonian(...)` |

  `potential`, `coupling` and `coupling_dm`, which the first three rows dropped, are keywords of `SeparableHamiltonian`. A
  call written for v0.21.0 also changes the sign of all three (#2375), and gives no `sense` (#2373).
