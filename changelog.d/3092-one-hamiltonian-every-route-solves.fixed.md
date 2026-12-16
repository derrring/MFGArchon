- **Every route of a problem solves one Hamiltonian** (Issue #3092). Each of these gave the semi-Lagrangian DPP
  another game than the one every other route solved, with no error:
  - a problem described by a `SeparableLagrangian` handed the DPP the object given, so an `as_hamiltonian` or
    `legendre_transform` override, or one assigned on the instance, changed the Hamiltonian the other routes
    solved and not the Lagrangian the DPP priced;
  - the Lagrangian's `control_cost`, `_potential` or `_coupling`, replaced on its instance after construction, reached
    the DPP and not the Hamiltonian. Such a replacement is now refused;
  - a `control_bounds` override on a `SeparableLagrangian` subclass, or one assigned on its instance, gave the DPP
    another box than the control set the Hamiltonian reads;
  - an instance `_value` on a `SeparableHamiltonian` changed what its `__call__` returned while the DPP priced a
    Lagrangian built on its cost;
  - in 1-D, a bounded or L1 control cost was priced at its cheapest of 11 or 3 sample controls, not at the minimum
    over its box. The DPP now runs a bounded search over the box.

  Not yet fixed: a write after the build to an object the Hamiltonian or Lagrangian holds, such as a method assigned
  on the control cost's instance, can still be accepted, and the routes can then read different values. Do not make
  such writes; stage 1b of #3092 is to refuse them.
