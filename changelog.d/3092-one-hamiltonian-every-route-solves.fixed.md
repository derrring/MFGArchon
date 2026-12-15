- **Every route of a problem solves one Hamiltonian** (Issue #3092). Each of these gave the semi-Lagrangian DPP
  another game than the one every other route solved, with no error:
  - a problem described by a `SeparableLagrangian` handed the DPP the object given, so an `as_hamiltonian` or
    `legendre_transform` override, or one assigned on the instance, changed the Hamiltonian the other routes
    solved and not the Lagrangian the DPP priced;
  - a value written after construction inside the Lagrangian's control cost, such as its `max_control`, reached the
    DPP and not the Hamiltonian. The two now hold one set of objects. A method assigned on the cost's instance after
    HJB-SL is built still reaches only its DPP; that is stage 1b of #3092;
  - a `control_bounds` override on a `SeparableLagrangian` subclass, or one assigned on its instance, gave the DPP
    another box than the control set the Hamiltonian reads;
  - an instance `_value` on a `SeparableHamiltonian` changed what its `__call__` returned while the DPP priced a
    Lagrangian built on its cost;
  - in 1-D, a bounded or L1 control cost was priced at its cheapest of 11 or 3 sample controls, not at the minimum
    over its box. The DPP now runs a bounded search over the box.
