- **HJB-FDM's first step from a constant terminal cost beside an exit is no longer reported as failed when it is solved**
  (#3259). Where the running cost is constant too, the inner HJB stop had nothing that gave that step a size: its bound
  read `U^{n+1}` and not the value the wall sets. It now reads `U^{n+1}` with the Dirichlet walls' values at `t_n`. A solve
  over a long horizon or on a very fine grid can still report such a step (#3260), and so can HJB-GFDM (#3266).
- **HJB-FDM's step does not stop before a Dirichlet wall holds its value** (#3259). It compared `u - g` on the wall with a
  bound that is a rate, so with a loose `newton_tolerance`, a short horizon or a long step it could stop with another
  value on the wall and `converged=True`. The largest `|u - g|` now has a bound of its own,
  `newton_tolerance` times what the data lets `u` vary by in the step. **Such an answer is to be recomputed.** A guess that
  solves the PDE's rows and is off the wall by less than that bound is still returned.
