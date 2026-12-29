- **The first step from a constant terminal cost beside an exit is no longer reported as failed when it is solved**
  (#3259). Where the running cost is constant too, the inner HJB stop had nothing that gave that step a size: its bound
  read `U^{n+1}` and not the value the wall sets. It now reads `U^{n+1}` with the Dirichlet walls' values at `t_n`, on FDM
  and GFDM. A solve over a long horizon or on a very fine grid can still report such a step (#3260).
- **A step does not stop before a Dirichlet wall holds its value** (#3259). The stop compared `u - g` on the wall with a
  bound that is a rate, so where `newton_tolerance / T` was near 1 or above, FDM and GFDM could stop with another value on
  the wall and `converged=True`. It now reads `(u - g) / dt`. **Such an answer is to be recomputed.**
