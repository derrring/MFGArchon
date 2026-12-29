- **The first step from a constant terminal cost beside an exit is no longer reported as failed when it is solved**
  (#3259). Where the running cost is constant too, the inner HJB stop had nothing that gave that step a size: its bound
  read `U^{n+1}` and not the value the wall sets. It now reads `U^{n+1}` with the Dirichlet walls' values at `t_n`, on FDM
  and GFDM. A solve over a long horizon or on a very fine grid can still report such a step (#3260).
- **The value of an exit is on the wall however short the horizon** (#3259). Where `newton_tolerance / T` was near 1 or
  above, the 2-D FDM and the GFDM steps could stop before the wall held its value, with `converged=True`. Each step now
  starts with the walls' values in place. **Such an answer is to be recomputed.**
