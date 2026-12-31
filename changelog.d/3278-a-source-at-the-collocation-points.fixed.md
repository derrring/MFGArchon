- **HJB-GFDM reads a problem's `source_term_hjb` and `nonlocal_operator` at the grid's nodes,** where the density and the value
  function lie, and takes the values to its points (#3278). So are the exchange between the nodes of a `GraphMFGSolver` and
  the one between the regimes of a `RegimeSwitchingIterator` (#2765). They were read at the points by index: with the points
  in another order than the nodes a solve was wrong and said nothing, or on a 2-D grid was refused. With points off the nodes, a
  source of `t` and `x` alone is interpolated between them now. On a 2-D grid a `source_term_hjb` beside a `coupling_cost` raised
  a broadcast error with HJB-FDM and HJB-SL too, the default solve among them, and is solved.
