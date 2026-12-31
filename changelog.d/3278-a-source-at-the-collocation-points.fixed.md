- **HJB-GFDM reads a problem's `source_term_hjb` and `nonlocal_operator` at the grid's nodes,** where the density and the value
  function lie, and takes the values to its points (#3278). They were evaluated at the points beside fields given at the nodes.
  With the points in another order than the nodes a 1-D solve was wrong and said nothing; a 2-D grid's source was refused.
  With points off the nodes, a source of `t` and `x` alone is interpolated between them now.
