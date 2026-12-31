- **One rule holds a no-flux wall in the semi-Lagrangian pair** (#3304). `HJBSemiLagrangianSolver` wrote the wall node of a
  Neumann wall of value 0 from its neighbour, and not that of a no-flux wall, so in 1-D one condition had two answers. No step
  writes a wall value now. Where the value function slopes so that the control points out through a wall, both
  `HJBSemiLagrangianSolver` and `FPSLSolver` take a control of 0 there, so values and densities move beside such walls. A
  potential that is NaN at a wall node is refused on every path; the written value could hide it.
