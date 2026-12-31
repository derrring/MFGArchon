- **One rule holds a no-flux wall in the semi-Lagrangian pair** (#3304). `HJBSemiLagrangianSolver` wrote the wall node of a
  Neumann wall of value 0 from its neighbour, and not that of a no-flux wall, so in 1-D one condition had two answers. No step
  writes a wall value now. Where staying at a wall is better than the control that the value function's slope gives, both
  `HJBSemiLagrangianSolver` and `FPSLSolver` read their control from slope 0 there, so values and densities move beside such
  walls. Some coupled solves whose steps are long for the diffusion are refused with "FP-SL positivity clip" now, where they
  did not converge: take more steps or `diffusion_theta=1.0`. A potential that is NaN at a wall node is refused on every path;
  the written value could hide it.
