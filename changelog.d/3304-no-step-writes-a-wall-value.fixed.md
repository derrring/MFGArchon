- **No step of `HJBSemiLagrangianSolver` writes a wall value** (#3304). In 1-D a step that was not cut wrote the wall node
  of a Neumann wall of value 0 from its neighbour, and not that of a no-flux wall, so one condition had two answers, and
  the written one was the worse. Both walls give the no-flux answer now. Where a step is cut, and above 1-D, the answers
  move within the scheme's error, and a potential that is NaN at a wall node is refused there too, where the write hid it.
