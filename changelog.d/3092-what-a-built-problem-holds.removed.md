- **A held geometry's runtime boundary-condition update, and the guard on a rebuilt graph** (Issue #3092, stage 1b;
  user ruling, 2026-12-17).
  - The runtime update of a grid's boundary conditions (#625) and a graph geometry's late node conditions (#1471),
    on a geometry a built problem holds: both are refused. Build a new geometry, and a new problem from it.
  - `NetworkGeometry.graph_generation`, and `refuse_a_rebuilt_graph` and `the_problems_graph_generation` in
    `mfgarchon.alg.numerical.network_solvers.fp_network`. A network a built problem holds refuses `create_network()`,
    so its graph cannot change between the build and a solve.
  - `NetworkHJBSolver`'s second node-BC check, at each solve. The check at its construction stays, and a node BC
    given later is refused at the geometry.
