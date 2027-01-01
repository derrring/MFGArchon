- **A seed gives one draw, and leaves the program's own random numbers as they were.** `sample_uniform(seed=)` of the implicit
  domains, `create_network(seed=)` and `create_particle_measure(seed=)` set the seed of `np.random` itself, so that everything
  the program drew afterwards was decided by it. Importing the library drew from `np.random` too. The draws of a seed are the
  same as before.
- **`FPParticleSolver(seed=None)` draws everything from `np.random`** (#2620). In two dimensions and more, and with a drift
  given as a function, the first sample came from the system's entropy, and on a GPU from torch's stream, so that
  `np.random.seed` did not repeat a solve.
- **`FPParticleSolver` starts from `initial_particles=` where no drift is given**, whatever the volatility is. Beside `M_initial`
  they were dropped, and alone they raised an error about something else. Beside a value function they are refused.
- **The Fokker-Planck source of `mfgarchon.utils.manufactured` is refused where the control is not a constant times grad u at a
  point it reads** (#2946, #3093). A control that depends on t, or that its bound stops, was taken at t = 0 and at small
  gradients, and the source was that of another equation.
- **`RegimeSwitchingIterator` and `GraphMFGSolver` refuse components whose grids have different points** (#3280). They coupled
  the i-th point of one to the i-th point of the other.
- **`CollocationSampler` spreads the boundary points of a box in three dimensions and more over each face** (#3167). They all lay
  on the face's diagonal. Far from the origin each corner has its own normal (#3168).
- `get_boundary_conditions()` of `FPFDMSolver`, `FPFVMSolver`, `FPParticleSolver` and `HJBGFDMSolver` gives the condition that
  was handed to the solver. It gave the problem's.
- `problem.solve()` on a domain that is neither a grid nor a mesh says so (#3061). It was refused by a finite-difference solver
  that nobody had chosen. `problem.solver_compatible` no longer lists two solvers that the library does not have.
- A `NetworkHamiltonian` on a domain that is no network is refused by its name (#2972), and the refusal of a marked region on a
  geometry without faces says how to place the segment instead (#2933).
- **`FPParticleSolver` draws its initial particles by the mass of each node**, its density times its cell (#2760). A node at a
  wall, whose cell is half a cell, was drawn as often as an inner node, so a uniform density started up to twice as dense along
  a wall, and up to four times at the corner of a square. In 1-D the particles start spread over the nodes' cells, as in n-D;
  they started on the nodes. A seed gives other particles than before.
- **An `M_initial` with a negative value is refused by `FPParticleSolver` in every dimension.** In two dimensions and more the
  particles were drawn uniformly instead. So they were in 1-D for a density of mass below 1e-9, which is now sampled.
- **`sample_from_density` places no particle outside the grid**, and spreads each node's particles over its own cell on a graded
  axis. It takes `bounds=` and `periodic=` for a grid whose end nodes are not on the walls, and refuses a density with a
  negative value or no mass, for which it drew uniformly.
- **The semi-Lagrangian Fokker-Planck solver checks its density after a source is added** (#3275). A sink that takes more than a
  node holds left a negative density, and the coupled solve said that it had converged. It stops with an error, as the
  finite-difference and finite-volume solvers do.
- `FPParticleSolver` starts a crowd at the upper wall of a box such as [-5, 0.1], for which it raised an internal error (#2831).
- **The Lagrangian that a Hamiltonian's `legendre_transform()` returns is refused where the momentum of its supremum lies outside
  `p_bounds`** (#1644). It gave the value at the edge, which is too small. In 1-D it is no longer limited to the points of the
  search grid: for a quadratic cost of weight 1 the value was short by up to 0.005.
- **`HJBFDMSolver.build_linearized_operator(U, M, time)` needs its `time`** (#2612). Left out, a Hamiltonian or a wall that
  depends on time was read at 0.
