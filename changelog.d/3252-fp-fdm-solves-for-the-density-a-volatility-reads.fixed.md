- **FP-FDM reads a volatility `sigma(t, x, m)` at the density its step solves for** (#3252), $m^{n+1}$, by an iteration in
  the step. Before, it read the density the step starts from. Where sigma grows with m and the time step is large, that
  returned a density with wrong peaks and the right mass, and `converged=True`. **Such an answer is to be recomputed.**
  - Where the old answer was stable, the two differ by a term that falls with the time step.
  - The iteration costs time: an FP solve takes 2 to 3.5 times as long as before, and a whole solve 1 to 1.5 times.
  - A volatility with a kink in `m / np.max(m)` can end in a `ConvergenceError` at a large step. In every case
    found, the old answer at that step was itself wrong. Take a smaller step.
  - A step for which no solution is found raises `ConvergenceError` in a solve of `FPFDMSolver` on its own. In a coupled
    solve the result is not converged, and `metadata["inner_fp_failures"]` lists the steps.
    `solver.on_inner_failure = "record"` keeps such a step.
  - The solver warns once where `sigma**2 * m` falls as m grows: the equation is a backward diffusion there.
  - A tensor `Sigma(t, x, m)`, which is stepped by forward Euler, has a stricter time step limit, which counts that Sigma
    reads m. A solve between the two limits returned a sawtooth in silence and is now refused.
  - One `FPFDMSolver` object with such a volatility in two slots of a coupled solve is refused, as one HJB solver is.
