- **HJB-GFDM's core tests follow a list of facts** (#3088). Each compares a solve with an exact solution that carries every
  term at once, or states an input that the solver refuses. They replace 12 files, and those of the `JointSOCP` stencils no
  longer need the slow tier. No solver code changes.
