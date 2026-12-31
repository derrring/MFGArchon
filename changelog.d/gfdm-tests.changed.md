- **HJB-GFDM's tests follow a list of facts** (#3088). A solve is compared with an exact solution that carries every term at
  once, a stencil row with the program it minimises, and a monotone scheme with the order it must keep; or a test states an
  input that the solver refuses. They replace 20 files, and those of the `JointSOCP` stencils no longer need the slow tier.
  No solver code changes.
