- **A solve with an exit no longer reports `converged=False` for steps that are solved to rounding** (#3259). Where the
  terminal cost and the running cost are constant in space, the inner HJB stop had nothing that gave the step a size: its
  bound read `U^{n+1}` and not the value the wall sets. It now reads `U^{n+1}` with the Dirichlet walls' values at `t_n`,
  on FDM and GFDM. A step that is not solved is still reported.
