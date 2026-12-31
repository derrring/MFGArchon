- **`HJBSemiLagrangianSolver(diffusion_method="explicit")` is removed** (#2504). Above 1-D its Laplacian was wrong beside the
  walls, however fine the grid; it diffused a periodic axis as if it had walls; and it blew up past a step limit that
  nothing checked. Use the default, `"adi"`.
