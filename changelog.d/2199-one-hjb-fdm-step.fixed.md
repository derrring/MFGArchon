- **Three faults of the 1-D HJB-FDM step are gone.** A Newton step is no longer cut to a norm of 100, so a solve whose value
  function moves far in one time step converges (#3076). A wall value of about 2e7 or more is no longer refused as "not linear"
  (#3289). Over a very short horizon $u$ at the node beside an exit is within the tolerance (#3286).
- **HJB-FDM above 1-D reads its walls at each solve.** Where the walls were replaced after a first solve, on a grid that
  declares none, the diffusion term kept the old ones.
