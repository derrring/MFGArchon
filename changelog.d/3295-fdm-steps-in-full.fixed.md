- **Above 1-D, HJB-FDM solves a step beside a Dirichlet exit below the terminal cost within the default budget** (#3295). Its
  line search refused the Newton step that brings the exit's value in and took a small part of it, so a step could need
  hundreds. With one of the library's Hamiltonians and control costs, on the upwind scheme and without `jacobian=`, the step
  is now taken in full.
