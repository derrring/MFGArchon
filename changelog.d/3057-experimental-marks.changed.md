- **Every method off the default route says that it is experimental, in the docstring of its class** (#3057), with its limits
  or the page that has them. `NumericalScheme.is_experimental` agrees: it is true for every scheme that `problem.solve()`
  does not take by itself. Before, it was false for `SL_LINEAR`, `FDM_CENTERED`, `FEM_P2`, `GFDM` and the two FVM schemes.
  - `NumericalScheme`'s docstring no longer states orders, stability or exact duality, some of which were wrong, nor how a
    scheme is chosen, which it had wrong too. [Choosing a Numerical Method](docs/user/numerical_methods.md) has what each
    scheme accepts and its limits.
  - Newly stated limits: a level-set evolution does not conserve the volume it encloses, and its default step bound does not
    hold in two or more dimensions (#3214); projecting a density onto a capacity removes mass; the projection from a mesh
    to a grid does not preserve a density's integral.
