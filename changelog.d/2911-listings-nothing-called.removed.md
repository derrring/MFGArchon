- **Three public functions that nothing in the library called (#2911):**
  - `get_boundary_faces_at_point` of the geometries, which reported the faces of a periodic axis;
  - `get_boundary_indices_from_geometry` of `mfgarchon.alg.numerical.adjoint`, which did too, with the
    `OperatorGeometry` protocol that only it used;
  - `gradient_nd` of `mfgarchon.operators.stencils.finite_difference`; call `gradient_central` for each axis.
