- **Three groups of names moved out of `mfgarchon.geometry` and `mfgarchon.operators` (#3128).** Nothing computes
  differently, and the old paths are gone:
  - `mfgarchon.geometry.level_set` is `mfgarchon.operators.level_set`, with every module and name in it.
  - `GeometryProjector` and `ProjectionRegistry` are imported from `mfgarchon.operators`, not `mfgarchon.geometry`.
  - `function_gradient` is in `mfgarchon.utils.numerical.function_gradient`. `outward_normal_from_sdf`,
    `geometry_outward_normal` and `sdf_gradient_with_analytical_fallback` are in `mfgarchon.geometry.sdf_gradient`. All
    four were in `mfgarchon.operators.differential.function_gradient`.
