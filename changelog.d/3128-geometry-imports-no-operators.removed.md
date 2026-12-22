- **Three groups of import paths are gone from `mfgarchon.geometry` and `mfgarchon.operators`; the names moved (#3128).**
  Nothing computes differently:
  - `mfgarchon.geometry.level_set` is `mfgarchon.operators.level_set`, with every module and name in it.
  - `GeometryProjector` and `ProjectionRegistry` are imported from `mfgarchon.operators`, not `mfgarchon.geometry`.
  - `mfgarchon.operators.differential.function_gradient` is split. `function_gradient` is in
    `mfgarchon.utils.numerical.function_gradient`; `outward_normal_from_sdf` and `sdf_gradient_with_analytical_fallback`
    are in `mfgarchon.geometry.sdf_gradient`. `mfgarchon.operators.differential` no longer exports the first two.
