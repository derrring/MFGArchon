- **The boundary-condition resolution layer, `mfgarchon.geometry.boundary.resolution`, is deleted** (user ruling,
  2026-12-19; #2005). The deletion covers `BCResolver`, `HJBResolver`, `FPResolver`, `MathBCType`, `ResolvedBC` and
  `resolve_bc`, which `mfgarchon.geometry.boundary` exported, and the module's `resolved_bc_to_calculator` and
  `to_boundary_conditions`. No solver called the layer; each reads its `BoundaryConditions` directly.
  - In v0.21.0, a resolver given a `BCType` it could not map logged a WARNING and returned a condition anyway:
    `HJBResolver` a homogeneous Neumann wall, `FPResolver` zero flux. Either way, the caller got a condition nobody
    wrote.
  - A resolution step that gives the HJB and the FP their matched conditions from one physical declaration (user ruling,
    2026-11-26) is still to be written, as #3123. It does not start from this module.
