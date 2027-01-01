- **`TaylorLeastSquares(delta=..., k_neighbors=..., ...)` is HJB-GFDM's least-squares stencil** (#2761), from
  `mfgarchon.alg.numerical.gfdm_components`, beside `JointSOCP` and `PositiveLaplacianWithAdvectionFans`.
  `.operator(points, geometry)` gives the fit by itself: its neighbourhoods, its matrices and every derivative.
- **`HJBGFDMSolver(diffusion_min=)`** raises the HJB equation's diffusion coefficient to a number, or to one value per point,
  where it is below. The density's solver does not learn of it.
- **`Cloud.box`** tells a stencil of your own the bounds of the domain. A wall that lies on one of their faces can be mirrored there.
