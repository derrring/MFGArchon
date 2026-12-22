- **`mfgarchon.utils.numerical.tensor_calculus` computes with NumPy only.** `gradient`, `gradient_simple`,
  `divergence`, `laplacian`, `hessian`, `diffusion` and `advection` no longer take `backend=`, and nothing replaces it.
  The parameters after it move up one place: a caller that passed `time`, or one after it, by position passes it by
  name. `gradient_simple` was the one of them that still returned torch tensors; the others raised `TypeError` on a
  torch tensor, except `diffusion` with a tensor coefficient, which ignored `backend=`.
