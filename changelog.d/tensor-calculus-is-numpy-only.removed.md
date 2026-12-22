- **`mfgarchon.utils.numerical.tensor_calculus` computes with NumPy only.** `gradient`, `gradient_simple`,
  `divergence`, `laplacian`, `hessian`, `diffusion` and `advection` no longer take `backend=`, and nothing replaces it:
  convert the field to a NumPy array first, and the result back.
  - In 0.21.0, `backend=` a `TorchBackend` returned torch tensors with `bc=None`, and from `gradient_simple` always. A
    `JAXBackend` returned JAX arrays with `bc=None` and at walls. `diffusion` with a tensor coefficient returned a NumPy
    array whatever the backend, and `hessian` did not take JAX arrays.
  - The parameters after `backend` move up one place, so a caller that passed any of them by position passes it by name.
