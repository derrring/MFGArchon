# Implicit Domain Geometry for Meshfree MFG Methods

Domains described by a signed distance function, in any dimension, and the set operations that combine them. No mesh is
generated. For a meshed domain in two or three dimensions use `Mesh2D` and `Mesh3D` of `mfgarchon.geometry`.

## Quick start

```python
import numpy as np

from mfgarchon.geometry.implicit import DifferenceDomain, Hyperrectangle, Hypersphere

square = Hyperrectangle(np.array([[0, 1], [0, 1]]))
obstacle = Hypersphere(center=[0.5, 0.5], radius=0.2)
domain = DifferenceDomain(square, obstacle)

particles = domain.sample_uniform(5000, seed=42)
assert np.all(domain.contains(particles))
assert not np.any(obstacle.contains(particles))
```

The same code in ten dimensions:

```python
import numpy as np

from mfgarchon.geometry.implicit import DifferenceDomain, Hyperrectangle, Hypersphere

cube = Hyperrectangle(np.array([[0, 1]] * 10))
domain = DifferenceDomain(cube, Hypersphere(center=[0.5] * 10, radius=0.2))
assert domain.sample_uniform(500, seed=42).shape == (500, 10)
```

## Signed distance

A domain $D \subset \mathbb{R}^d$ is given by a function $\varphi : \mathbb{R}^d \to \mathbb{R}$:

- $\varphi(x) < 0$ in the interior,
- $\varphi(x) = 0$ on the boundary,
- $\varphi(x) > 0$ outside.

Where $\varphi$ is the exact distance, $|\varphi(x)|$ is the Euclidean distance to the boundary, $|\nabla\varphi| = 1$
almost everywhere, and $\nabla\varphi$ is the outward normal on the boundary.

| class | $\varphi(x)$ | exact distance |
|---|---|---|
| `Hyperrectangle(bounds)`, `bounds` of shape `(d, 2)` | $\max_i \max(a_i - x_i,\; x_i - b_i)$ | inside and on the boundary |
| `Hypersphere(center, radius)` | $\lvert x - c\rvert - r$ | everywhere |
| `UnionDomain([D1, D2, ...])` | $\min_k \varphi_k(x)$ | sign only |
| `IntersectionDomain([D1, D2, ...])` | $\max_k \varphi_k(x)$ | sign only |
| `ComplementDomain(D)` | $-\varphi(x)$ | where that of `D` is |
| `DifferenceDomain(D1, D2)` | $\max(\varphi_1(x),\; -\varphi_2(x))$ | sign only |

"Sign only" means that $\varphi(x) \leq 0$ exactly on the closed domain, and that the value is not the distance to the
boundary in general. Where two parts of a union share only a face, $\varphi = 0$ on that face although it is inside.

`Hyperrectangle(bounds, periodic_dims=...)` declares periodic axes. They belong to the domain and are not a boundary
condition.

## Limits

- **Sampling a ball, a union, an intersection or a difference is by rejection from the bounding box.** The share of
  points kept is the domain's volume over the box's. For a ball it falls with the dimension, and when too few points are
  kept, `sample_uniform` raises `RuntimeError`. A `Hyperrectangle` is sampled directly.
- **A `ComplementDomain` has no bounding box of its own.** Give it one with `set_bounding_box(bounds)` before sampling.
- **There is no mesh,** so nothing here exports to Gmsh.

## References

- S. Osher and R. Fedkiw, *Level Set Methods and Dynamic Implicit Surfaces*, Springer, 2003.
- A. Ricci, "A constructive geometry for computer graphics", *The Computer Journal* 16(2), 1973.
