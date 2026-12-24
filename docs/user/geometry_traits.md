# Guide: A Geometry's Differential Operators

**Audience**: solver developers and users who extend MFGArchon

`mfgarchon.operators` has one constructor per kind of operator. Each takes the geometry the field lives on and reads its
spacing, shape and periodic axes, so a solver never states them itself.

```python
import numpy as np

from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.operators import advection_operator, divergence_operator, gradient_operator, laplacian_operator

grid = TensorProductGrid(
    bounds=[(0.0, 1.0), (0.0, 1.0)], Nx_points=[21, 21], boundary_conditions=no_flux_bc(dimension=2)
)
bc = grid.get_boundary_conditions()
X, Y = np.meshgrid(*grid.coordinates, indexing="ij")
u = np.cos(np.pi * X) * np.cos(np.pi * Y)

laplacian_u = laplacian_operator(grid, bc=bc)(u)
grad_x, grad_y = gradient_operator(grid, bc=bc)  # one operator per axis
velocity = -np.stack([grad_x(u), grad_y(u)])
divergence = divergence_operator(grid, bc=bc)(velocity)
transport = advection_operator(grid, velocity, bc=bc)(np.ones_like(u))
```

Each is a SciPy `LinearOperator`: `op(u)` takes and returns arrays on the grid, and `op @ u.ravel()` works on flat
vectors. With a nonzero boundary value, `op(u)` is `op @ u.ravel() + op.boundary_term`, on flat vectors. The Laplacian,
a gradient component and the advection operator map a field to a field, so they are square and can be passed to
`scipy.sparse.linalg.gmres`. The divergence takes a vector field, one component per axis along the first axis of the
array, and returns a field. `as_scipy_sparse()` is the matrix of `@`.

## The boundary condition is required

`bc` has no default. Pass `geometry.get_boundary_conditions()` for the geometry's own condition, or the solver's.
`bc=None` says that no face is governed, and is accepted only on a grid periodic on every axis. A condition whose value
depends on time also needs `time=`.

## Which geometries have these operators

| geometry | answer |
|---|---|
| a `CartesianGrid` with uniform spacing, your own subclass included | the finite-difference operator |
| a `CartesianGrid` with a graded axis | refused, naming the axis |
| a `TensorProductGrid` built with `spacing_type="custom"` and even nodes | refused too: `get_grid_spacing()` answers only for `spacing_type="uniform"` |
| a mesh | refused: the FEM solvers assemble their own operators |
| a network | refused: use `geometry.get_graph_laplacian()` |
| an implicit domain or a point cloud | refused: it has no grid of nodes |

The refusal comes when the operator is built, not when it is applied.

## Your own grid

A subclass of `CartesianGrid` needs no operator methods. The constructors read `coordinates`, `get_grid_spacing()`,
`get_grid_shape()` and, for a periodic grid, what `periodic_axes` reads. An operator method written on the subclass is
not used.
