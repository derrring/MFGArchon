# Multi-Dimensional Mean Field Games: User Guide

A problem in two or three space dimensions is stated with the same four objects as in one: a `Model`, a domain,
`Conditions` and an `MFGProblem` (see the [quickstart](quickstart.md)). Three things change with the dimension: the
grid, what a callable is handed, and the shape of what a solve returns. This guide goes through them on one example.

## Table of Contents

1. [The grid](#the-grid)
2. [A problem in 2D](#a-problem-in-2d)
3. [Reading the result](#reading-the-result)
4. [A potential that depends on time](#a-potential-that-depends-on-time)
5. [Three dimensions](#three-dimensions)
6. [Cost](#cost)
7. [What this guide does not cover](#what-this-guide-does-not-cover)

---

## The grid

A `TensorProductGrid` is a box with one set of nodes per axis. It takes the bounds and the number of nodes of each
axis, and the boundary conditions of its faces.

```python
import numpy as np
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

# A room of 2 by 1, with 41 nodes along x and 21 along y, and walls agents cannot cross
domain = TensorProductGrid(
    bounds=[(0.0, 2.0), (0.0, 1.0)],
    Nx_points=[41, 21],
    boundary_conditions=no_flux_bc(dimension=2),
)

print(domain.dimension)  # 2
print(domain.Nx_points)  # [41, 21]
print(domain.spacing)  # [0.05, 0.05]
```

**A field on the grid has one axis per coordinate, in the order of the bounds**: shape `(41, 21)` here, with axis 0
along `x`. `meshgrid()` returns the coordinates in that layout, and `coordinates` the nodes of each axis.

```python
X, Y = domain.meshgrid()  # each of shape (41, 21); X[i, j] is the x of node (i, j)
x_nodes, y_nodes = domain.coordinates  # shapes (41,) and (21,)

field = np.sin(np.pi * X) * Y  # a function on the grid
```

**`integrate` is the integral over the box.** The nodes on a wall own half a cell, so the sum of a field's values
times `dx * dy` is not its integral; use `integrate`.

```python
print(domain.integrate(np.ones((41, 21))))  # 2.0, the area of the room
```

A flattened field lists the nodes in C order, the last axis fastest, and the grid converts between the two indices:

```python
k = domain.get_index((3, 5))  # 68 = 3 * 21 + 5
print(domain.get_multi_index(k))  # (3, 5)
print(domain.total_points())  # 861 = 41 * 21
assert field.ravel()[k] == field[3, 5]
```

---

## A problem in 2D

A crowd starts near the left of the room and has to be near the point (1.5, 0.5) at the final time. Moving costs
$\tfrac12 |\alpha|^2$, and being where others are costs $0.5\,m$.

```python
from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian

# The game: H(t, x, p, m) = |p|^2/2 - f(m), with the congestion cost f(m) = 0.5 m
H = SeparableHamiltonian(
    control_cost=QuadraticControlCost(lambda_=1.0),
    coupling=lambda m: 0.5 * m,
    coupling_dm=lambda m: 0.5 * np.ones_like(m),
)
model = Model(hamiltonian=H, volatility=0.3)


# A callable of the position is handed x as a tuple, one entry per coordinate
def start(x):
    return np.exp(-((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2) / 0.02)


mass = domain.integrate(start(domain.meshgrid()))

conditions = Conditions(
    u_terminal=lambda x: (x[0] - 1.5) ** 2 + (x[1] - 0.5) ** 2,  # the cost of ending away from the target
    m_initial=lambda x: start(x) / mass,  # the library does not rescale a density to mass 1
    T=1.0,
)

problem = MFGProblem(model=model, domain=domain, conditions=conditions, Nt=20)
result = problem.solve()

print(f"Converged: {result.converged} in {result.iterations} iterations")
```

**What a callable is handed.** `x` is a tuple with one entry per coordinate, `x[0]` and `x[1]` in 2D, and the
callable returns one number per point. Written with array operations on `x[0]` and `x[1]`, as above, one body
serves a single point and a whole grid alike. The forms a callable may take, and the names it may declare, are in
[`CONVENTIONS.md`](CONVENTIONS.md), § *Callable signatures*.

---

## Reading the result

`result.U` and `result.M` hold the value function and the density at every time level, time first:

```python
print(result.U.shape)  # (21, 41, 21): (Nt + 1, nodes along x, nodes along y)
print(result.M.shape)  # the same

m_final = result.M[-1]  # the density at t = T, a field on the grid
```

A time level is a field on the grid, so the grid integrates it:

```python
for n in (0, 10, 20):
    total = domain.integrate(result.M[n])
    mean_x = domain.integrate(result.M[n] * X)
    print(f"t = {n * 1.0 / 20:.2f}: mass {total:.6f}, mean x {mean_x:.3f}")
```

With walls that agents cannot cross the mass stays 1, and the mean position moves from the start towards the
target.

To draw a time level, remember that axis 0 is `x`: `imshow` puts axis 0 on the vertical, so the field is transposed.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(12, 3))
for ax, n in zip(axes, (0, 10, 20)):
    image = ax.imshow(result.M[n].T, origin="lower", extent=[0.0, 2.0, 0.0, 1.0], cmap="viridis")
    ax.set_title(f"m at t = {n * 1.0 / 20:.2f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(image, ax=ax)
plt.tight_layout()
plt.show()
```

---

## A potential that depends on time

A cost for being somewhere is the Hamiltonian's `potential`, a callable of `(t, x)` or of `(x)`. Here a place in the
middle of the room is costly at first, and free at the end:

```python
H_with_potential = SeparableHamiltonian(
    control_cost=QuadraticControlCost(lambda_=1.0),
    coupling=lambda m: 0.5 * m,
    coupling_dm=lambda m: 0.5 * np.ones_like(m),
    potential=lambda t, x: 5.0 * (1.0 - t) * np.exp(-((x[0] - 1.0) ** 2 + (x[1] - 0.5) ** 2) / 0.02),
)

problem_with_potential = MFGProblem(
    model=Model(hamiltonian=H_with_potential, volatility=0.3),
    domain=domain,
    conditions=conditions,
    Nt=20,
)
result_with_potential = problem_with_potential.solve()
```

A potential is a cost: agents avoid where it is large (`CONVENTIONS.md`, § *The HJB equation, and the sign of every
term in it*). Boundary conditions other than walls, and conditions that differ from face to face, are in the
[boundary conditions guide](guides/boundary_conditions.md).

---

## Three dimensions

The same objects, with three bounds and three node counts:

```python
domain_3d = TensorProductGrid(
    bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
    Nx_points=[11, 11, 11],
    boundary_conditions=no_flux_bc(dimension=3),
)


def start_3d(x):
    return np.exp(-sum((xi - 0.3) ** 2 for xi in x) / 0.02)


mass_3d = domain_3d.integrate(start_3d(domain_3d.meshgrid()))

conditions_3d = Conditions(
    u_terminal=lambda x: sum((xi - 0.7) ** 2 for xi in x),
    m_initial=lambda x: start_3d(x) / mass_3d,
    T=0.5,
)

problem_3d = MFGProblem(model=model, domain=domain_3d, conditions=conditions_3d, Nt=8)
result_3d = problem_3d.solve()

print(result_3d.U.shape)  # (9, 11, 11, 11)
```

---

## Cost

- **Memory.** `U` and `M` each hold `(Nt + 1)` fields of `Nx * Ny` numbers in 2D, `Nx * Ny * Nz` in 3D.
- **Work.** Every sweep of the coupled solve takes `Nt` implicit steps for each equation, each on all the nodes of
  the grid. Halving the spacing multiplies the nodes by 4 in 2D and by 8 in 3D, before the time step is refined.
- **Start coarse.** Check the problem on a coarse grid first: that it converges, that the mass is what the boundary
  conditions imply, that the density goes where the costs send it. Refine after that.

---

## What this guide does not cover

- **A domain that is not a box.** A `TensorProductGrid` is a box. A domain of another shape is built as a mesh
  (`mfgarchon.geometry.meshes.Mesh2D`), which has its own input forms.
- **Other numerical schemes.** `problem.solve()` with no scheme uses finite differences for both equations. Another
  scheme is asked for with `problem.solve(scheme=...)`, a member of `mfgarchon.types.NumericalScheme`
  ([user documentation](README.md), § *Solving*).
