# Solving on a Mesh

A domain that is not a box, such as a room with a pillar or a disc, is given as a triangular mesh. A problem on a mesh
is assembled from the same parts as on a grid ([Quickstart](quickstart.md)), and `problem.solve()` with no scheme pairs
order-1 finite elements for the two equations. This page covers what differs from a grid: building the mesh, declaring
its boundary conditions, how a field and a result are laid out, and what the default pair does at a small volatility.

## What it needs

`Mesh2D.generate_mesh()` calls [Gmsh](https://gmsh.info), which the package does not install:

```bash
pip install gmsh
```

## The mesh

```python
import numpy as np
from mfgarchon.geometry import Mesh2D

# A 2 x 1 room with a round pillar in the middle
mesh = Mesh2D(
    domain_type="rectangle",
    bounds=(0.0, 2.0, 0.0, 1.0),  # (xmin, xmax, ymin, ymax)
    mesh_size=0.1,  # the target edge length
    holes=[{"type": "circle", "center": (1.0, 0.5), "radius": 0.2}],
)
data = mesh.generate_mesh()

N = data.num_vertices
assert data.vertices.shape == (N, 2)  # one row per vertex: its coordinates
assert data.elements.shape[1] == 3  # one row per triangle: the indices of its three vertices
```

- **`generate_mesh()` is a step of its own.** A problem built on a mesh that was not generated is refused. An assignment
  to the size or the shape, such as `mesh.mesh_size = 0.05`, drops the mesh: generate it again. A change inside a value,
  such as `mesh.holes[0]["radius"] = 0.1`, is not seen: assign `mesh.holes` again.
- **A `geometry_func` that draws with `gmsh.model.occ` calls `gmsh.model.occ.synchronize()` last**, or it is refused. To
  leave a body out, take it out with `gmsh.model.occ.remove` before that call, not with `gmsh.model.removeEntities`.
- **`bounds` is `(xmin, xmax, ymin, ymax)`**, not the grid's list of one `(min, max)` per axis.
- **A hole** is `{"type": "circle", "center": (x, y), "radius": r}` or
  `{"type": "rectangle", "bounds": (xmin, xmax, ymin, ymax)}`. It may cross a wall or another hole. One that is written
  otherwise, or that removes nothing from the domain, is refused by its place in the list.
- **A disc** is `Mesh2D(domain_type="circle", center=(x, y), radius=r, mesh_size=h)`. The mesh is a polygon inscribed
  in the circle, so its area is below $\pi r^2$ and tends to it as `mesh_size` falls.
- **A polygon**, convex or not, is `Mesh2D(domain_type="polygon", vertices=[(x0, y0), (x1, y1), ...], mesh_size=h)`, its
  corners in order around the boundary, each once. It takes no holes: draw it with them in a `geometry_func`
  (`domain_type="custom"`), with `gmsh.model.occ.cut` and then `gmsh.model.occ.synchronize()`.
- **In three dimensions** `Mesh3D(domain_type="box", bounds=(xmin, xmax, ymin, ymax, zmin, zmax), mesh_size=h)` is used
  the same way, with `no_flux_bc(dimension=3)`.

## Boundary conditions

A mesh carries no boundary conditions until they are assigned, and a problem on a mesh without any is refused when it
is solved. Assign them before the problem is built:

```python
from mfgarchon.geometry.boundary import no_flux_bc

mesh.boundary_conditions = no_flux_bc(dimension=2)
```

No-flux holds on every wall, the pillar's included. [Boundary Conditions](guides/boundary_conditions.md) describes the
kinds and what each means for the two equations; an exit is shown [below](#an-exit).

## The problem

```python
from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian

H = SeparableHamiltonian(
    control_cost=QuadraticControlCost(lambda_=1.0),
    coupling=lambda m: 0.5 * m,  # congestion: a cost that grows with the density
    coupling_dm=lambda m: 0.5 * np.ones_like(m),
)


def bump(x):
    return np.exp(-20 * ((x[0] - 0.4) ** 2 + (x[1] - 0.5) ** 2))


# The library does not rescale a density to mass 1. On a mesh the mass is taken with the weight of each vertex,
# the integral of its hat function.
weights = data.nodal_measure()
at_vertices = (data.vertices[:, 0], data.vertices[:, 1])
mass = weights @ bump(at_vertices)

conditions = Conditions(
    u_terminal=lambda x: (x[0] - 1.6) ** 2 + (x[1] - 0.5) ** 2,  # the crowd is drawn to (1.6, 0.5)
    m_initial=lambda x: bump(x) / mass,
    T=1.0,
)
problem = MFGProblem(model=Model(hamiltonian=H, volatility=0.5), domain=mesh, conditions=conditions, Nt=20)
result = problem.solve()
assert result.converged
```

A callable is handed `x` as a tuple of two arrays, the coordinates of the vertices in the order of `data.vertices`.
That is the grid's convention ([Conventions](CONVENTIONS.md)) with the vertices in place of the grid's nodes.

## Reading the result

```python
assert result.U.shape == (problem.Nt + 1, N)  # one row per time level, one value per vertex
assert result.M.shape == (problem.Nt + 1, N)

measure = problem.spatial_measure()  # the same weights as data.nodal_measure()
for n in (0, problem.Nt // 2, problem.Nt):
    mass_n = measure.integrate(result.M[n])
    mean_x = measure.integrate(result.M[n] * data.vertices[:, 0]) / mass_n
    print(f"t = {problem.tSpace[n]:.2f}: mass {mass_n:.6f}, mean x {mean_x:.3f}")
```

With no-flux walls the mass stays 1 to rounding while the mean position moves towards the target.

A field on a mesh is drawn on its triangles:

```python
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation

triangles = Triangulation(data.vertices[:, 0], data.vertices[:, 1], data.elements)
fig, ax = plt.subplots(figsize=(8, 4))
image = ax.tripcolor(triangles, result.M[-1], shading="gouraud")
ax.set_aspect("equal")
fig.colorbar(image, label="m(T, x)")
```

## An exit

A Dirichlet segment on a side is an exit: the value function takes the given value there, and the density is absorbed,
so mass leaves the room. A segment names a side of the bounding box; every other wall takes the default.

```python
from mfgarchon.geometry.boundary import BCSegment, BCType, mixed_bc

room = Mesh2D(
    domain_type="rectangle",
    bounds=(0.0, 2.0, 0.0, 1.0),
    mesh_size=0.1,
    holes=[{"type": "circle", "center": (1.0, 0.5), "radius": 0.2}],
)
room_data = room.generate_mesh()
room.boundary_conditions = mixed_bc(
    [BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=0.0, boundary="x_max")],
    dimension=2,
    default_bc=BCType.NEUMANN,
)

room_weights = room_data.nodal_measure()
room_mass = room_weights @ bump((room_data.vertices[:, 0], room_data.vertices[:, 1]))
room_conditions = Conditions(
    u_terminal=lambda x: (x[0] - 2.0) ** 2,
    m_initial=lambda x: bump(x) / room_mass,
    T=1.0,
)
with_exit = MFGProblem(
    model=Model(hamiltonian=H, volatility=0.5), domain=room, conditions=room_conditions, Nt=20
)
exit_result = with_exit.solve()

leaving = 1.0 - room_weights @ exit_result.M[-1]
assert leaving > 0  # the mass that has left through the exit by time T
```

### What the crowd costs once some have left

`coupling=lambda m: 0.5 * m` reads the density as it is. Its mass falls as agents leave, so a crowd of the same shape costs
those who stay less. That is congestion as people per unit of area. Where the population is the agents who are still in
the room, the cost reads their own density $m / \int m$ instead. Which one is meant is part of the model, and the library
does not choose it.

A `coupling` cannot take the integral, since it is also read at single points. `source_term_hjb` can: the solve hands it
the density at every vertex. It stands in place of the coupling, and with both the crowd is counted twice:

```python
of_those_left = MFGProblem(
    model=Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0)), volatility=0.5),
    domain=room,
    conditions=room_conditions,
    Nt=20,
    source_term_hjb=lambda t, x, v, m: 0.5 * m / np.sum(room_weights * m),
)
result_of_those_left = of_those_left.solve()
assert result_of_those_left.converged
```

- **The solution may not be unique.** A cost that grows with the density at the point, as $0.5\,m$ does, satisfies the
  [Lasry–Lions condition](CONVENTIONS.md#lasrylions-monotonicity-is-a-condition-on-f-never-on-h). $m / \int m$ need not,
  because two densities can have different masses. `result.converged` then says that the solve reached a solution, not
  that it is the only one.
- **Do not rescale $m$ between the sweeps.** The density with an exit is the solution of its equation, and the mass it has
  lost is the part of the crowd that has left.

## A small volatility

The order-1 pair discretises the drift without upwinding. Where the drift dominates the diffusion on the scale of the
mesh, its density step can come out negative, or let mass in through an exit. Such a step is replaced by a
flux-corrected one, which keeps the mass balance and does neither, unless a sink or a prescribed outflow does:

```python
small = MFGProblem(model=Model(hamiltonian=H, volatility=0.2), domain=mesh, conditions=conditions, Nt=20)
small_result = small.solve()
assert small_result.converged
assert small_result.M.min() >= 0
```

- **Read `result.converged`.** A smaller volatility or a stronger coupling takes more sweeps. At a volatility of 0.1 or less
  on a mesh like this one, a solve can need more than the default 100, or not converge at all.
- **A corrected step can leave nodes at zero**, where a coupling such as `np.log(m)` is not defined.
- **The correction is for order 1 on triangles and tetrahedra.** On a mesh of quadrilaterals or hexahedra, which you bring
  yourself, `problem.solve()` takes the same pair without it, and so does a pair built with `order=2`. **There the density can
  be wrong while `result.converged` is true:** read the warnings in the log, or `result.metadata["fp_negative_density"]`,
  which holds the negative values and the net mass that entered through an exit. What a sink or a prescribed outflow does
  on triangles and tetrahedra is in both too.

## An exit that costs more than the terminal cost

The value function then has a steep layer at the exit. Newton's method, which solves each of its time steps, can fail
there: the solve takes much longer and returns with `result.converged` false, or raises. Expect it at an exit whose cost
is above the value around it, so that agents keep away from it, and more often the larger the difference and the smaller
the volatility. A finer mesh alone does not cure it.

**Compare two meshes.** Where the mesh does not resolve the layer, the solve can converge and let out less mass than
should leave.
