# Boundary Conditions Guide

This guide explains how to specify and apply boundary conditions in MFGArchon.

## Quick Start

```python
import numpy as np
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import (
    dirichlet_bc,
    neumann_bc,
    no_flux_bc,
    mixed_bc,
    BCSegment,
    BCType,
)

# Uniform BC (same on all boundaries)
bc = neumann_bc(dimension=2)  # Zero-flux everywhere

# Dirichlet with specific value
bc = dirichlet_bc(dimension=2, value=0.0)

# A periodic domain is declared by the grid, not by a BC: no BC governs a periodic axis
grid = TensorProductGrid(bounds=[(0.0, 1.0), (0.0, 1.0)], Nx_points=[33, 33], periodic_dims=(0, 1))

# Time-dependent BC
bc = dirichlet_bc(dimension=2, value=lambda t: np.sin(t))
```

## BC Types

A BC type is applied to **both** equations of the MFG system, and for two of them the
condition is *not the same equation on both sides*. This is the HJB/FP adjoint duality, not an
inconsistency: `u` is a value function and `m` is a density, and a reflecting wall for the density
is a Neumann condition for the value function.

| Type | HJB side (on `u`) | FP side (on `m`) | Typical use |
|------|-------------------|------------------|-------------|
| `DIRICHLET` | `u = g` | shared BC: **`m = 0`** (absorbing); a BC passed to the FP solver itself: `m = g` | Exit with exit cost `g`; fixed value |
| `NEUMANN` | `du/dn = g` | see note below | Prescribed boundary data |
| `NO_FLUX` | `du/dn = 0` | **`J.n = 0`**, where `J = v*m - grad(D*m)` (`v*m - D*grad(m)` for a constant D) | Reflecting / insulating wall; the mass-conserving choice |
| `ROBIN` | `alpha*u + beta*du/dn = g` | shared BC: refused; a BC passed to the FP solver itself: **`J.n = (D/beta)(alpha*m - g)`** (FP-FDM's implicit step, FP-FEM) | Mixed condition; a finite-rate exit |
| `FLUX` | none: refused on a shared BC | a BC passed to the FP solver itself: **`J.n = q`**, outward positive (FP-FDM's implicit step, FP-FEM) | A prescribed inflow or outflow |

**A periodic axis is not a BC type.** The domain declares it when it is built (`periodic_dims=` on a
`TensorProductGrid` or a `Hyperrectangle`), and both equations wrap it: `u` and `m` are periodic in that
coordinate. A BC governs only the faces of the other axes. A segment naming a face of a periodic axis is
refused, and on a domain periodic on every axis a BC carrying any segment or a `default_bc` is refused: pass
none, or `BoundaryConditions(dimension=d)`. CONVENTIONS.md § *Periodic axes* states the rule.

`FPParticleSolver` wraps its particles on such an axis. On a `Hyperrectangle`, which has no grid of nodes, it takes
`initial_particles` and a callable drift or none, and refuses an array on nodes. The density it estimates on a
grid's nodes wraps too, and has one value at the two ends of the axis. `kde_method="beta"`, whose kernel does not wrap, is refused
there. *Not yet met: `FPParticleResult.query_density` neither wraps nor corrects a wall (#2183).*

**`DIRICHLET` on a shared BC is an exit** (#2512, convention row 5). One `DIRICHLET(g)` on the
problem or geometry cannot mean `u = g` and `m = g` at once: the HJB reads the exit cost `u = g`,
and the FP solvers that accept DIRICHLET -- FDM, FEM, meshless Galerkin (experimental: CONVENTIONS.md § *The
meshless Galerkin pair is experimental*) and particle -- read an
absorbing wall `m = 0` through `bc_utils.fp_view_of_shared_bc`. FP-FVM, FP-GFDM and FP-SL refuse
DIRICHLET at any `g`, shared or explicit. A BC passed to an FP solver explicitly is the FP's own,
where `DIRICHLET(g)` is a prescribed density `m = g`: `FPFDMSolver(boundary_conditions=...)` and
`FPFEMSolver(boundary_conditions=...)` impose one; the particle FP and meshless Galerkin refuse a nonzero
`g` there ([Issue #2532](https://github.com/derrring/MFGArchon/issues/2532)).

**`FLUX` is the FP's alone** ([Issue #2581](https://github.com/derrring/MFGArchon/issues/2581)). `flux_bc(q)` prescribes the total flux through the wall, `J.n = q`, outward positive: `q > 0` takes mass out, `q < 0` puts it in, and `q = 0` is NO_FLUX. `q` is a constant or a callable `q(t, x)`, read at the level being solved, as a Dirichlet value is. It is not a Neumann condition: where the drift crosses the wall, `J.n = q` is not `-D dm/dn = q`. It has no HJB reading, so a FLUX on the problem or its geometry is refused; give it to the FP solver, `FPFDMSolver(problem, boundary_conditions=flux_bc(...))` (its implicit step) or `FPFEMSolver(...)`, and keep the HJB's condition on the geometry. A step is refused by name where the flux takes the density negative past the gate (`refuse_what_a_flux_takes_negative`); any other step whose own negatives are past the gate is the scheme's, the flux included: FP-FDM's guard refuses it, and FP-FEM corrects it on order-1 simplex meshes and elsewhere keeps its negative values and reports them. Every other solver refuses FLUX.

**A capped exit is the FP's alone too** ([Issue #2581](https://github.com/derrring/MFGArchon/issues/2581)). `BCSegment(..., bc_type=BCType.DIRICHLET, value=0.0, flux_capacity=c)` on a BC passed to `FPFDMSolver` itself caps the exit's outflow at `c` per unit boundary measure: the exit absorbs while its outflow stays below `c`, and holds a queue at `J.n = c` while it would exceed it. It is for a standalone FP solve only, and a coupled solve (`problem.solve`, or any coupled iterator) refuses it: with an HJB that reads `u = g` at the exit it is not an equilibrium. The refusal reads the FP solver the coupled solve is handed, so an object of your own that wraps a capped `FPFDMSolver` and hides its `boundary_conditions` is not refused. FP-FDM takes it on `divergence_upwind`, on its implicit step; it refuses it on a capped face that meets a face not governed by `NO_FLUX`, and with a callable drift or a tensor volatility. FP-FDM refuses a cap on the shared BC, and every other FP solver refuses one on any BC.

**`NO_FLUX` on the FP side is zero *total* flux, not zero gradient.** With drift at the wall the
two differ: `J.n = 0` gives `d(D m)/dn = (v.n) m`, so `dm/dn` is generally **non-zero**. The FDM
divergence-form discretisation enforces the boundary flux as exactly zero
(`add_boundary_no_flux_entries_divergence_centered`), which is what conserves mass. Choosing `du/dn = 0` on
the density instead would leak mass wherever the drift is non-zero at the boundary.

The calculator classes name this distinction explicitly:

| class | condition |
|---|---|
| `ZeroGradientCalculator` | `du/dn = 0` |
| `ZeroFluxCalculator` | `J.n = 0` (mass conservation) |

> **Note on `NEUMANN` on the FP side.** On the problem's shared BC, `neumann_bc(value=g)` is the HJB's
> `du/dn = g`. Every FP solver reads `neumann_bc()` (`g = 0`) as zero flux `J.n = 0`, and refuses a
> non-zero `g`, which says nothing about the agents' mass at the wall: keep `neumann_bc(value=g)` on the
> problem for the HJB, and give the FP solver its own `boundary_conditions=no_flux_bc(...)`
> ([Issue #2512](https://github.com/derrring/MFGArchon/issues/2512), row B3). A shared `ROBIN` is the
> HJB's too and is refused at the FP whatever its coefficients: an FP Robin is a condition on the total
> flux, `J.n = (D/beta)(alpha*m - g)` (see `docs/user/CONVENTIONS.md`). Handed to an FP solver
> explicitly, as in `FPFDMSolver(problem, boundary_conditions=...)`, a NEUMANN would mean `dm/dn = g`,
> which no FP solver implements, so it is refused: use `no_flux_bc()` for a reflecting FP wall. The
> semi-Lagrangian and meshless Galerkin HJB solvers refuse a non-zero `g`
> ([Issue #1686](https://github.com/derrring/MFGArchon/issues/1686)).

### An exit at a finite rate

Agents at a Dirichlet exit leave at once. At a door that lets them through at a rate, they leave in proportion to how many
stand there: `J.n = kappa*m`, with `kappa = D*alpha/beta`. The value function then has `alpha*u + beta*du/dn = g`, where
`g/alpha` is the cost of leaving. Each equation is given its own condition:

```python
import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, mixed_bc


def door(exit_cost):
    at_the_door = BCSegment(name="door", bc_type=BCType.ROBIN, alpha=2.0, beta=0.5, value=2.0 * exit_cost, boundary="x_max")
    return mixed_bc([at_the_door], dimension=1, default_bc=BCType.NO_FLUX)


problem = MFGProblem(
    model=Model(
        hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0), coupling=lambda m: m, coupling_dm=lambda m: 1.0),
        volatility=0.5,
    ),
    domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[41], boundary_conditions=door(exit_cost=0.1)),
    conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.5, T=1.0),
    Nt=40,
)
leaves = FPFDMSolver(problem, boundary_conditions=door(exit_cost=0.0))
result = problem.solve(hjb_solver=HJBFDMSolver(problem), fp_solver=leaves, verbose=False)
```

Where two faces of different conditions meet, a node that a Dirichlet face takes holds its value, and any other takes each
face's flux over that face's piece.

## Mixed Boundary Conditions

For different BC types on different boundaries:

```python
from mfgarchon.geometry.boundary import mixed_bc, BCSegment, BCType
import numpy as np

# Define domain
bounds = np.array([[0, 1], [0, 1]])  # Unit square

# Exit at top (Dirichlet), walls elsewhere (Neumann)
exit_bc = BCSegment(
    name="exit",
    bc_type=BCType.DIRICHLET,
    value=0.0,
    boundary="y_max",  # Top boundary
)
wall_bc = BCSegment(
    name="wall",
    bc_type=BCType.NEUMANN,
    value=0.0,
    # No boundary specified = default for remaining boundaries
)

bc = mixed_bc([exit_bc, wall_bc], dimension=2, domain_bounds=bounds)
```

## Region-Based Boundary Conditions

For complex geometries, you can define BCs using **regions** marked on the geometry rather than boundary identifiers:

```python
import numpy as np

from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BCType, FDMApplicator, mixed_bc_from_regions, no_flux_bc

# Create geometry
geometry = TensorProductGrid(bounds=[(0, 2), (0, 1)], Nx_points=[41, 21], boundary_conditions=no_flux_bc(dimension=2))

# Mark regions on whole faces
geometry.mark_region("inlet", boundary="x_min")
geometry.mark_region("outlet", boundary="x_max")

# Define BCs referencing regions; "default" covers every face no region claims
bc_config = {
    "inlet": BCSegment(name="inlet_bc", bc_type=BCType.DIRICHLET, value=1.0),
    "outlet": BCSegment(name="outlet_bc", bc_type=BCType.NEUMANN, value=0.0),
    "default": BCSegment(name="wall_bc", bc_type=BCType.NO_FLUX),
}

bc = mixed_bc_from_regions(geometry, bc_config)

# Apply BCs (must pass geometry parameter)
field = np.zeros(tuple(geometry.Nx_points))
applicator = FDMApplicator(dimension=2)
padded = applicator.apply(field, bc, domain_bounds=np.array(geometry.bounds), geometry=geometry)
```

**A face-level path imposes one condition per face** (`FDMApplicator`, `pad_array_with_ghosts`, and
the FDM operators the solvers use). On a structured grid, `mixed_bc_from_regions` resolves a region
that covers whole faces, and no part of any other face, to those faces when it builds the BC, so every reader applies it without
needing the geometry (#2472). A face counts as covered when the region holds all of its interior, the
face without the edges it shares with other faces. So whether a strip covers a face depends on the
resolution.

A region that covers only part of a face keeps its region name, and a face-level reader refuses it
where it imposes another condition than the rest of the face, rather than stretching it to the whole face
or dropping it; where it imposes the same condition, the face takes that condition, as for a partial
`region=`. Such a region may not be named like a face
(`"top"`, `"x_max"`), because a reader without the geometry would read the name as that face. The
only region, on every face, is a uniform condition.

### Region Marking Methods

Regions can be marked using boundaries, custom predicates or masks:

```python
# Method 1: Mark using boundary identifier
geometry.mark_region("left_wall", boundary="x_min")

# Method 2: Mark using predicate function
geometry.mark_region("inlet_strip", predicate=lambda x: (x[0] < 0.1) & (x[1] > 0.5))

# Method 3: Combine whole faces in one region, through the grid's union of marked regions
geometry.mark_region("bottom", boundary="y_min")
geometry.mark_region("top", boundary="y_max")
geometry.mark_region("walls", mask=geometry.union_regions("bottom", "top"))
```

Predicates receive grid points as `(N, dimension)` array and must return boolean mask of length `N`.
A name is marked once: a second `mark_region` with the same name raises (`Region 'walls' already
exists`), so a region over several faces is marked whole, as in Method 3.

### Priority Resolution for Overlapping Regions

When regions overlap on a face, **priority** decides which segment governs it (higher number = higher
precedence). With the regions of Method 3, `walls` (both y faces) and `top` (y_max, a whole face, which
may carry a face's name):

```python
from mfgarchon.geometry.boundary import BoundaryConditions

bc_top = BCSegment(name="top_bc", bc_type=BCType.DIRICHLET, value=1.0, region_name="top", priority=2)
bc_walls = BCSegment(name="walls_bc", bc_type=BCType.NO_FLUX, region_name="walls", priority=1)

bc = BoundaryConditions(
    dimension=2,
    segments=[bc_top, bc_walls],  # Order doesn't matter
    default_bc=BCType.NO_FLUX,
    domain_bounds=np.array(geometry.bounds),
)

# y_max is in both regions: top_bc governs it, by priority
# y_min is in walls only: walls_bc governs it
# x_min and x_max are in neither: default_bc governs them
padded = applicator.apply(field, bc, domain_bounds=np.array(geometry.bounds), geometry=geometry)
```

The face-level path and the per-point reader, `bc.get_bc_at_point(point, geometry=geometry)`, give
the same answer here. Build such an overlap from `region_name` segments, as above:
`mixed_bc_from_regions` gives each face of `walls` its own segment, and a face-level reader then
refuses the BC, since the one on `y_max` governs nothing.

**Regions that overlap on part of a face**, such as two strips `x < 0.5` and `x < 0.1`, cannot be
imposed by a face-level path, which refuses them (#2472). On a `TensorProductGrid` they are read per
point, where the higher priority wins at a point both hold, by these solvers and for these conditions:

| a region on part of a face, placed by | `HJBGFDMSolver` | `FPParticleSolver`, array drift (as in a coupled solve) | `FPParticleSolver`, callable drift |
|---|---|---|---|
| `region=` or `sdf_region` | when no condition of the BC is REFLECTING, or a ROBIN with nonzero `alpha` or with `beta` other than 1 | when no condition of the BC is ROBIN or a nonzero NEUMANN | when no condition of the BC is ROBIN or a nonzero NEUMANN |
| `mark_region` | as for `region=`; a marked node at a box corner also holds the adjacent face's corner | as for `region=`; it reads the marked nodes' cells, which reach half a grid spacing past them, onto the adjacent face at a marked corner node | as for `region=`, with the same reach |

A coupled `HJBGFDMSolver` + `FPParticleSolver` solve reads such a region when both of its columns
do. The conditions measured, each as the region's and as the rest's, are DIRICHLET 0, NO_FLUX,
NEUMANN 0 and 0.5, REFLECTING, and ROBIN with `alpha` 1 and 0 (and `beta` 1 and 2).

The table is measured, and holds, for the problem's own BC (not one passed to `FPParticleSolver` as
`boundary_conditions=`, which refuses any NEUMANN and a nonzero DIRICHLET), on the grid's box (no
`implicit_domain=`, which refuses an exit placed by `region=` alone or by `sdf_region`), with
`corner_strategy="priority"`, constant condition values, no `flux_capacity`, the array drift given
as an array of U (not as velocities with `drift_is_precomputed=True`), and a region that holds at
least one grid node. Outside those the table is not measured; the refusals measured there are named
above. On a mesh, the FEM solvers read a `region=` placement per facet
(`BoundaryConditions.segments_for_facets`).

### Boundary-Based vs Region-Based

| Approach | Use When | Example |
|----------|----------|---------|
| **Boundary-based** | Simple geometries, entire boundaries | `boundary="x_min"` |
| **Region-based** | Complex geometries; part of a face only per point on a grid, or per facet on a mesh (above) | `region={"x": (0.0, 0.1)}` |

Both approaches can be mixed in the same BC specification.

## Boundary Naming Convention

| Dimension | Boundaries |
|-----------|------------|
| 1D | `x_min`, `x_max` |
| 2D | `x_min`, `x_max`, `y_min`, `y_max` |
| 3D | `x_min`, `x_max`, `y_min`, `y_max`, `z_min`, `z_max` |
| 4D | those of 3D, `w_min`, `w_max` |

In a `BCSegment`, `axis0_min` is `x_min` in any dimension, `axis1_max` is `y_max`, and so on. A name that is no face of the
box is refused, by the solver that reads it at the latest. `mark_region(boundary=)` takes the names with `x_`, `y_` and
`z_`, and above 3-D `dim3_min`, `dim4_max` and so on.

## Ghost Cell Method (FDM)

For finite difference methods, BCs are enforced via ghost cells:

```python
from mfgarchon.geometry.boundary import pad_array_with_ghosts

bc = neumann_bc(dimension=2)
grid = TensorProductGrid(bounds=[(0.0, 2.0), (0.0, 1.0)], Nx_points=[41, 11], boundary_conditions=bc)

# A field holds one value per node, one axis per coordinate: shape (Nx, Ny).
# The spacing is one value per axis, in the same order.
x, y = grid.meshgrid()
field = x**2 + y
dx, dy = grid.spacing  # 0.05, 0.1
padded = pad_array_with_ghosts(field, bc, spacing=(dx, dy))
assert padded.shape == (41 + 2, 11 + 2)  # one ghost layer on each face
```

For a time-stepping loop, allocate once with `PreallocatedGhostBuffer` instead;
`pad_array_with_ghosts` allocates a new array per call.

### Ghost Cell Formulas

A `TensorProductGrid` puts a node on the wall, so the finite-difference ghost is node-centred: ghost layer `k` sits `(k+1)*dx` outside the wall node `u_b`, its mirror `u_m` the same distance inside, and the condition is imposed by the central difference about the wall node (#1935).

- **Robin** (alpha*u + beta*du/dn = g): `u_ghost = u_m + 2*(k+1)*dx*(g - alpha*u_b)/beta`. `du/dn` is the outward derivative and already carries the wall's direction, so there is no sign factor.
- **Neumann** (du/dn = g): Robin with alpha = 0, beta = 1, so `u_ghost = u_m + 2*(k+1)*dx*g`.
- **No-flux** and **reflecting** (du/dn = 0): `u_ghost = u_m`, the mirror about the wall node. This is the **zero-gradient** ghost, correct for `u` and for the default applicator path. It is *not* the FP mass-conserving wall; see [FP Solvers (FDM)](#fp-solvers-fdm) below.
- **Dirichlet** (u = g), and Robin with beta = 0: `u_ghost = 2*g - u_m` (with `g/alpha` for Robin), the odd reflection about the wall node (#1968).

## Corners

A node where two faces meet belongs to both. If their conditions differ, `corner_strategy` of the
`BoundaryConditions` (also an argument of `mixed_bc`) decides:

- `"priority"` (the default): the node takes the condition of the segment with the higher `priority`; at equal priority a
  DIRICHLET goes before the others, then a segment placed on a face before one that is not, and then the one listed first.
- `"average"` and `"mollify"` do not say which condition holds, so a solver that needs one at the node refuses them there.

`reflect_velocity` and a geometry's `get_boundary_normal` take a corner strategy of their own, for the normal at a corner.

`pad_array_with_ghosts` fills the axes in order, and a corner ghost holds the last axis's value. A stencil along one axis
does not read it; a cross derivative does.

## Time-Dependent BCs

A callable value is `g(t, x)`, time first, like every callable the library accepts (see
`docs/user/CONVENTIONS.md`, § *Callable signatures*). It names what it reads, `(t, x)`, `(x)`, or `(t)` (or
`time`), and the library calls it by name; any other parameter needs a default, and keeps it. One that puts `x`
before `t`, has a parameter without a default named otherwise, or takes `*args` or `**kwargs`, which a call by name
never reaches, is refused when the segment is built (#2512, #2296).

BCs can vary with time:

```python
# Time-varying Dirichlet
def inlet_profile(t):
    return 1.0 - np.exp(-t)

bc = dirichlet_bc(dimension=2, value=inlet_profile)

# Apply at specific time
padded = pad_array_with_ghosts(field, bc, time=0.5, spacing=(dx, dy))
```

For spatially-varying BCs, `x` is one boundary point, a coordinate tuple:

```python
# Function of time and position
def inlet_profile(t, x):
    return np.sin(np.pi * x[1]) * np.exp(-t)

exit_bc = BCSegment(
    name="exit",
    bc_type=BCType.DIRICHLET,
    value=inlet_profile,
    boundary="x_max",
)
```

Not every method can read every form. Each refuses, when it first reads the value, one that declares what it does
not have:
- a method that reads one value per face, such as the FDM ghost layer, has no point to pass, so it refuses a value
  that declares `x`, even with a default: write `g(t)` if the value does not vary along the face;
- FEM's Robin and Neumann loads read one constant per segment, so they refuse a callable that declares `t` or `x`;
- FEM's Dirichlet nodes, the meshless Galerkin solvers and HJB-GFDM pass both, so they read `inlet_profile(t, x)` above.

A boundary value is a function you write, a `def` or a `lambda` (or a `functools.partial` of one), since its
parameter names are what tell the library what it reads. A partial that freezes by position freezes the first
parameter, whichever it is: `partial(g, 0.25)` fixes `t` for `g(t, x)`, and `x` for a `g(x, t)`. One that freezes a slot by keyword is refused, since the slot passed by name would override it: write `lambda x: g(x=x, t=0.25)` instead. Any other callable is refused when the segment is built:
a SciPy interpolant, a class instance, a bound method, a builtin or NumPy ufunc, a vectorized or jax-wrapped
function. Wrap it in a function that names what it reads. An interpolant over time data takes `(x, ...)` and would
read the time data at the position, so for `s = CubicSpline(times, values)` or `s = interp1d(times, values)` pass
`value=lambda t: s(t)`; for `np.sin`, `value=lambda t: np.sin(t)`. A callable that reads space is wrapped as `value=lambda x: f(x)`, and one that reads both as a function of `(t, x)` that passes each argument to the parameter that reads it.

## Lazy Dimension Binding

BCs can be created without specifying dimension, then bound when attached to geometry:

```python
# Create BC without dimension
bc = neumann_bc()  # dimension=None

# The grid binds a copy to its own dimension; `bc` itself stays unbound
grid = TensorProductGrid(bounds=[(0, 1), (0, 1)], Nx_points=[51, 51], boundary_conditions=bc)
assert grid.boundary_conditions.dimension == 2

# An assignment binds in the same way
grid.boundary_conditions = dirichlet_bc(value=0.0)
```

The assignment is for a grid no problem holds yet. Once a problem is built from the grid, the grid refuses it, as it
refuses every write (#3092): build a new grid with the conditions you want, and a new problem from it.

## Solver-Specific Notes

### HJB Solvers (FDM)

At a Neumann or no-flux wall the node keeps the equation, and the one-sided difference across the wall reads the ghost. At a
Dirichlet wall the node's equation is `u = g`.

### FP Solvers (FDM)

**Mass conservation at a no-flux wall does not come from ghost values.** The divergence-form
discretisation writes a conservation row for the wall cell with the wall-face flux set to zero
(`add_boundary_no_flux_entries_divergence_centered`), which is what makes `J.n = 0` exact. That row does
not constrain `dm/dn`: where a constant drift `v` meets the wall, the stationary density is proportional to `exp(v*x/D)`, whose
slope there is `v*m/D`.

`ghost = interior` is the **zero-gradient** construction, and it is not mass-conserving for the FP
equation: it gives `J.n = v*m_interior`, which vanishes only when `v = 0`. It is what
`ZeroGradientCalculator` does. `ZeroFluxCalculator` constructs
`ghost = interior*(2D + v*dx)/(2D - v*dx)`, so that the total flux vanishes.

- Dirichlet BC: the wall row is the identity, `m = value`, not a ghost -- 0 on a shared BC, where the
  wall is an exit (absorbing), and `g` on a BC passed to `FPFDMSolver(boundary_conditions=...)` itself.

### Particle Methods

Particles are reflected at boundaries:
- Normal reflection for no-flux
- Absorption for Dirichlet: the particle leaves, with its mass

## Periodic domains: model compatibility

The two ends of a periodic axis are one point. So a potential, a source, an initial density or a terminal value must have
one value there, and `V(x) = C*x` on `[0, L]` has two. The library refuses such a function by name where it compares the
two values, which it does not do everywhere: HJB-SL above 1-D solves with this potential and gives no warning.
`docs/user/CONVENTIONS.md`, § *Counts: intervals versus points*, says what is compared.

A function whose slope jumps across the seam is accepted. The quadratic potential $V(x) = C(x - L/2)^2$ has the value
$CL^2/4$ at both ends and the slopes $-CL$ and $+CL$: the model then has a kink at the seam, as it would have at any
other point, and the solution is less smooth there.

If the kink is not meant, use a smooth periodic function:

```python
import numpy as np

C, L = 1.0, 2.0  # the potential's height, the length of the domain

# A kink at the seam
V_quad = lambda x: C * (x[0] - L/2)**2

# Smooth across the seam
V_periodic = lambda x: C/2 * (1 + np.cos(2 * np.pi * x[0] / L))
# V_min = 0 at center, V_max = C at boundaries
# dV/dx = 0 at x = 0 and at x = L
```

### Decision Guide

| Physical Setup | Recommended BC | Potential Form |
|----------------|----------------|----------------|
| Bounded domain with walls | No-flux (Neumann) | Quadratic $V \propto r^2$ |
| Infinite periodic lattice | Periodic axes (`periodic_dims=`) | Cosine $V \propto \cos(kx)$ |
| Torus topology | Periodic axes (`periodic_dims=`) | Cosine $V \propto \cos(kx)$ |

If a function of your model is not periodic, the domain is not either: use walls.

## Binding and padding

- In a time-stepping loop use `PreallocatedGhostBuffer`: `pad_array_with_ghosts` allocates an array on every call.
- `pad_array_with_ghosts` reads the dimension off the array, so `neumann_bc()` without a dimension pads as
  `neumann_bc(dimension=2)` does.
- A segment that selects its nodes by coordinates (`region=`) needs `domain_bounds` or `geometry=`, and one that does by a
  function (`sdf_region=`) needs the grid. One that names a face with `boundary=` needs neither.

## See Also

- `mfgarchon.geometry.boundary` module documentation
