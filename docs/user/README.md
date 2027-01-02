# MFGArchon User Documentation

**Research-grade Mean Field Games solver**

---

## Get Started

```python
import numpy as np
from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import neumann_bc

# 1. The game: H(t, x, p, m) = |p|^2/2 - f(m), where f(m) = 0.1 m is a congestion cost
H = SeparableHamiltonian(
    control_cost=QuadraticControlCost(lambda_=1.0),
    coupling=lambda m: 0.1 * m,
    coupling_dm=lambda m: 0.1 * np.ones_like(m),
)
model = Model(hamiltonian=H, volatility=0.1)

# 2. The domain, with its boundary conditions
domain = TensorProductGrid(
    bounds=[(0.0, 1.0)], Nx_points=[51],
    boundary_conditions=neumann_bc(dimension=1),
)

# 3. The data: terminal value, initial density and horizon
def bump(x):
    return np.exp(-5 * (x[0] - 0.5) ** 2)

mass = domain.integrate(bump(domain.meshgrid()))

conditions = Conditions(
    u_terminal=lambda x: np.zeros_like(x[0]),
    m_initial=lambda x: bump(x) / mass,  # the library does not rescale a density to mass 1
    T=1.0,
)

# 4. Assemble and solve
problem = MFGProblem(model=model, domain=domain, conditions=conditions, Nt=20)
result = problem.solve()
```

Full tutorial: [Quickstart](quickstart.md)

---

## Documentation Map

### Tutorials (`examples/tutorials/`)

Step-by-step learning from basics to advanced:

| Tutorial | Topic |
|:---------|:------|
| [01 - Hello MFG](../../examples/tutorials/01_hello_mfg.ipynb) | First MFG solve |
| [02 - Custom Hamiltonian](../../examples/tutorials/02_custom_hamiltonian.ipynb) | Non-quadratic control |
| [03 - 2D Geometry](../../examples/tutorials/03_2d_geometry.ipynb) | Multi-dimensional problems |
| [04 - Solver Configuration](../../examples/tutorials/04_solver_configuration.ipynb) | Settings of a solve |
| [05 - Problem Variations](../../examples/tutorials/05_problem_variations.ipynb) | Parameter studies |

### Guides

| Guide | Content |
|:------|:--------|
| [Quickstart](quickstart.md) | 5-minute setup |
| [Conventions](CONVENTIONS.md) | Signs, volatility vs diffusion, callable signatures, array layout — the one place each convention is stated |
| [Multi-Dimensional Problems](multidimensional_mfg_guide.md) | The grid, callables and results in two and three dimensions |
| [Boundary Conditions](guides/boundary_conditions.md) | BC types, mixed BC, ghost cells, periodic compatibility |
| [Solving on a Mesh](mesh_domains.md) | A domain that is not a box: building the mesh, its boundary conditions, reading the result |
| [Choosing a Numerical Method](numerical_methods.md) | The default, the other schemes, what each accepts and its known limits |
| [Writing a Part of Your Own](your_own_parts.md) | Your own solver of a step, linear solve, stencil, numerical Hamiltonian, solver or loop |
| [Signed Distance Functions](sdf_utilities.md) | Shapes, their unions and intersections, gradients |
| [Particle Interpolation](particle_interpolation.md) | Between a grid field and scattered positions |

### Examples

[The index of `examples/`](../../examples/README.md) lists every script: one feature each, and whole models.

---

## Key Concepts

### Problem Definition

A problem is assembled from three components and a time discretisation:
1. **`Model`** — the game: the Hamiltonian (`SeparableHamiltonian`: control cost, potential,
   coupling) and the volatility
2. **`Conditions`** — the data: terminal value `u_terminal`, initial density `m_initial`, horizon `T`
3. **Domain** (`TensorProductGrid`) — the grid and its boundary conditions
4. **`MFGProblem(model=..., domain=..., conditions=..., Nt=...)`** — the assembly

Which component owns which parameter, and the sign of every term: [Conventions](CONVENTIONS.md).

### Solving

```python
# Default: finite differences (upwind) on a grid, coupled by a damped fixed-point iteration
result = problem.solve()

# With scheme selection
from mfgarchon.types import NumericalScheme
result = problem.solve(scheme=NumericalScheme.FDM_UPWIND)

# With custom parameters
result = problem.solve(max_iterations=200, tolerance=1e-5, verbose=True)
```

### Results

```python
result.U          # Value function u(t,x), shape (Nt+1, Nx_points) in 1-D, (Nt+1, *Nx_points) in general
result.M          # Density m(t,x), same shape
result.converged  # Boolean
result.iterations # Number of fixed-point iterations
```

---

## Prerequisites

MFGArchon assumes familiarity with:
- Mean Field Games (HJB-FP coupled systems, Nash equilibria)
- Numerical PDEs (finite difference methods, stability)
- Python (NumPy, scientific computing)
