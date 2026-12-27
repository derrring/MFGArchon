# MFGArchon Quickstart

**Get started with MFGArchon in 5 minutes**

---

## Prerequisites

MFGArchon assumes you understand:
- **Mean Field Games**: HJB-FP coupled systems, Nash equilibria
- **Numerical PDEs**: Finite difference methods, stability
- **Python**: NumPy and basic scientific computing

---

## Installation

```bash
git clone https://github.com/derrring/mfgarchon.git
cd mfgarchon
pip install -e .
```

---

## Your First MFG Solution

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

print(f"Converged: {result.converged} in {result.iterations} iterations")
print(f"U shape: {result.U.shape}")  # value function, (Nt+1, Nx_points) = (21, 51)
print(f"M shape: {result.M.shape}")  # density, same shape
```

### Custom Solver Parameters

```python
result = problem.solve(
    max_iterations=200,
    tolerance=1e-5,  # below 1e-6, tighten the HJB solver's newton_tolerance with it
    verbose=True,
)
```

---

## 2D Example

```python
from mfgarchon.geometry.boundary import no_flux_bc

# 2D domain with reflecting boundaries
domain_2d = TensorProductGrid(
    bounds=[(0.0, 1.0), (0.0, 1.0)],
    Nx_points=[21, 21],
    boundary_conditions=no_flux_bc(dimension=2),
)

# In 2D x holds two coordinates, and each condition returns one number per point
def bump_2d(x):
    return np.exp(-5 * sum((xi - 0.5) ** 2 for xi in x))

mass_2d = domain_2d.integrate(bump_2d(domain_2d.meshgrid()))

conditions_2d = Conditions(
    u_terminal=lambda x: 0.0,
    m_initial=lambda x: bump_2d(x) / mass_2d,
    T=1.0,
)

problem_2d = MFGProblem(model=model, domain=domain_2d, conditions=conditions_2d, Nt=20)
result_2d = problem_2d.solve()
```

---

## Visualize Results

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].imshow(result.U, aspect="auto", cmap="viridis")
axes[0].set_title("Value Function u(t,x)")
axes[0].set_xlabel("x")
axes[0].set_ylabel("t")

axes[1].imshow(result.M, aspect="auto", cmap="hot")
axes[1].set_title("Density m(t,x)")
axes[1].set_xlabel("x")
axes[1].set_ylabel("t")

plt.tight_layout()
plt.show()
```

---

## Next Steps

- **[Tutorials](../../examples/tutorials/)** - Step-by-step learning (01-05)
- **[Basic Examples](../../examples/basic/)** - Single-concept demonstrations
- **[Multi-Dimensional Problems](multidimensional_mfg_guide.md)** - Two and three dimensions
- **[Boundary Conditions Guide](guides/boundary_conditions.md)** - BC types and usage
- **[Advanced Examples](../../examples/advanced/)** - Research-grade problems
- **[Solving on a Mesh](mesh_domains.md)** - A domain that is not a box
- **[Choosing a Numerical Method](numerical_methods.md)** - The default, the other schemes and their limits

---

## Common Questions

**Q: Which solver does `problem.solve()` use?**
A: On a grid, finite differences (upwind) for both equations, coupled by a damped fixed-point iteration; on a mesh, order-1 finite elements. Use `problem.solve(scheme=...)` for another method.

**Q: How do I check convergence?**
```python
if result.converged:
    print(f"Converged in {result.iterations} iterations")
else:
    print("Did not converge — increase max_iterations")
```

**Q: Where do I get help?**
- [GitHub Issues](https://github.com/derrring/mfgarchon/issues) - Report bugs
