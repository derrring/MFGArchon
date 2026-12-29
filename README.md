# MFGArchon: Mean Field Games Framework

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![CI/CD](https://github.com/derrring/MFGArchon/actions/workflows/ci.yml/badge.svg)](https://github.com/derrring/MFGArchon/actions/workflows/ci.yml)
[![python-compat](https://img.shields.io/github/actions/workflow/status/derrring/MFGArchon/python-compat.yml?branch=main&label=python-compat)](https://github.com/derrring/MFGArchon/actions/workflows/python-compat.yml)
[![Release](https://img.shields.io/github/v/release/derrring/MFGArchon)](https://github.com/derrring/MFGArchon/releases)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19251867.svg)](https://doi.org/10.5281/zenodo.19251867)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/derrring/MFGArchon/blob/main/LICENSE)

A Python framework for Mean Field Games: state the problem once, and solve the coupled Hamilton–Jacobi–Bellman and
Fokker–Planck equations with a method you can choose or replace.

---

## Quick Start

### Installation

```bash
git clone https://github.com/derrring/mfgarchon.git
cd mfgarchon
pip install -e .
```

### Your First MFG Solution

```python
import numpy as np
from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import neumann_bc

# Model: game rules (Hamiltonian + diffusion)
model = Model(
    hamiltonian=SeparableHamiltonian(
        control_cost=QuadraticControlCost(lambda_=1.0),
        coupling=lambda m: 0.1 * m,
        coupling_dm=lambda m: 0.1 * np.ones_like(m),
    ),
    volatility=0.1,
)

# Domain: spatial grid with boundary conditions
domain = TensorProductGrid(
    bounds=[(0.0, 1.0)], Nx_points=[51],
    boundary_conditions=neumann_bc(dimension=1),
)

# Conditions: initial density + terminal cost + time horizon
def bump(x):
    return np.exp(-5 * (x[0] - 0.5) ** 2)

mass = domain.integrate(bump(domain.meshgrid()))

conditions = Conditions(
    u_terminal=lambda x: np.zeros_like(x[0]),
    m_initial=lambda x: bump(x) / mass,  # the library does not rescale a density to mass 1
    T=1.0,
)

# Create and solve
problem = MFGProblem(model=model, domain=domain, conditions=conditions, Nt=20)
result = problem.solve()
print(f"Converged: {result.converged} in {result.iterations} iterations")
```

---

## Key Features

- **One problem, stated once** - `Model` (the game) + a domain (the space) + `Conditions` (the data), then `problem.solve()`
- **Your own terms** - a Hamiltonian, its coupling, a potential, sources, a volatility that varies in time and space, given as callables
- **Your own solvers** - `problem.solve(hjb_solver=..., fp_solver=...)` takes a pair of your own; the solvers' settings are their constructors' arguments
- **Grids, meshes and networks** - boxes in any dimension, periodic axes, [triangular meshes with holes](docs/user/mesh_domains.md), and [graphs](docs/user/tutorial_network_mfg.md)
- **Boundary conditions** - walls, exits and mixed boundaries, declared once, on the domain, and read by both equations

---

## Documentation

**Tutorials** (`examples/tutorials/`) — Jupyter notebooks with math + code:
- [01 - Hello MFG](examples/tutorials/01_hello_mfg.ipynb) - Your first MFG solve
- [02 - Custom Hamiltonian](examples/tutorials/02_custom_hamiltonian.ipynb) - Non-quadratic control
- [03 - 2D Geometry](examples/tutorials/03_2d_geometry.ipynb) - Multi-dimensional problems
- [04 - Solver Configuration](examples/tutorials/04_solver_configuration.ipynb) - Settings of a solve
- [05 - Problem Variations](examples/tutorials/05_problem_variations.ipynb) - parameter studies and solution comparison

**Guides** (`docs/user/guides/`):
- [Boundary Conditions](docs/user/guides/boundary_conditions.md) - BC types, mixed BC, ghost cells

---

## Numerical Methods

**The default.** `problem.solve()` uses upwind finite differences on a grid and order-1 finite elements on a mesh, for
both equations, coupled by a damped fixed-point iteration.

**Everything else is experimental.** It runs, with known limits, and is not yet held to the checks the default has to
pass. [Choosing a Numerical Method](docs/user/numerical_methods.md) says what the schemes accept and their known limits;
the docstring of a class does so for a method that is not on that page.

- **Schemes for both equations**: finite volumes (upwind, MUSCL), centred differences, semi-Lagrangian
- **Single solvers**: GFDM and WENO for the value function, particles for the density, a meshless Galerkin pair
- **Couplings**: fictitious play, block iterations, Newton on the coupled system, regime switching, games on a graph, homotopy continuation

See [CHANGELOG.md](CHANGELOG.md) for version history.

---

## Installation

```bash
pip install "git+https://github.com/derrring/MFGArchon"                        # everything the default needs on a grid
pip install "mfgarchon[nn] @ git+https://github.com/derrring/MFGArchon"        # + PyTorch
pip install "mfgarchon[all] @ git+https://github.com/derrring/MFGArchon"       # + PyTorch, JAX, Numba, CVXPY, plotting and profiling tools
pip install gmsh                                                               # + Gmsh, which builds the meshes
```

**Default install** includes: NumPy, SciPy, Matplotlib, Rich, Pydantic, scikit-fem, meshio, igraph, Plotly, pandas, h5py, nbformat, psutil.

**Requires**: Python 3.12+

---

## Citation

If you use MFGArchon in your research, please cite it. You can use GitHub's
"Cite this repository" button in the sidebar, or use the following BibTeX:

```bibtex
@software{MFGArchon2025,
  title={{MFGArchon}: A Research-Grade Framework for Mean Field Games},
  author={Wang, Jiongyi},
  year={2025},
  doi={10.5281/zenodo.19251867},
  url={https://github.com/derrring/MFGArchon}
}
```

See [CITATION.cff](CITATION.cff) for the machine-readable citation metadata.

---

## Contributing

Contributions welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## License

MIT License - see [LICENSE](LICENSE) for details.

**Copyright** (c) 2025-2026 Jeremy Jiongyi Wang
