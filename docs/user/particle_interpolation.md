# Particle Interpolation Utilities

**Feature**: Convert between grid and particle representations
**Import from**: `mfgarchon.utils.numerical` (defined in `mfgarchon/utils/numerical/particle/interpolation.py`)

---

## Overview

Three functions convert between the two representations:

- `interpolate_grid_to_particles()` reads a field given on a regular grid at scattered positions;
- `interpolate_particles_to_grid()` builds a grid field from values, or from a density, carried by scattered positions;
- `estimate_kde_bandwidth()` returns the bandwidth factor of Scott's or Silverman's rule.

A grid field has one axis per coordinate, shape `(Nx,)`, `(Nx, Ny)` or `(Nx, Ny, Nz)`. Positions have shape `(N,)` or
`(N, 1)` in 1D and `(N, d)` in `d` dimensions. One to three dimensions are supported; another raises `ValueError`.

---

## Quick Start

```python
from mfgarchon.utils.numerical import (
    interpolate_grid_to_particles,
    interpolate_particles_to_grid,
    estimate_kde_bandwidth,
)
import numpy as np

# Grid → Particles
x_grid = np.linspace(0, 1, 51)
u_grid = np.exp(-10 * (x_grid - 0.5)**2)
particles = np.random.uniform(0, 1, 100)
u_particles = interpolate_grid_to_particles(u_grid, grid_bounds=(0, 1), particle_positions=particles)

# Particles → Grid
u_grid_reconstructed = interpolate_particles_to_grid(
    u_particles, particles, grid_shape=(51,), grid_bounds=(0, 1), method="rbf"
)
```

---

## Grid → Particles: `interpolate_grid_to_particles()`

### 1D Example

```python
# Define grid values
x = np.linspace(0, 1, 51)
u = np.sin(2 * np.pi * x)

# Interpolate to particles
particles = np.array([0.25, 0.5, 0.75])
u_particles = interpolate_grid_to_particles(
    grid_values=u,
    grid_bounds=(0, 1),
    particle_positions=particles,
    method="linear"  # or "nearest"
)

print(u_particles)  # [1.0, 0.0, -1.0] (approximately)
```

### 2D Example

```python
# Create 2D grid
x = y = np.linspace(0, 1, 51)
X, Y = np.meshgrid(x, y, indexing='ij')
u_grid = np.exp(-10 * ((X - 0.5)**2 + (Y - 0.5)**2))

# Random particles
particles = np.random.uniform(0, 1, (100, 2))

# Interpolate
u_particles = interpolate_grid_to_particles(
    grid_values=u_grid,
    grid_bounds=((0, 1), (0, 1)),
    particle_positions=particles,
    method="linear"
)
```

### Methods

- **`linear`** (default): piecewise linear in each coordinate, continuous.
- **`nearest`**: the value of the nearest node, discontinuous.
- **`cubic`** is accepted and interpolates linearly: the result equals `linear`'s. No cubic path exists.
- **Spell the method.** In 1D the name goes to SciPy's `RegularGridInterpolator`, which refuses one it does not know;
  in 2D a name outside these three is read as `nearest` and in 3D as `linear`, with no error (#3222).

### What it reads

- **A position outside the grid's box reads 0**, with no error, whatever the field is there (#3222).
- **The nodes are taken uniform over `grid_bounds`**, `np.linspace(lo, hi, n)` per axis. For a graded grid pass its
  node coordinates as `grid_axes=(x, y, ...)`; without them its values are misplaced.

---

## Particles → Grid: `interpolate_particles_to_grid()`

### Methods

The three examples use the same scattered data:

```python
particles = np.random.uniform(0, 1, 200)
values = np.sin(2 * np.pi * particles)
```

#### RBF (Radial Basis Functions)

An interpolant through the values, evaluated at the nodes. Smooth, and the slowest of the three.

```python
u_grid = interpolate_particles_to_grid(
    particle_values=values,
    particle_positions=particles,
    grid_shape=(51,),
    grid_bounds=(0, 1),
    method="rbf",
    kernel="thin_plate_spline"
)
```

`kernel` (default `"thin_plate_spline"`) and `epsilon` are handed to `scipy.interpolate.RBFInterpolator`. Its
`"gaussian"` and `"multiquadric"` kernels need a shape parameter, `epsilon=`, and raise `ValueError` without one.

#### KDE (Kernel Density Estimation)

Returns the density of the positions, a Gaussian kernel estimate that integrates to 1 over the whole space.
**`particle_values` is not read by this method**: every particle counts once.

```python
m_grid = interpolate_particles_to_grid(
    particle_values=values,
    particle_positions=particles,
    grid_shape=(51,),
    grid_bounds=(0, 1),
    method="kde",
    bandwidth=0.1  # or None for Scott's rule
)
```

`bandwidth` is a factor of the sample's spread, as in `scipy.stats.gaussian_kde`, and not a width in the units of
`x`. Where the kernel is too narrow for the grid to resolve, the particles are deposited on the grid's nodes instead
and a warning is logged.

#### Nearest Neighbor

Each node takes the value of the nearest particle. Fast, discontinuous.

```python
u_grid = interpolate_particles_to_grid(
    particle_values=values,
    particle_positions=particles,
    grid_shape=(51,),
    grid_bounds=(0, 1),
    method="nearest"
)
```

---

## Bandwidth Estimation: `estimate_kde_bandwidth()`

The positions have shape `(N, d)`, in 1D too: `(N, 1)`.

### Scott's Rule (Default)

$N^{-1/(d+4)}$:

```python
particles = np.random.randn(100, 2)
bw = estimate_kde_bandwidth(particles, method="scott")
```

### Silverman's Rule

$\left(N (d+2)/4\right)^{-1/(d+4)}$:

```python
bw = estimate_kde_bandwidth(particles, method="silverman")
```

---

## Use Cases

### 1. Visualization

```python
# Show scattered values on a regular grid
import matplotlib.pyplot as plt

particles = np.random.uniform(0, 1, (300, 2))
values = np.sin(2 * np.pi * particles[:, 0]) * np.cos(2 * np.pi * particles[:, 1])
u_grid = interpolate_particles_to_grid(
    values, particles,
    grid_shape=(100, 100),
    grid_bounds=((0, 1), (0, 1)),
    method="rbf"
)

# Axis 0 of the field is x, so it is transposed for imshow
plt.imshow(u_grid.T, origin='lower', extent=[0, 1, 0, 1])
plt.colorbar()
plt.scatter(particles[:, 0], particles[:, 1], c='red', s=1, alpha=0.5)
plt.show()
```

### 2. Initial Condition Generation

```python
# Start with a grid-based m0, convert to particles
x = np.linspace(0, 1, 101)
m0_grid = np.exp(-50 * (x - 0.5)**2)

# Sample particles from m0 by inverting its cumulative distribution
cdf = np.cumsum(m0_grid)
cdf = cdf / cdf[-1]
particles = np.interp(np.random.uniform(0, 1, 1000), cdf, x)

# Get values at particle positions
m0_particles = interpolate_grid_to_particles(
    m0_grid,
    grid_bounds=(0, 1),
    particle_positions=particles
)
```

---

## API Reference

### `interpolate_grid_to_particles()`

```text
interpolate_grid_to_particles(
    grid_values: NDArray[np.floating],
    grid_bounds: tuple[float, float] | tuple[tuple[float, float], ...],
    particle_positions: NDArray[np.floating],
    method: str = "linear",  # "linear", "cubic" or "nearest"
    *,
    grid_axes: Sequence[NDArray[np.floating]] | None = None,
) -> NDArray[np.floating]
```

**Parameters**:
- `grid_values`: Values on regular grid (1D, 2D, or 3D array)
- `grid_bounds`: Grid bounds (1D: `(xmin, xmax)`, 2D: `((xmin, xmax), (ymin, ymax))`)
- `particle_positions`: Particle positions (shape: `(N,)` for 1D, `(N, d)` for d-D)
- `method`: Interpolation method
- `grid_axes`: The node coordinates per dimension, for a grid that is not uniform over `grid_bounds`

**Returns**: Values at particle positions (shape: `(N,)`)

---

### `interpolate_particles_to_grid()`

```text
interpolate_particles_to_grid(
    particle_values: NDArray[np.floating],
    particle_positions: NDArray[np.floating],
    grid_shape: tuple[int, ...],
    grid_bounds: tuple[float, float] | tuple[tuple[float, float], ...],
    method: Literal["rbf", "kde", "nearest"] = "rbf",
    *,
    grid_axes: Sequence[NDArray[np.floating]] | None = None,
    **kwargs,
) -> NDArray[np.floating]
```

**Parameters**:
- `particle_values`: Values at particles (shape: `(N,)`); not read by `method="kde"`
- `particle_positions`: Particle positions (shape: `(N,)` or `(N, d)`)
- `grid_shape`: Output grid shape (e.g., `(51,)` for 1D, `(51, 51)` for 2D)
- `grid_bounds`: Grid bounds
- `method`: Interpolation method
- `grid_axes`: The node coordinates per dimension, for a grid that is not uniform over `grid_bounds`
- `**kwargs`: Method-specific parameters
  - RBF: `kernel`, `epsilon`
  - KDE: `bandwidth`

**Returns**: Grid values (shape: `grid_shape`)

---

### `estimate_kde_bandwidth()`

```text
estimate_kde_bandwidth(
    particle_positions: NDArray[np.floating],  # shape (N, d)
    method: Literal["scott", "silverman"] = "scott",
) -> float
```
