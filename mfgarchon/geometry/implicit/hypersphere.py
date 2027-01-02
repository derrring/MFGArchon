"""
Hypersphere Domain (Ball in n-D)

Hypersphere: All points within distance r from center c
    D = {x ∈ ℝ^d : ||x - c|| ≤ r}

Common uses:
- 2D: Circle (e.g., circular obstacles)
- 3D: Sphere (e.g., spherical regions)
- nD: Hypersphere (e.g., safe zones in high-D)

Advantages:
- Exact signed distance function (O(d) complexity)
- Rotationally symmetric
- Natural for radial problems
- Usable as an obstacle
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .implicit_domain import _NO_SURFACE, ImplicitDomain, _closed_inside, _closed_outside, _surface_tag


class Hypersphere(ImplicitDomain):
    """
    Hypersphere (ball) in n dimensions.

    Domain: D = {x ∈ ℝ^d : ||x - c|| ≤ r}

    Signed distance function (exact):
        φ(x) = ||x - c|| - r

    where c is the center and r is the radius.

    Attributes:
        center: Center point - array of shape (d,)
        radius: Radius (positive scalar)
        dimension: Spatial dimension

    Example:
        >>> # 2D unit circle centered at origin
        >>> circle = Hypersphere(center=[0, 0], radius=1.0)
        >>> circle.contains([0.5, 0.5])  # True

        >>> # 4D hypersphere
        >>> sphere_4d = Hypersphere(center=[0]*4, radius=1.0)
        >>> particles = sphere_4d.sample_uniform(10000)
        >>> assert particles.shape == (10000, 4)
    """

    def __init__(self, center: NDArray[np.float64] | Sequence[float], radius: float) -> None:
        """
        Initialize hypersphere domain.

        Args:
            center: Center point - array-like of shape (d,)
            radius: Radius (must be positive)

        Raises:
            ValueError: If radius is not a positive, finite scalar

        Example:
            >>> # 2D circle at (1, 2) with radius 0.5
            >>> circle = Hypersphere(center=[1.0, 2.0], radius=0.5)

            >>> # 3D sphere at origin with radius 2
            >>> sphere = Hypersphere(center=[0, 0, 0], radius=2.0)
        """
        self.center = np.asarray(center, dtype=float)
        self.radius = float(radius)

        if self.radius <= 0:
            raise ValueError(f"Radius must be positive, got {radius}")

        # radius=inf/nan passes the `<= 0` check (its comparisons are False) and would give an infinite bounding box, so
        # NaN in rejection sampling. Refused.
        if not np.isfinite(self.radius):
            raise ValueError(f"Radius must be finite, got {radius}")

        if self.center.ndim != 1:
            raise ValueError(f"Center must be 1D array, got shape {self.center.shape}")

        self._dimension = len(self.center)

    @property
    def dimension(self) -> int:
        """Spatial dimension of the hypersphere."""
        return self._dimension

    def signed_distance(self, x: NDArray[np.float64]) -> float | NDArray[np.float64]:
        """
        Compute exact signed distance to hypersphere.

        For a point x, center c, and radius r:
            φ(x) = ||x - c|| - r

        Args:
            x: Point(s) - shape (d,) or (N, d)

        Returns:
            Signed distance(s) - scalar float or array of shape (N,)

        Complexity:
            O(d) per point

        Example:
            >>> sphere = Hypersphere(center=[0, 0], radius=1.0)
            >>> sphere.signed_distance([0, 0])       # -1.0 (center)
            >>> sphere.signed_distance([1, 0])       #  0.0 (boundary)
            >>> sphere.signed_distance([2, 0])       #  1.0 (outside)
            >>> sphere.signed_distance([0.5, 0])     # -0.5 (inside)
        """
        x = np.asarray(x, dtype=float)
        is_single = x.ndim == 1

        if is_single:
            x = x.reshape(1, -1)

        if x.shape[1] != self.dimension:
            raise ValueError(f"Point dimension {x.shape[1]} does not match domain dimension {self.dimension}")

        # Euclidean distance from center
        distances = np.linalg.norm(x - self.center, axis=1)

        # Signed distance: dist - radius
        sd = distances - self.radius

        return sd[0] if is_single else sd

    def get_bounding_box(self) -> NDArray[np.float64]:
        """
        Get axis-aligned bounding box containing the hypersphere.

        Returns:
            bounds: Array of shape (d, 2) where bounds[i] = [c_i - r, c_i + r]

        Example:
            >>> sphere = Hypersphere(center=[1, 2], radius=0.5)
            >>> bounds = sphere.get_bounding_box()
            >>> # array([[0.5, 1.5], [1.5, 2.5]])
        """
        bounds = np.zeros((self.dimension, 2))
        bounds[:, 0] = self.center - self.radius
        bounds[:, 1] = self.center + self.radius
        return bounds

    def _line_sets(
        self, a: NDArray[np.float64], d: NDArray[np.float64], outside: bool, leaf: int
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """The quadratic |a + t d - c|^2 = r^2, solved by the stable form, which takes the root that does not cancel and
        the other from the product of the two (see `ImplicitDomain._line_sets`).

        The constant term is (|a - c| - r)(|a - c| + r), from the phi that `signed_distance` computes, so its sign, and
        with it whether t = 0 is held, agrees with `contains` at a; the roots' product has that sign. Neither form of
        the discriminant cancels where it is read: from a start inside, lin^2 - 4 |d|^2 const adds two terms of one sign,
        and from a start outside it is 4 |d|^2 (r - h)(r + h), h the centre's distance from the line, which holds for a
        ball far smaller than its distance from the start.

        Two limits: |d|^2 overflows for a step longer than about 1.3e154, and a tangent line is held or missed by the
        rounding of h."""
        f = a - self.center
        quad, lin = np.einsum("nd,nd->n", d, d), 2.0 * np.einsum("nd,nd->n", f, d)
        norm = np.linalg.norm(f, axis=1)
        const = (norm - self.radius) * (norm + self.radius)
        with np.errstate(divide="ignore", invalid="ignore"):
            along = d / np.linalg.norm(d, axis=1, keepdims=True)
            height = np.linalg.norm(f - np.einsum("nd,nd->n", f, along)[:, None] * along, axis=1)
        disc = np.where(
            const > 0.0,
            4.0 * quad * (self.radius - height) * (self.radius + height),
            lin * lin - 4.0 * quad * const,
        )
        moving = quad > 0.0
        root = np.sqrt(np.maximum(disc, 0.0))
        q = -0.5 * (lin + np.where(lin >= 0.0, root, -root))
        with np.errstate(divide="ignore", invalid="ignore"):
            near, far = q / quad, np.where(q != 0.0, const / q, 0.0)
        t1 = np.where(moving, np.minimum(near, far), -np.inf)
        t2 = np.where(moving, np.maximum(near, far), np.inf)
        tag = np.where(moving, _surface_tag(leaf, 0, outside), _NO_SURFACE)
        if not outside:
            # q = 0 with a start outside is a tangency that rounding puts at the start
            meets = (disc >= 0.0) & ((q != 0.0) | (const <= 0.0))
            return _closed_inside(t1, t2, np.where(moving, meets, const <= 0.0), tag, tag)
        return _closed_outside(t1, t2, np.where(moving, (disc > 0.0) & (t1 < t2), const < 0.0), tag, tag)

    def _face_normal(self, x: NDArray[np.float64], face: NDArray[np.int64]) -> NDArray[np.float64]:
        """Radial: (x - c) / |x - c|."""
        radial = x - self.center
        return radial / np.linalg.norm(radial, axis=1, keepdims=True)

    def sample_uniform(self, n_samples: int, max_attempts: int = 100, seed: int | None = None) -> NDArray:
        """
        Sample particles uniformly from hypersphere.

        Uses rejection sampling from bounding box. For high dimensions (d>10),
        most volume is near the surface, so acceptance rate drops.

        Args:
            n_samples: Number of particles
            max_attempts: Maximum attempts per particle
            seed: Random seed

        Returns:
            particles: Array of shape (n_samples, d)

        Complexity:
            A drawn point is kept with probability V_sphere / V_box = (π/4)^(d/2) / Γ(d/2 + 1)

        Note:
            For d > 10, consider using surface sampling + radial distribution.

        Example:
            >>> sphere = Hypersphere(center=[0, 0], radius=1.0)
            >>> particles = sphere.sample_uniform(1000, seed=42)
            >>> # All particles satisfy ||p|| <= 1
            >>> assert np.all(np.linalg.norm(particles, axis=1) <= 1.0)
        """
        # Use parent class rejection sampling (efficient enough for d ≤ 10)
        return super().sample_uniform(n_samples, max_attempts, seed)

    def sample_surface(self, n_samples: int, seed: int | None = None) -> NDArray:
        """
        Sample particles uniformly on the surface of the hypersphere.

        Uses Muller method: Sample from Gaussian, normalize, scale by radius.

        Args:
            n_samples: Number of particles
            seed: Random seed

        Returns:
            surface_particles: Array of shape (n_samples, d) on boundary

        Example:
            >>> sphere = Hypersphere(center=[0, 0], radius=1.0)
            >>> surface = sphere.sample_surface(1000, seed=42)
            >>> # All particles have ||p|| = 1
            >>> dists = np.linalg.norm(surface, axis=1)
            >>> assert np.allclose(dists, 1.0)
        """
        draw = np.random if seed is None else np.random.RandomState(seed)

        # Sample from standard Gaussian
        samples = draw.normal(size=(n_samples, self.dimension))

        # Normalize to unit sphere
        norms = np.linalg.norm(samples, axis=1, keepdims=True)
        unit_sphere = samples / norms

        # Scale to radius and shift to center
        surface = self.center + self.radius * unit_sphere

        return surface

    def compute_volume(self, n_monte_carlo: int = 100000) -> float:
        """
        Compute exact volume (no Monte Carlo needed for hypersphere).

        Volume of d-dimensional ball with radius r:
            V_d(r) = (π^(d/2) / Γ(d/2 + 1)) * r^d

        Args:
            n_monte_carlo: Not used: the volume is exact

        Returns:
            Exact volume

        Example:
            >>> circle = Hypersphere(center=[0, 0], radius=1.0)
            >>> circle.compute_volume()  # π ≈ 3.14159...

            >>> sphere_3d = Hypersphere(center=[0, 0, 0], radius=1.0)
            >>> sphere_3d.compute_volume()  # 4π/3 ≈ 4.18879...
        """
        from math import gamma, pi

        # V_d(r) = (π^(d/2) / Γ(d/2 + 1)) * r^d
        coefficient = pi ** (self.dimension / 2) / gamma(self.dimension / 2 + 1)
        volume = coefficient * (self.radius**self.dimension)

        return volume

    def compute_surface_area(self) -> float:
        """
        Compute exact surface area of the hypersphere.

        Surface area of (d-1)-sphere with radius r:
            S_(d-1)(r) = d * V_d(r) / r

        Returns:
            Exact surface area

        Example:
            >>> circle = Hypersphere(center=[0, 0], radius=1.0)
            >>> circle.compute_surface_area()  # 2π (circumference)

            >>> sphere_3d = Hypersphere(center=[0, 0, 0], radius=1.0)
            >>> sphere_3d.compute_surface_area()  # 4π
        """
        volume = self.compute_volume()
        return self.dimension * volume / self.radius

    def __repr__(self) -> str:
        """String representation."""
        if self.dimension <= 3:
            center_str = str(self.center.tolist())
        else:
            center_str = f"[{self.center[0]:.2f}, {self.center[1]:.2f}, ..., {self.center[-1]:.2f}]"
        return f"Hypersphere(center={center_str}, radius={self.radius:.3f})"
