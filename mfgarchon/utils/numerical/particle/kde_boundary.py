"""
Boundary-corrected KDE for particle density estimation.

This module provides KDE methods that correctly handle domain boundaries, where a standard KDE loses the part of the
kernel that lies outside, half of it at a wall.

Three methods are provided:

1. **Reflection KDE** (Schuster 1985): the method of images. The estimate adds
   the sample's KDE at each image of the evaluation point across nearby walls.

2. **Renormalization KDE**: Normalizes truncated kernel at each evaluation
   point. More uniform near boundaries but computationally more expensive.

3. **Beta KDE** (Chen 1999): Uses Beta distribution kernels that adapt shape based on distance from boundaries. No
   ghost particles needed. In nD it is a product of 1D kernels.

Example:
    >>> from mfgarchon.utils.numerical.particle import reflection_kde, beta_kde
    >>> particles = np.random.uniform(-0.5, 0.5, 5000)
    >>> x_eval = np.linspace(-0.5, 0.5, 51)
    >>> # Reflection method (works in nD)
    >>> density_ref = reflection_kde(particles, x_eval, bandwidth="scott",
    ...                              bounds=[(-0.5, 0.5)])
    >>> # Beta kernel method
    >>> density_beta = beta_kde(particles, x_eval, bandwidth=0.05,
    ...                         bounds=(-0.5, 0.5))

Reference:
    - Chen (1999). "Beta kernel estimators for density functions"
    - Karunamuni & Alberts (2005). "On boundary correction in kernel density estimation"
    - Schuster (1985). "Incorporating support constraints into nonparametric estimators"
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import product
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import ndtr
from scipy.stats import beta as beta_dist
from scipy.stats import gaussian_kde

if TYPE_CHECKING:
    from numpy.typing import NDArray


def create_ghost_particles(
    particles: NDArray[np.floating],
    bounds: list[tuple[float, float]],
    bandwidth: float | NDArray[np.floating],
    n_bandwidths: float = 3.0,
) -> NDArray[np.floating]:
    """
    Create ghost (mirror) particles for reflection KDE (dimension-agnostic).

    For each particle near boundaries, create all necessary reflections
    including face, edge, and corner reflections. This requires up to
    2^k reflections for particles near k boundaries.

    Args:
        particles: Particle positions, shape (N,) for 1D or (N, d) for nD
        bounds: Domain bounds [(xmin, xmax), ...] - length determines dimension
        bandwidth: KDE bandwidth - scalar or per-dimension array
        n_bandwidths: Number of bandwidths for reflection zone (default: 3.0)

    Returns:
        Ghost particles with same shape convention as input:
        - 1D input (N,) -> output (M,)
        - nD input (N, d) -> output (M, d)

    Example (1D):
        >>> particles = np.array([0.05, 0.1, 0.5, 0.9, 0.95])
        >>> ghosts = create_ghost_particles(particles, [(0.0, 1.0)], bandwidth=0.1)
        >>> # ghosts = [-0.05, -0.1, 1.1, 1.05]

    Example (2D corner):
        >>> particles = np.array([[0.05, 0.05]])  # Near corner
        >>> ghosts = create_ghost_particles(particles, [(0, 1), (0, 1)], bandwidth=0.1)
        >>> # Creates 3 ghosts: (-0.05, 0.05), (0.05, -0.05), (-0.05, -0.05)
    """
    # Normalize to 2D array for unified processing
    particles = np.atleast_1d(particles)
    is_1d = particles.ndim == 1
    if is_1d:
        particles = particles.reshape(-1, 1)

    ndim = len(bounds)

    # Handle scalar bandwidth
    if np.isscalar(bandwidth):
        bandwidth_arr = np.full(ndim, bandwidth)
    else:
        bandwidth_arr = np.asarray(bandwidth)

    ghost_list = []

    # For each particle, determine which boundaries it's near
    # and create all 2^k reflections (where k = number of nearby boundaries)
    for p in particles:
        # Find which boundaries this particle is near
        # Each dimension can be: 0=no reflection, -1=reflect left, +1=reflect right
        boundary_status = []
        for d in range(ndim):
            xmin, xmax = bounds[d]
            bw_d = bandwidth_arr[d] if d < len(bandwidth_arr) else bandwidth_arr[0]
            reflection_zone = n_bandwidths * bw_d

            status = [0]  # Always include "no reflection" option
            if p[d] < xmin + reflection_zone:
                status.append(-1)  # Near left boundary
            if p[d] > xmax - reflection_zone:
                status.append(+1)  # Near right boundary
            boundary_status.append(status)

        # Generate all combinations of reflections
        for combo in product(*boundary_status):
            # Skip the identity (no reflection at all)
            if all(s == 0 for s in combo):
                continue

            # Create reflected particle
            ghost = p.copy()
            for d, s in enumerate(combo):
                if s == -1:  # Reflect across left boundary
                    ghost[d] = 2 * bounds[d][0] - ghost[d]
                elif s == +1:  # Reflect across right boundary
                    ghost[d] = 2 * bounds[d][1] - ghost[d]

            ghost_list.append(ghost)

    # Return with same shape convention as input
    if ghost_list:
        ghosts = np.array(ghost_list, dtype=particles.dtype)
        return ghosts.ravel() if is_1d else ghosts
    else:
        return np.array([], dtype=particles.dtype) if is_1d else np.empty((0, ndim), dtype=particles.dtype)


#: What builds a kernel's sum: it is handed the sample, of shape (N, d), and the kernel's width on each axis, and returns
#: the function that reads the estimate at points of shape (M, d).
KernelSum = Callable[[np.ndarray, np.ndarray], Callable[[np.ndarray], np.ndarray]]


def centred_on_periodic_axes(
    particles: NDArray[np.floating], bounds: Sequence[tuple[float, float]], periodic_axes: Sequence[int]
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """The sample, of shape (N, d), moved along each periodic axis so that its circular mean lies in the middle of the
    bounds, and the move that was subtracted on each axis.

    The place where a periodic axis is cut is a convention, and a sample's standard deviation depends on it: a sample
    near the cut is read as two groups a period apart. Cut opposite its circular mean, the sample has the same spread,
    and its kernel the same width, wherever it lies.
    """
    sample = np.array(particles, dtype=float)
    move = np.zeros(sample.shape[1])
    for axis in periodic_axes:
        low, high = bounds[axis]
        angle = 2.0 * np.pi * (sample[:, axis] - low) / (high - low)
        mean = np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()) / (2.0 * np.pi)
        move[axis] = (mean - 0.5) * (high - low)
        sample[:, axis] = low + (sample[:, axis] - low - move[axis]) % (high - low)
    return sample, move


def _kde_in_a_box(
    particles: NDArray[np.floating],
    eval_points: NDArray[np.floating],
    bandwidth: float | str,
    bounds: Sequence[tuple[float, float]],
    *,
    images_at_walls: bool,
    n_bandwidths: float,
    normalize: bool,
    periodic_axes: Sequence[int],
    reflects: NDArray[np.bool_] | None,
    kernel_sum: KernelSum | None,
) -> NDArray[np.floating]:
    """`reflection_kde` with ``images_at_walls`` and `renormalization_kde` without: a Gaussian KDE that wraps the
    periodic axes and puts back, at each wall that reflects, what the kernel loses beyond it."""
    from mfgarchon.utils.numerical.particle.interpolation import kde_factor, kde_kernel_covariance

    ndim = len(bounds)

    def rows(name: str, given: NDArray[np.floating]) -> np.ndarray:
        # Float, so that an integer evaluation point's image across a wall is not truncated
        read = np.array(np.atleast_1d(given), dtype=float)
        if ndim == 1 and read.ndim == 1:
            read = read[:, None]
        if read.ndim != 2 or read.shape[1] != ndim:
            raise ValueError(
                f"{name} holds one row of {ndim} coordinate(s) per point, as bounds; got {np.shape(given)}."
            )
        return read

    sample, points = rows("particles", particles), rows("eval_points", eval_points)
    if any(axis not in range(ndim) for axis in periodic_axes):
        raise ValueError(f"periodic_axes names axes from 0 to {ndim - 1}; got {tuple(periodic_axes)}.")
    lattice = points.copy()
    if reflects is None:
        reflects = np.ones((ndim, 2, len(points)), dtype=bool)
    if np.shape(reflects) != (ndim, 2, len(points)):
        raise ValueError(
            f"reflects holds one entry per axis, side and evaluation point, of shape {(ndim, 2, len(points))}; got "
            f"{np.shape(reflects)}."
        )

    sample, move = centred_on_periodic_axes(sample, bounds, periodic_axes)
    for axis in periodic_axes:
        low, high = bounds[axis]
        # Folded first, so that the two ends of the axis are the same number
        points[:, axis] = low + ((points[:, axis] - low) % (high - low) - move[axis]) % (high - low)

    # The sample's own kernel (refusing a sample with no spread by name), and its width on each axis
    widths = np.sqrt(np.diag(kde_kernel_covariance(sample, bandwidth)))
    if kernel_sum is None:
        kde = gaussian_kde(sample.T, bw_method=kde_factor(bandwidth, sample))
        estimate = lambda at: kde(at.T)  # noqa: E731
    else:
        estimate = kernel_sum(sample, widths)

    # On each axis, the coordinate itself and its images, each with the points that take it. An image across a wall is
    # 2 wall - x, and one across the cut of a periodic axis is x shifted by whole periods; both only within
    # ``n_bandwidths`` widths of the box, beyond which the kernel is not felt.
    everywhere = np.ones(len(points), dtype=bool)
    images: list[list[tuple[np.ndarray, np.ndarray]]] = []
    for axis, (low, high) in enumerate(bounds):
        x, zone = points[:, axis], n_bandwidths * widths[axis]
        on_this_axis = [(everywhere, x)]
        if axis in periodic_axes:
            for periods in range(1, int(np.ceil(zone / (high - low))) + 1):
                above, below = x + periods * (high - low), x - periods * (high - low)
                on_this_axis += [(above - high < zone, above), (low - below < zone, below)]
        elif images_at_walls:
            on_this_axis += [
                (reflects[axis, side] & (np.abs(x - wall) < zone), 2.0 * wall - x)
                for side, wall in enumerate((low, high))
            ]
        images.append(on_this_axis)
    density = np.zeros(len(points))
    for combination in product(*images):
        near = np.logical_and.reduce([taken for taken, _ in combination])
        if near.any():
            density[near] += estimate(np.column_stack([image[near] for _, image in combination]))

    for axis, (low, high) in enumerate(bounds):
        if axis in periodic_axes:
            continue
        x = points[:, axis]
        if not images_at_walls:
            # The share of the kernel inside the walls that reflect; one that does not keeps what it lost
            above = np.where(reflects[axis, 1], ndtr((high - x) / widths[axis]), 1.0)
            below = np.where(reflects[axis, 0], ndtr((low - x) / widths[axis]), 0.0)
            density /= np.maximum(above - below, 1e-10)
        density[(x < low) | (x > high)] = 0.0

    return _scaled_to_one(density, lattice, bounds, periodic_axes) if normalize else density


def _scaled_to_one(
    density: NDArray[np.floating],
    points: NDArray[np.floating],
    bounds: Sequence[tuple[float, float]],
    periodic_axes: Sequence[int],
) -> NDArray[np.floating]:
    """``density`` at the points of a lattice, scaled to integrate to 1 over the box, on the quadrature that a
    `TensorProductGrid` measures with (`quadrature_weights_1d`): a point on a wall owns half a cell, and one half a cell
    from it a whole one. An axis with one coordinate in the box is left out; one point, and a density with no mass, are
    left as they are."""
    from mfgarchon.utils.numerical.quadrature import quadrature_weights_1d

    if len(points) < 2:
        return density
    weights = np.ones(len(points))
    for axis, (low, high) in enumerate(bounds):
        nodes, which = np.unique(points[:, axis], return_inverse=True)
        inside = (nodes >= low) & (nodes <= high)
        if np.count_nonzero(inside) > 1:
            owned = np.zeros(len(nodes))
            owned[inside] = quadrature_weights_1d(nodes[inside], (low, high), axis in periodic_axes)
            weights = weights * owned[which]
    mass = float(np.sum(density * weights))
    return density / mass if mass > 1e-10 else density


def reflection_kde(
    particles: NDArray[np.floating],
    eval_points: NDArray[np.floating],
    bandwidth: float | str,
    bounds: list[tuple[float, float]],
    n_bandwidths: float = 3.0,
    normalize: bool = True,
    *,
    periodic_axes: Sequence[int] = (),
    reflects: NDArray[np.bool_] | None = None,
    kernel_sum: KernelSum | None = None,
) -> NDArray[np.floating]:
    """
    Boundary-corrected KDE using the reflection method (dimension-agnostic).

    The method of images: the estimate at x is the sample's Gaussian KDE at x, plus the same KDE at each image of x
    across the walls x is near (within ``n_bandwidths`` kernel widths, on every reflected axis; at a corner, every
    combination). A particle's image across a wall carries the reflected kernel R Sigma R, which is what evaluating
    the sample's own kernel Sigma at the reflected point gives, so the estimate's derivative normal to a wall is zero
    on the wall for any sample covariance, for a kernel narrower than the domain: there is one image per wall, and a
    kernel that reaches the far wall would need the images' images. The kernel is the real sample's, as
    `scipy.stats.gaussian_kde` builds it for ``bandwidth`` (`kde_kernel_covariance`, CONVENTIONS.md § 9).

    A standard KDE at a wall loses the half of the kernel that lies outside; the image puts it back. At a wall where
    particles leave, nothing is to be put back: ``reflects`` says which walls take an image. On a periodic axis the
    image is the point one period away, so the kernel's part past one end comes in at the other, and the two ends read
    the same value.

    Args:
        particles: Particle positions, shape (N,) for 1D or (N, d) for nD
        eval_points: Points at which to evaluate density
            - 1D: shape (M,)
            - nD: shape (M, d)
        bandwidth: KDE bandwidth: a positive factor of the sample's standard deviation, or 'scott' or 'silverman'
            (`kde_factor`). On a periodic axis the deviation is the one about the sample's circular mean
            (`centred_on_periodic_axes`)
        bounds: Domain bounds [(xmin, xmax), ...] - length determines dimension
        n_bandwidths: Kernel widths from a wall within which a point's image across it is added (default: 3.0)
        normalize: If True (default), scale the density to integrate to 1 over the box, with the weights of a grid on
            eval_points: half a cell at a wall (assumes eval_points form a tensor grid over the box).
            Set to False for scattered/meshfree points and normalize externally
            using appropriate integration weights (e.g., Voronoi volumes).
        periodic_axes: The axes that wrap
        reflects: Whether the wall puts back what the kernel loses, per axis, side (0 the lower wall) and evaluation
            point, of shape (d, 2, M). Default: every wall does
        kernel_sum: What sums the kernels, by default `scipy.stats.gaussian_kde`

    Returns:
        Density estimates at eval_points, shape (M,)

    Raises:
        ValueError: for a bandwidth that is not a positive factor or a rule, for a sample with no spread
            (`kde_kernel_covariance`), and for points without one coordinate per axis of ``bounds``.

    Example (1D):
        >>> particles = np.random.uniform(-0.5, 0.5, 5000)
        >>> x_eval = np.linspace(-0.5, 0.5, 51)
        >>> density = reflection_kde(particles, x_eval, bandwidth="scott",
        ...                          bounds=[(-0.5, 0.5)])

    Example (2D, regular grid):
        >>> particles = np.random.uniform([0, 0], [1, 1], (2000, 2))
        >>> grid = np.column_stack([XX.ravel(), YY.ravel()])
        >>> density = reflection_kde(particles, grid, bandwidth="scott",
        ...                          bounds=[(0, 1), (0, 1)])

    Example (2D, scattered points with Voronoi normalization):
        >>> raw_kde = reflection_kde(particles, scattered_pts, bandwidth="scott",
        ...                          bounds=[(0, 1), (0, 1)], normalize=False)
        >>> density = raw_kde / np.sum(raw_kde * voronoi_volumes)
    """
    return _kde_in_a_box(
        particles,
        eval_points,
        bandwidth,
        bounds,
        images_at_walls=True,
        n_bandwidths=n_bandwidths,
        normalize=normalize,
        periodic_axes=periodic_axes,
        reflects=reflects,
        kernel_sum=kernel_sum,
    )


def beta_kde(
    particles: NDArray[np.floating],
    eval_points: NDArray[np.floating],
    bandwidth: float | NDArray[np.floating],
    bounds: tuple[float, float] | list[tuple[float, float]],
) -> NDArray[np.floating]:
    """
    Boundary-corrected KDE using Beta kernels (Chen 1999), dimension-agnostic.

    Beta kernels naturally adapt their shape based on distance from boundaries:
    - At boundaries: asymmetric kernel, all mass inside domain
    - At interior: symmetric kernel, similar to Gaussian

    The bias is O(h) up to the wall, h being the bandwidth of the formulas below, without ghost particles or
    normalization factors.

    For nD, uses product kernel: K(t; x) = prod_d K_Beta(t_d; a_d, b_d)

    Args:
        particles: Particle positions, shape (N,) for 1D or (N, d) for nD
        eval_points: Points at which to evaluate density
            - 1D: shape (M,)
            - nD: shape (M, d)
        bandwidth: KDE bandwidth - scalar or per-dimension array
        bounds: Domain bounds
            - 1D: tuple (xmin, xmax)
            - nD: list [(xmin, xmax), (ymin, ymax), ...]

    Returns:
        Density estimates at eval_points, shape (M,)

    Mathematical formulation:
        For data on [0,1], the Beta kernel estimator is:

        f_hat(x) = (1/n) * sum_i K_Beta(X_i; a(x), b(x))

        where:
        - a(x) = x/h + 1
        - b(x) = (1-x)/h + 1
        - K_Beta(t; a, b) = t^(a-1) * (1-t)^(b-1) / B(a, b)

        For nD, use product kernel:
        K(t; x) = prod_d K_Beta(t_d; a_d(x_d), b_d(x_d))

    Example (1D):
        >>> particles = np.random.uniform(-0.5, 0.5, 5000)
        >>> x_eval = np.linspace(-0.5, 0.5, 51)
        >>> density = beta_kde(particles, x_eval, bandwidth=0.05,
        ...                    bounds=(-0.5, 0.5))

    Example (2D):
        >>> particles = np.random.uniform([0, 0], [1, 1], (2000, 2))
        >>> grid = np.column_stack([XX.ravel(), YY.ravel()])
        >>> density = beta_kde(particles, grid, bandwidth=0.1,
        ...                    bounds=[(0, 1), (0, 1)])

    Reference:
        Chen, S. X. (1999). "Beta kernel estimators for density functions."
        Computational Statistics & Data Analysis, 31(2), 131-145.

    Note:
        - Optimal for bounded support; naturally handles boundaries.
        - Bandwidth h should be chosen appropriately (typically 0.01-0.1).
        - For nD, product kernel assumes approximate independence between dimensions.
    """
    # Normalize input arrays
    particles = np.atleast_1d(particles)
    eval_points = np.atleast_1d(eval_points)

    # Detect 1D vs nD from bounds format
    if isinstance(bounds, tuple) and len(bounds) == 2 and not isinstance(bounds[0], tuple):
        # 1D case: bounds = (xmin, xmax)
        bounds = [bounds]
        is_1d = True
    else:
        # nD case: bounds = [(xmin, xmax), ...]
        is_1d = particles.ndim == 1

    ndim = len(bounds)

    if is_1d:
        particles = particles.reshape(-1, 1)
        eval_points = eval_points.reshape(-1, 1)

    n = len(particles)
    m = len(eval_points)

    # Handle bandwidth - scalar or per-dimension
    if np.isscalar(bandwidth):
        bandwidth_arr = np.full(ndim, bandwidth)
    else:
        bandwidth_arr = np.asarray(bandwidth)

    # Transform particles to [0, 1]^d
    particles_01 = np.zeros_like(particles)
    domain_lengths = np.zeros(ndim)
    for d in range(ndim):
        xmin, xmax = bounds[d]
        domain_lengths[d] = xmax - xmin
        particles_01[:, d] = (particles[:, d] - xmin) / domain_lengths[d]

    # Clip to valid range (numerical safety)
    particles_01 = np.clip(particles_01, 1e-10, 1 - 1e-10)

    # Scaled bandwidth for [0,1] domain
    h_scaled = bandwidth_arr / domain_lengths

    density = np.zeros(m)

    for j in range(m):
        x = eval_points[j]

        # Transform evaluation point to [0, 1]^d
        x_01 = np.zeros(ndim)
        outside = False
        for d in range(ndim):
            xmin, xmax = bounds[d]
            x_01[d] = (x[d] - xmin) / domain_lengths[d]
            if x_01[d] < 0 or x_01[d] > 1:
                outside = True
                break

        if outside:
            density[j] = 0
            continue

        # Product kernel: K(t; x) = prod_d K_Beta(t_d; a_d, b_d)
        # Start with all ones, multiply by each dimension's contribution
        kernel_values = np.ones(n)

        for d in range(ndim):
            h_d = h_scaled[d]
            # Beta kernel parameters (Chen 1999, Eq. 2.1)
            a_d = x_01[d] / h_d + 1
            b_d = (1 - x_01[d]) / h_d + 1

            # Evaluate Beta(a, b) PDF at each particle position for this dimension
            kernel_values *= beta_dist.pdf(particles_01[:, d], a_d, b_d)

        # Average over all particles
        density[j] = np.mean(kernel_values)

    # Scale back to original domain (product of domain lengths for nD)
    total_domain_volume = np.prod(domain_lengths)
    density = density / total_domain_volume

    return density


def renormalization_kde(
    particles: NDArray[np.floating],
    eval_points: NDArray[np.floating],
    bandwidth: float | str,
    bounds: list[tuple[float, float]],
    normalize: bool = True,
    *,
    periodic_axes: Sequence[int] = (),
    reflects: NDArray[np.bool_] | None = None,
    kernel_sum: KernelSum | None = None,
) -> NDArray[np.floating]:
    """
    Boundary-corrected KDE using kernel renormalization (dimension-agnostic).

    At each evaluation point, the truncated kernel is renormalized so that
    it integrates to 1 over the valid domain. This eliminates boundary bias
    without creating ghost particles.

    Args:
        particles: Particle positions, shape (N,) for 1D or (N, d) for nD
        eval_points: Points at which to evaluate density
        bandwidth: KDE bandwidth: a positive factor of the sample's standard deviation, or 'scott' or
            'silverman' (`kde_factor`); the renormalization reads the same kernel's per-axis widths
        bounds: Domain bounds [(xmin, xmax), ...] - length determines dimension
        normalize, periodic_axes, reflects, kernel_sum: as `reflection_kde` reads them. The kernel is not renormalized
            at a wall that does not reflect, nor on a periodic axis, where it wraps

    Returns:
        Density estimates at eval_points, shape (M,)

    Mathematical formulation:
        f_hat(x) = (1/n) * sum_i K_h(x - X_i) / integral_D K_h(x - y) dy

        The normalization factor at x is computed using the Gaussian CDF:
        Z(x) = prod_d [Phi((x_d - L_d)/h) - Phi((x_d - U_d)/h)]
    """
    return _kde_in_a_box(
        particles,
        eval_points,
        bandwidth,
        bounds,
        images_at_walls=False,
        n_bandwidths=3.0,
        normalize=normalize,
        periodic_axes=periodic_axes,
        reflects=reflects,
        kernel_sum=kernel_sum,
    )
