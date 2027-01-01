"""The density that a set of particles gives on a grid: scipy's kernel where the grid can read it, and a deposit on the
nodes where it cannot (#2556, #2827).

A `bandwidth` is a factor of the sample's spread, as in `scipy.stats.gaussian_kde`: the kernel is a Gaussian of covariance
factor^2 * cov(sample), full in every dimension, and "scott" and "silverman" are scipy's factors. The oracles are scipy's
own density, the method of images at a wall, and the hat functions of the grid's cells.
"""

from __future__ import annotations

import functools

import pytest

import numpy as np
from scipy.stats import gaussian_kde

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
from mfgarchon.alg.numerical.fp_solvers.particle_result import FPParticleResult
from mfgarchon.backends import create_backend
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.implicit.point_cloud import PointCloudGeometry
from mfgarchon.operators.interpolation.projection import GeometryProjector
from mfgarchon.utils.numerical.particle.density_estimation import gaussian_kde_gpu, gaussian_kde_gpu_nd
from mfgarchon.utils.numerical.particle.interpolation import (
    deposit_on_nodes,
    interpolate_grid_to_particles,
    interpolate_particles_to_grid,
    kde_factor,
    kde_kernel_covariance,
    kde_kernel_widths,
    kde_resolves_on_grid,
)
from mfgarchon.utils.numerical.particle.kde_boundary import reflection_kde, renormalization_kde
from mfgarchon.utils.numerical.quadrature import quadrature_weights_1d

_RNG = np.random.default_rng(2556)
_CORRELATED = np.clip(_RNG.multivariate_normal([0.5, 0.5], [[0.01, 0.0094], [0.0094, 0.0144]], size=800), 0.0, 1.0)
_ONE_D = _RNG.normal(0.5, 0.05, 1000)
_AXIS = np.linspace(0.0, 1.0, 11)
_SQUARE = [(0.0, 1.0), (0.0, 1.0)]


def _project(sample, bandwidth):
    """The sample's density on the 11 x 11 grid of the unit square, by the particle-to-grid projector."""
    grid = TensorProductGrid(bounds=_SQUARE, Nx_points=[11, 11], boundary_conditions=no_flux_bc(dimension=2))
    projector = GeometryProjector(grid, PointCloudGeometry(sample), projection_method="kde")
    return np.asarray(projector.project_fp_to_hjb(np.ones(len(sample)), bandwidth=bandwidth))


def _interpolate(sample, bandwidth):
    """The same density, by the interpolation utility."""
    return interpolate_particles_to_grid(
        np.ones(len(sample)), sample, (11, 11), tuple(_SQUARE), method="kde", bandwidth=bandwidth
    )


_GRID_READERS = {"the projector": _project, "the interpolation utility": _interpolate}


@pytest.mark.parametrize("bandwidth", [0.5, "scott", "silverman"])
def test_every_estimate_is_scipys_away_from_a_wall(bandwidth):
    """On a correlated 2-D sample, so that a kernel with the axes' own widths alone shows."""
    backend = create_backend("numpy")
    x = np.linspace(0.4, 0.6, 21)
    want = gaussian_kde(_ONE_D, bw_method=bandwidth)(x)
    for got in (
        gaussian_kde_gpu(_ONE_D, x, bandwidth, backend),
        reflection_kde(_ONE_D, x, bandwidth, [(0.0, 1.0)], normalize=False),
        np.concatenate([renormalization_kde(_ONE_D, x[[i]], bandwidth, [(0.0, 1.0)]) for i in range(len(x))]),
    ):
        np.testing.assert_allclose(got, want, rtol=1e-6)
    nodes = np.array(np.meshgrid(_AXIS, _AXIS, indexing="ij")).reshape(2, -1)
    want = gaussian_kde(_CORRELATED.T, bw_method=bandwidth)(nodes)
    for got in (
        gaussian_kde_gpu_nd(_CORRELATED, nodes.T, bandwidth, backend),
        _project(_CORRELATED, bandwidth).ravel(),
        _interpolate(_CORRELATED, bandwidth).ravel(),
    ):
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("method", ["kernel", "hybrid"])
def test_a_results_query_is_scipys(method):
    x = np.linspace(0.4, 0.6, 21)
    result = FPParticleResult(np.zeros((1, 11)), np.array([0.0]), particle_history=[_ONE_D[:, None]], bandwidth=0.5)
    got = result.query_density(x[:, None], timestep=0, method=method)
    np.testing.assert_allclose(got, gaussian_kde(_ONE_D, bw_method=0.5)(x), rtol=1e-5)


@pytest.mark.parametrize("bandwidth", [0, -1.0, np.nan, True, "foo"])
def test_a_bandwidth_that_is_not_a_factor_is_refused(bandwidth):
    with pytest.raises(ValueError, match=r"bandwidth|foo"):
        kde_factor(bandwidth, _ONE_D)


@pytest.mark.parametrize("d", [1, 2, 4])
def test_a_grid_is_read_exactly_where_the_field_is_linear_and_by_no_unknown_method(d):
    slope, bounds = np.arange(1.0, d + 1), [(float(-k), 1.0) for k in range(d)]  # no two axes alike
    at = np.random.default_rng(0).uniform(*np.transpose(bounds), size=(6, d))
    axes = np.meshgrid(*[np.linspace(*box, 4 + k) for k, box in enumerate(bounds)], indexing="ij")
    read = functools.partial(interpolate_grid_to_particles, np.tensordot(slope, axes, 1), tuple(bounds), at)
    np.testing.assert_allclose(read(), at @ slope, rtol=1e-12)
    with pytest.raises(ValueError, match="lienar"):
        read(method="lienar")


_LINE = np.linspace(0.0, 1.0, 60)


@pytest.mark.parametrize(
    "sample",
    [np.full(50, 0.3), np.column_stack([0.2 + 0.3 * _LINE, 0.7 - 0.5 * _LINE]), np.array([[0.2, 0.4]])],
    ids=["one point", "a line off the axes", "one particle"],
)
def test_a_sample_with_no_spread_has_no_kernel(sample):
    """On a line the smallest eigenvalue is a rounding error, and a kernel built on it a density of any size."""
    with pytest.raises(ValueError, match="sample"):
        kde_kernel_covariance(sample, "scott")


@pytest.mark.parametrize(("centre", "along"), [((0.1, 0.5), (0.4, 0.5, 0.6)), ((0.1, 0.1), (0.0, 0.03, 0.08))])
def test_reflection_has_no_slope_across_a_wall(centre, along):
    """On the wall x = 0 the estimate's normal derivative is zero for a correlated sample too, since a particle's image
    carries the reflected kernel. Read from inside, by the second-order one-sided stencil, along the wall and at the
    corner (0, 0)."""
    sample = np.abs(np.random.default_rng(2).multivariate_normal(centre, [[0.01, 0.0094], [0.0094, 0.0144]], size=1500))
    width, eps = kde_kernel_widths(sample, "scott")[0], 1e-5
    for y in along:
        points = np.array([[0.0, y], [eps, y], [2 * eps, y]])
        f0, f1, f2 = reflection_kde(sample, points, "scott", _SQUARE, normalize=False)
        assert abs(-3 * f0 + 4 * f1 - f2) / (2 * eps) < 1e-3 * f0 / width


def _deposit(sample, x, bandwidth, bounds, periodic_axes):
    return deposit_on_nodes(sample, [x], quadrature_weights_1d(x, bounds[0]), periodic_axes=periodic_axes)


@pytest.mark.parametrize("estimate", [reflection_kde, renormalization_kde, _deposit])
def test_a_periodic_density_does_not_depend_on_where_the_axis_is_cut(estimate):
    """A bump on the cut is the bump in the middle, moved. Its width is that of one bump, and not that of two halves a
    period apart."""
    x = np.linspace(0.0, 1.0, 41)
    middle, cut = (
        estimate(sample, x, "scott", [(0.0, 1.0)], periodic_axes=(0,)) for sample in (_ONE_D, (_ONE_D + 0.5) % 1.0)
    )
    np.testing.assert_allclose(cut[:-1], np.roll(middle[:-1], 20), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("estimate", [reflection_kde, renormalization_kde])
@pytest.mark.parametrize(
    ("x", "periodic_axes"),
    [
        (np.linspace(0.0, 1.0, 6), ()),
        (np.arange(0.1, 1.0, 0.2), ()),
        (np.linspace(-0.2, 1.2, 8), ()),
        (np.linspace(0.0, 1.0, 5, endpoint=False), (0,)),
    ],
    ids=["nodes on the walls", "cell centres", "points beyond the walls", "a period without its end"],
)
def test_the_density_of_a_uniform_sample_is_one(estimate, x, periodic_axes):
    """Scaled on the part of the box that each point owns."""
    density = estimate((np.arange(2000) + 0.5) / 2000, x, 0.1, [(0.0, 1.0)], periodic_axes=periodic_axes)
    np.testing.assert_allclose(density, np.where((x >= 0.0) & (x <= 1.0), 1.0, 0.0), atol=2e-3)


def test_renormalization_reads_each_axis_width_near_a_wall():
    """The sample is uniform on [0, 1] x [0, 4], so the density is 1/4 up to both walls, and its kernel is four times as
    wide along y. The mean of the two widths misses by 10% at one wall and 31% at the other. One point per call: over
    several, the estimator rescales to unit mass."""
    bounds = [(0.0, 1.0), (0.0, 4.0)]
    sample = np.random.default_rng(4).uniform([0.0, 0.0], [1.0, 4.0], size=(50000, 2))
    h = kde_kernel_widths(sample, "scott")
    for points in ([(h[0], y) for y in (1.5, 2.0, 2.5)], [(x, h[1]) for x in (0.4, 0.5, 0.6)]):
        got = [renormalization_kde(sample, np.array([p]), "scott", bounds)[0] for p in points]
        assert np.mean(got) == pytest.approx(0.25, rel=0.05)


def test_the_wendland_kernel_has_unit_mass():
    """3 / (2 delta) normalizes it in 1-D, on its support of radius delta."""
    x = np.linspace(-1.0, 1.0, 1001)
    density = gaussian_kde_gpu(np.array([0.0]), x, 0.5, create_backend("numpy"), kernel="wendland_c2")
    assert np.trapezoid(density, x) == pytest.approx(1.0, abs=1e-4)
    assert np.all(density[np.abs(x) > 0.5] == 0.0)


def _tent_deposit(particles, axes):
    """Each particle's mass 1/N shared among the nodes by the hat functions of its cell, over the nodes' trapezoid
    weights."""
    hats = [np.array([np.interp(particles[:, k], a, node) for node in np.eye(len(a))]) for k, a in enumerate(axes)]
    weights = [np.gradient(a) * np.where((a == a[0]) | (a == a[-1]), 0.5, 1.0) for a in axes]
    if len(axes) == 1:
        return hats[0].sum(axis=1) / len(particles) / weights[0]
    return np.einsum("ip,jp->ij", *hats) / len(particles) / np.outer(*weights)


_WIDE = 0.5 + 0.1 * np.random.default_rng(3).standard_normal((3000, 2))
_NARROW = np.array([0.53, 0.47]) + 0.005 * np.random.default_rng(3).standard_normal((300, 2))
_ANISOTROPIC = np.random.default_rng(0).multivariate_normal([0.53, 0.47], np.diag([0.05, 0.2]) ** 2, size=300)


@pytest.mark.parametrize(
    ("sample", "bandwidth", "resolved"),
    [(_WIDE, "scott", True), (_NARROW, "scott", False), (_ANISOTROPIC, "scott", True), (_ANISOTROPIC, 0.15, False)],
    ids=["wide", "narrow", "anisotropic", "anisotropic, a smaller factor"],
)
def test_a_kernel_is_read_where_its_sum_over_the_nodes_misses_its_mass_by_at_most_a_tenth(sample, bandwidth, resolved):
    """By the Poisson summation formula, the sum over a lattice of spacing h misses the mass by at most the sum over
    m != 0 of |the kernel's transform| |the sample's characteristic function| at k = 2 pi m / h."""
    m = np.array(np.meshgrid(*[np.arange(-40, 41)] * 2)).reshape(2, -1).T
    k = 2.0 * np.pi / 0.1 * m[np.any(m != 0, axis=1)]
    H = gaussian_kde(sample.T, bw_method=bandwidth).covariance
    transform = np.exp(-0.5 * np.einsum("ij,jk,ik->i", k, H, k))
    k, transform = k[transform > 1e-16], transform[transform > 1e-16]
    bound = np.sum(transform * np.abs(np.exp(1j * (k @ sample.T)).mean(axis=1)))
    assert bool(bound <= 0.1) is resolved
    assert kde_resolves_on_grid(sample, bandwidth, [0.1, 0.1]) is resolved


@pytest.mark.parametrize("reader", _GRID_READERS)
def test_a_reader_deposits_the_part_of_a_narrow_sample_on_its_grid(reader):
    """The sample's kernel is far narrower than a cell, so its values at the nodes would sum to no mass. A tenth of the
    particles are off the grid, and the density's mass is the rest's."""
    sample = _NARROW.copy()
    sample[:30, 0] = 1.2
    want = 0.9 * _tent_deposit(sample[30:], [_AXIS, _AXIS])
    np.testing.assert_allclose(_GRID_READERS[reader](sample, "scott"), want, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("path", ["1-D grid", "2-D grid", "2-D callable", "1-D GPU", "1-D cic"])
def test_every_level_the_solver_deposits_carries_the_callers_mass(path):
    """A crowd starts on the node next to a wall, spreads until the grid can read its kernel, and is then drawn back. A
    deposited level is the tents of its particles times the caller's mass, before the kernel levels and after them; and
    the first kernel level, which loses mass at the wall, is scaled to it."""
    d = 2 if path.startswith("2-D") else 1
    axis = np.linspace(0.0, 1.0, 21)
    grid = TensorProductGrid(bounds=[(0.0, 1.0)] * d, Nx_points=[21] * d, boundary_conditions=no_flux_bc(dimension=d))
    nt, dt = 14, 0.05
    problem = MFGProblem(
        model=Model(hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0)), volatility=0.06),
        domain=grid,
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=nt * dt),
        Nt=nt,
    )
    crowd = np.zeros([21] * d)
    crowd[(1,) * d] = 3.0
    pull = np.where(np.arange(nt + 1) < 11, 0.0, 1.0 / dt)
    solver = FPParticleSolver(problem, num_particles=30, seed=5, kde_method="cic" if "cic" in path else "reflection")
    if path == "1-D GPU":
        pytest.importorskip("torch")
        from mfgarchon.backends.torch_backend import TorchBackend

        solver.backend = TorchBackend(device="cpu", precision="float64")
    if path == "2-D callable":
        drift = {
            "drift_field": lambda t, x, m: pull[round(t / dt)] * (axis[1] - np.stack(x, axis=-1)),
            "drift_needs_density": False,
        }
    else:
        square = sum((x - axis[1]) ** 2 for x in np.meshgrid(*[axis] * d, indexing="ij"))
        drift = {"potential_field": 0.5 * pull.reshape(-1, *[1] * d) * square}
    M = np.asarray(solver.solve_fp_system(crowd, show_progress=False, **drift))
    first = 1 if path == "2-D callable" else 0  # its level 0 is the caller's own array
    deposited = list(range(nt + 1)) if "cic" in path else solver.deposited_levels
    kernel = [n for n in range(first, len(M)) if n not in deposited]
    mass = grid.integrate(crowd)
    for n in deposited:
        particles = np.asarray(solver.M_particles_trajectory[n], dtype=float).reshape(-1, d)
        np.testing.assert_allclose(M[n], mass * _tent_deposit(particles, [axis] * d), rtol=1e-9, atol=1e-9)
    if "cic" not in path:
        assert deposited[0] == first
        assert kernel[0] < deposited[-1]
        assert grid.integrate(M[kernel[0]]) == pytest.approx(mass, rel=1e-9)
