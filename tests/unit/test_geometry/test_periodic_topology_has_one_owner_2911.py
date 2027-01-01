"""#2911: which axes of a domain wrap, and with what period, has one owner, and every reader reports what it says.

The oracles of the approved plan (#2910, issuecomment-6724735013), stage 1:
- cross-reader identity: on every declaration of periodic axes, each reader reports the axes and periods the rule
  gives. The rule, written here independently of the code: an axis wraps if and only if the grid declares it periodic
  (``periodic_dims``, #3125), and its period is the span of the bounds;
- translation equivariance: a periodic field shifted by one cell along a wrapped axis gives an output shifted by one
  cell.
"""

import pytest

import numpy as np
from scipy.sparse.csgraph import shortest_path

from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BCSegment, BoundaryConditions, no_flux_bc
from mfgarchon.geometry.boundary.types import BCType
from mfgarchon.geometry.collocation import CollocationSampler
from mfgarchon.geometry.graph.network_geometry import CustomNetwork, GridNetwork
from mfgarchon.geometry.implicit import DifferenceDomain, Hyperrectangle, Hypersphere, UnionDomain
from mfgarchon.geometry.meshes.mesh_distances import compute_mesh_distances
from mfgarchon.geometry.protocols.topology import periodic_axes
from mfgarchon.operators import laplacian_operator

BOUNDS = [(0.0, 1.0), (0.0, 2.0)]  # different spans per axis, so a period read from the wrong axis shows
N = 9


def _walls(axes, dimension=2):
    """No-flux on the faces of ``axes``, one segment per face."""
    faces = [f"{'xy'[axis]}_{side}" for axis in axes for side in ("min", "max")]
    return BoundaryConditions(
        segments=[BCSegment(name=face, bc_type=BCType.NO_FLUX, boundary=face) for face in faces], dimension=dimension
    )


#: declaration -> (the grid, the axes the rule says wrap). "uniform": every axis periodic.
SPELLINGS = {
    "uniform": (lambda: TensorProductGrid(bounds=BOUNDS, Nx_points=[N, N], periodic_dims=(0, 1)), (0, 1)),
    "cylinder, x wraps": (
        lambda: TensorProductGrid(
            bounds=BOUNDS, Nx_points=[N, N], boundary_conditions=_walls((1,)), periodic_dims=(0,)
        ),
        (0,),
    ),
    "cylinder, y wraps": (
        lambda: TensorProductGrid(
            bounds=BOUNDS, Nx_points=[N, N], boundary_conditions=_walls((0,)), periodic_dims=(1,)
        ),
        (1,),
    ),
    "no-flux": (
        lambda: TensorProductGrid(bounds=BOUNDS, Nx_points=[N, N], boundary_conditions=no_flux_bc(dimension=2)),
        (),
    ),
}
PERIODS = {0: 1.0, 1: 2.0}


def _wrapped_by_wrap_coordinates(grid):
    point = np.array([[1.25 * PERIODS[0], 1.25 * PERIODS[1]]])
    return tuple(axis for axis in range(2) if not np.isclose(grid.wrap_coordinates(point)[0, axis], point[0, axis]))


def _wrapped_by_distance(grid):
    """An axis wraps for the distance when two points 0.9 L apart along it come out 0.1 L apart."""
    wrapped = []
    for axis in range(2):
        a, b = np.zeros(2), np.zeros(2)
        b[axis] = 0.9 * PERIODS[axis]
        if np.isclose(float(grid.compute_periodic_distance(a, b)), 0.1 * PERIODS[axis]):
            wrapped.append(axis)
    return tuple(wrapped)


def _wrapped_by_laplacian(grid):
    """An axis wraps for the Laplacian when row 0 reads the far end of that axis."""
    operator = laplacian_operator(grid, bc=grid.get_boundary_conditions())
    row = np.array([float((operator @ e)[0]) for e in np.eye(N * N)])
    far = {0: (N - 2) * N, 1: N - 2}  # node 0's neighbour across the wrap on an endpoint-inclusive grid
    return tuple(axis for axis in range(2) if abs(row[far[axis]]) > 0)


READERS = {
    "the owner, periodic_axes": lambda g: tuple(sorted(periodic_axes(g))),
    "TensorProductGrid.periodic_dimensions": lambda g: g.periodic_dimensions,
    "TensorProductGrid.wrap_coordinates": _wrapped_by_wrap_coordinates,
    "TensorProductGrid.compute_periodic_distance": _wrapped_by_distance,
    "the grid's Laplacian": _wrapped_by_laplacian,
    "get_boundary_regions": lambda g: tuple(
        axis for axis in range(2) if not {f"{'xy'[axis]}_min", f"{'xy'[axis]}_max"} & set(g.get_boundary_regions())
    ),
}


@pytest.mark.parametrize("reader", list(READERS))
@pytest.mark.parametrize("spelling", list(SPELLINGS))
def test_every_reader_wraps_the_axes_the_rule_gives(spelling, reader):
    make, expected = SPELLINGS[spelling]
    assert tuple(READERS[reader](make())) == expected


@pytest.mark.parametrize("spelling", list(SPELLINGS))
def test_every_reader_takes_the_period_from_the_bounds(spelling):
    make, expected = SPELLINGS[spelling]
    grid = make()
    rule = {axis: PERIODS[axis] for axis in expected}
    assert periodic_axes(grid) == rule
    assert grid.get_periods() == rule


@pytest.mark.parametrize("spelling", [s for s, (_, axes) in SPELLINGS.items() if 0 in axes])
def test_a_shift_along_a_wrapped_axis_commutes_with_the_laplacian(spelling):
    grid = SPELLINGS[spelling][0]()
    operator = laplacian_operator(grid, bc=grid.get_boundary_conditions())
    rng = np.random.default_rng(0)
    distinct = rng.standard_normal((N - 1, N))  # axis 0 wraps: N - 1 distinct nodes, the last repeats node 0

    def full(part):
        return np.concatenate([part, part[:1]], axis=0)

    shifted = np.roll(distinct, 1, axis=0)
    out = (operator @ full(distinct).ravel()).reshape(N, N)[: N - 1]
    out_shifted = (operator @ full(shifted).ravel()).reshape(N, N)[: N - 1]
    np.testing.assert_allclose(out_shifted, np.roll(out, 1, axis=0), atol=1e-10)


def test_a_grid_networks_distances_are_the_shortest_paths_on_its_edges():
    for width, height in ((5, 1), (2, 3), (3, 4), (6, 5)):
        for periodic in (True, False):
            network = GridNetwork(width, height, periodic=periodic)
            paths = shortest_path(network.get_adjacency_matrix(), unweighted=True)
            np.testing.assert_array_equal(network.compute_distance_matrix(), paths, err_msg=f"{width}x{height}")


class _ABoxAUserWrote(Hyperrectangle):
    pass


@pytest.mark.parametrize("spelling", list(SPELLINGS))
def test_only_an_axis_that_does_not_wrap_has_walls(spelling):
    """At one point per axis, on its low end and mid-way along the other: a wall there if and only if the axis does not
    wrap. The distance, the normal and the projections follow from which axes have walls."""
    make, wraps = SPELLINGS[spelling]
    walled = [axis for axis in range(2) if axis not in wraps]
    ends, past = np.array([[0.0, 1.0], [0.5, 0.0]]), np.array([1.25, 2.5])
    for domain in (
        make(),
        Hyperrectangle(np.array(BOUNDS), periodic_dims=wraps),
        _ABoxAUserWrote(np.array(BOUNDS), periodic_dims=wraps),
    ):
        name = type(domain).__name__
        assert [axis for axis in range(2) if domain.is_on_boundary(ends)[axis]] == walled, name
        assert domain.is_near_corner(np.zeros((1, 2)))[0] == (len(walled) == 2), name
        normals = domain.get_boundary_normal(ends)
        np.testing.assert_allclose(normals[walled], -np.eye(2)[walled], atol=1e-9, err_msg=name)
        assert not normals[:, list(wraps)].any(), name
        beyond = [past[axis] - PERIODS[axis] for axis in walled]
        assert domain.get_signed_distance(past) == max(beyond, default=-np.inf), name
        if isinstance(domain, TensorProductGrid):
            corner = domain.get_boundary_normal(np.zeros((1, 2)), corner_strategy="mollify")
            assert np.isfinite(corner).all()
            for axis, face in enumerate(("x_min", "y_min")):
                for where in ((ends[axis],), (ends[axis], face)):
                    if axis in walled:
                        np.testing.assert_array_equal(domain.get_outward_normal(*where), -np.eye(2)[axis])
                    else:
                        with pytest.raises(ValueError, match=r"not on boundary|is not a boundary"):
                            domain.get_outward_normal(*where)
        inside = [0.25 if 0 in wraps else 1.0, 0.5 if 1 in wraps else 2.0]
        np.testing.assert_allclose(domain.project_to_interior(past[None])[0], inside, atol=1e-6, err_msg=name)
        if walled:
            np.testing.assert_allclose(domain.project_to_boundary(past[None])[0], inside, atol=1e-6, err_msg=name)
        else:
            with pytest.raises(ValueError, match="no boundary to project onto"):
                domain.project_to_boundary(past[None])
            if isinstance(domain, Hyperrectangle):  # a union that holds a torus has no boundary either
                union = UnionDomain([domain, Hypersphere(center=[0.5, 1.0], radius=0.2)])
                assert not union.get_boundary_normal(ends).any(), name
        if isinstance(domain, Hyperrectangle):
            assert domain.contains(past) == (not walled), name
            sampled = (
                CollocationSampler(domain)
                .generate_collocation(n_interior=20, n_boundary=12 if walled else 0, seed=0)
                .points
            )
            assert np.all((sampled >= 0.0) & (sampled <= np.array([1.0, 2.0]))), name
            if wraps:
                with pytest.raises(NotImplementedError, match="holds a box periodic in axes"):
                    CollocationSampler(DifferenceDomain(domain, Hypersphere(center=[0.5, 1.0], radius=0.2)))

                np.testing.assert_allclose(  # the midline, where the walls are equally near
                    np.abs(
                        Hyperrectangle(np.array([[-1.0, 1.0]] * 2), periodic_dims=wraps).get_boundary_normal(
                            np.zeros(2)
                        )
                    ),
                    [float(axis in walled) for axis in range(2)],
                )
            domain.bounds = np.array([[0.0, 3.0], [0.0, 3.0]])
            assert domain.contains(past), name

    network = GridNetwork(3, 4, periodic=not walled)
    np.testing.assert_array_equal(network.project_to_interior(np.array([[4, 9]])), [[2, 3]] if walled else [[1, 1]])
    assert np.any(network.get_boundary_normal(np.array([[0, 0]]))) == bool(walled)
    assert bool(network.get_boundary_regions()) == bool(walled)
    assert network.is_on_boundary(np.zeros((1, 2)))[0] == bool(walled)
    assert CustomNetwork(np.eye(2)[::-1]).get_boundary_regions() == {}  # nodes without positions have no box


def test_a_corner_beside_a_periodic_axis_is_mollified_without_it():
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0)] * 3, Nx_points=[3] * 3, boundary_conditions=_walls((0, 1), 3), periodic_dims=(2,)
    )
    normal = grid.get_boundary_normal(np.array([[0.0, 0.0, 0.5]]), corner_strategy="mollify")
    np.testing.assert_allclose(normal, [[-np.sqrt(0.5), -np.sqrt(0.5), 0.0]])


class _ARoundedBox(Hyperrectangle):
    """The unit square with corners of radius 0.45: a subclass that is not the box."""

    def signed_distance(self, x):
        out = np.abs(np.asarray(x) - 0.5) - 0.05
        return np.linalg.norm(np.maximum(out, 0.0), axis=-1) + np.minimum(out.max(axis=-1), 0.0) - 0.45


def test_a_subclass_with_its_own_distance_is_sampled_by_it():
    domain = _ARoundedBox(np.array([[0.0, 1.0], [0.0, 1.0]]))
    points = CollocationSampler(domain).generate_collocation(n_interior=60, n_boundary=20, seed=0).points
    assert domain.signed_distance(points).max() < 1e-6
    # Its normal is its own too, on the round corner 30 degrees from the x axis, with an axis declared periodic.
    outward = np.array([np.cos(np.pi / 6), 0.5])
    beside_a_seam = _ARoundedBox(np.array([[0.0, 1.0], [0.0, 1.0]]), periodic_dims=(0,))
    np.testing.assert_allclose(beside_a_seam.get_boundary_normal(0.55 + 0.45 * outward), outward, atol=1e-6)


@pytest.mark.parametrize("wraps", [(), (0,), (0, 1)], ids=["walls", "x wraps", "torus"])
def test_the_sampler_measures_distance_round_a_periodic_axis(wraps):
    """The smallest distance, taken here over the images of each point, is at least the one asked for, and is the one
    the sampler and `compute_mesh_distances` report. The box is not at the origin, where a tree that wraps starts."""
    bounds = np.array([[2.0, 3.0], [-1.0, 0.0]])

    def smallest(points):
        apart = np.abs(points[:, None] - points[None])
        for axis in wraps:
            apart[..., axis] = np.minimum(apart[..., axis], 1.0 - apart[..., axis])
        return np.min(np.linalg.norm(apart, axis=-1)[~np.eye(len(points), dtype=bool)])

    sampler = CollocationSampler(Hyperrectangle(bounds, periodic_dims=wraps))
    for n_boundary in (0,) if len(wraps) == 2 else (0, 24):
        spaced = sampler.generate_collocation(150, n_boundary, seed=1, min_separation=0.06)
        assert smallest(spaced.points) >= 0.06 - 1e-12

        best = sampler.generate_collocation(60, n_boundary, seed=1, target_mesh_ratio="optimal")
        assert np.all((best.points >= bounds[:, 0]) & (best.points <= bounds[:, 1]))
        assert best.separation_distance == pytest.approx(smallest(best.points) / 2)
        if n_boundary == 0:  # 1.41 on a square lattice; 4 and more where a push goes the long way round
            assert best.mesh_ratio < 2.5

    filled = [sampler.generate_collocation(40, 0, "sobol", seed=0, max_fill_distance=0.12).points for _ in range(2)]
    np.testing.assert_array_equal(*filled)  # a seed of 0 is a seed

    blue = sampler.generate_collocation(20, 0, "poisson_disk", seed=10).points  # the default method
    assert smallest(blue) >= 0.7 / np.sqrt(20) - 1e-12  # 0.7 (volume / count)^(1/2), the distance it states

    both = sampler.generate_collocation(40, 0, "sobol", seed=0, min_separation=0.04, max_fill_distance=0.12)
    assert smallest(both.points) >= 0.04 - 1e-12

    lloyd = sampler.generate_collocation(200, 0, "lloyd", seed=0).points
    for axis in wraps:  # no wall pushes points off the seam: about 0.06 * 200 = 12 are this near it
        assert np.sum(np.abs(lloyd[:, axis] - bounds[axis].mean()) > 0.47) >= 6

    ends = np.array([[1, 0], [3, 1]])  # integers, which a wrap must not cut: x = 3 is 0.5 round a period of 2.5
    measured = compute_mesh_distances(ends, [(0.0, 2.5), (-1.0, 1.5)], periodic_dims=wraps)
    assert measured.separation_distance == pytest.approx(np.hypot(0.5 if 0 in wraps else 2.0, 1.0) / 2)
    with pytest.raises(ValueError, match="names axis -1"):
        compute_mesh_distances(ends, bounds, periodic_dims=(-1,))


@pytest.mark.parametrize(
    ("dimension", "wraps", "count", "low"),
    [
        (2, (), 9, 0),
        (2, (0,), 9, 0),
        (3, (), 98, 0),
        (4, (), 400, 0),
        (3, (1,), 30, 0),
        (4, (0, 1, 2), 5, 0),
        (2, (), 9, 2**20),
    ],
)
def test_a_box_places_the_boundary_points_asked_for_on_its_walls(dimension, wraps, count, low):
    """Spread over each face: none of its points is 0.5 from every one of them, as a corner off the diagonal is from the
    points on it (#3167). Far from the origin each corner has its own normal (#3168)."""
    box = Hyperrectangle(np.array([[low, low + 1.0]] * dimension), periodic_dims=wraps)
    points, normals = CollocationSampler(box).sample_boundary(count)
    points = points - low
    if dimension > 2 and not wraps:
        face = points[points[:, 0] == 0.0]
        axes = [[0.0], *[np.linspace(0.0, 1.0, 11)] * (dimension - 1)]
        anywhere = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, dimension)
        assert np.linalg.norm(anywhere[:, None] - face, axis=-1).min(axis=1).max() < 0.5
    assert len(points) == count
    assert len(np.unique(np.where(np.isin(np.arange(dimension), wraps), points % 1.0, points), axis=0)) == count
    on_a_wall = np.where(np.isin(points, [0.0, 1.0]), 2 * points - 1, 0.0)
    on_a_wall[:, list(wraps)] = 0.0
    assert np.all(np.any(on_a_wall != 0, axis=1))
    np.testing.assert_allclose(normals, on_a_wall / np.linalg.norm(on_a_wall, axis=1, keepdims=True))


@pytest.mark.parametrize(("dimension", "wraps", "count"), [(2, (0, 1), 8), (3, (), 7), (1, (), 5)])
def test_a_boundary_count_a_box_cannot_give_is_refused(dimension, wraps, count):
    box = Hyperrectangle(np.array([[0.0, 1.0]] * dimension), periodic_dims=wraps)
    with pytest.raises(ValueError, match=f"{count} boundary points were asked for"):
        CollocationSampler(box).generate_collocation(n_interior=10, n_boundary=count)
