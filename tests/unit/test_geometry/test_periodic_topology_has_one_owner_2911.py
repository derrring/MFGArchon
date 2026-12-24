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
from mfgarchon.geometry.graph.network_geometry import GridNetwork
from mfgarchon.geometry.protocols.topology import periodic_axes
from mfgarchon.operators import laplacian_operator

BOUNDS = [(0.0, 1.0), (0.0, 2.0)]  # different spans per axis, so a period read from the wrong axis shows
N = 9


def _walls(axes):
    """No-flux on the faces of ``axes``, one segment per face."""
    faces = [f"{'xy'[axis]}_{side}" for axis in axes for side in ("min", "max")]
    return BoundaryConditions(
        segments=[BCSegment(name=face, bc_type=BCType.NO_FLUX, boundary=face) for face in faces], dimension=2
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


def _wrapped_by_sampler(grid):
    """An axis wraps for the sampler when no boundary point has a normal along it. Each point it gives is on a wall."""
    points, normals = CollocationSampler(grid).sample_boundary(24)
    low, high = np.zeros(2), np.array([PERIODS[0], PERIODS[1]])
    np.testing.assert_array_equal(points[normals < 0], np.broadcast_to(low, points.shape)[normals < 0])
    np.testing.assert_array_equal(points[normals > 0], np.broadcast_to(high, points.shape)[normals > 0])
    assert (normals != 0).any(axis=1).all()
    distinct = {tuple(np.round(point, 9)) for point in grid.wrap_coordinates(points)}
    assert len(distinct) == len(points), "a point is listed at both ends of a periodic axis"
    return tuple(axis for axis in range(2) if not normals[:, axis].any())


READERS = {
    "the owner, periodic_axes": lambda g: tuple(sorted(periodic_axes(g))),
    "TensorProductGrid.periodic_dimensions": lambda g: g.periodic_dimensions,
    "TensorProductGrid.wrap_coordinates": _wrapped_by_wrap_coordinates,
    "TensorProductGrid.compute_periodic_distance": _wrapped_by_distance,
    "the grid's Laplacian": _wrapped_by_laplacian,
    "get_boundary_regions": lambda g: tuple(
        axis for axis in range(2) if not {f"{'xy'[axis]}_min", f"{'xy'[axis]}_max"} & set(g.get_boundary_regions())
    ),
    "CollocationSampler.sample_boundary": _wrapped_by_sampler,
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
