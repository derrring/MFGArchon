"""`value_gradient` takes U's gradient at a wall node from U, by the one-sided difference, not from a ghost (#2467), and
keeps the wrap of a periodic axis.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc


@pytest.mark.parametrize("door", [False, True], ids=["whole-faces", "door-on-x_max"])
def test_a_periodic_axis_keeps_its_wrap_beside_a_closed_one(door):
    """Periodicity is decided per axis, by the grid (#3125).

    x is no-flux and y periodic. On x the closure is exact on a quadratic, walls included. On y the seam has
    neighbours, and the central stencil on sin(2 pi (y - s)) returns cos(2 pi (y - s)) sin(2 pi h) / h exactly
    at every node -- the discrete operator is translation-invariant -- which only the wrap keeps at the seam.
    Closing the seam is still consistent, which is why no periodic solve in the suite noticed it when it happened.

    The door is a Dirichlet segment on part of x_max, named by its face and restricted by a region; it changes no
    axis's periodicity and must not be refused (#2471).
    """
    from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions
    from mfgarchon.operators.differential.gradient import value_gradient

    walls = [BCSegment(name=f"x{s}", boundary=f"x_{s}", bc_type=BCType.NO_FLUX) for s in ("min", "max")]
    doors = [BCSegment(name="door", boundary="x_max", bc_type=BCType.DIRICHLET, region={"y": (0.3, 0.7)}, priority=5)]
    bc = BoundaryConditions(dimension=2, segments=walls + (doors if door else []))
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)], Nx_points=[9, 41], boundary_conditions=bc, periodic_dims=(1,)
    )
    x, y = np.meshgrid(*grid.coordinates, indexing="ij")
    h = float(grid.get_grid_spacing()[1])
    shift = 0.137
    gx, gy = value_gradient(grid, 0.7 * (x - 0.3) ** 2 + np.sin(2 * np.pi * (y - shift)), time=0.0)
    np.testing.assert_allclose(gx, 1.4 * (x - 0.3), rtol=0, atol=1e-11, err_msg="the closed axis is not closed")
    np.testing.assert_allclose(
        gy,
        np.cos(2 * np.pi * (y - shift)) * np.sin(2 * np.pi * h) / h,
        rtol=0,
        atol=1e-11,
        err_msg="the seam lost its wrap",
    )


def _region_named_walls():
    from mfgarchon.geometry.boundary import BCSegment, BCType, BoundaryConditions

    walls = [BCSegment(name=f"x{s}", region_name=f"x_{s}", bc_type=BCType.NO_FLUX) for s in ("min", "max")]
    return BoundaryConditions(dimension=2, segments=walls)


def test_region_named_faces_are_read_as_their_faces():
    """Walls placed by face-label region names beside a periodic y are a channel, read the same way by every reader.

    This was refused while the ghosts' resolver and `get_bc_type_at_boundary` disagreed on a segment with no
    ``boundary``. The face owner (#2512 row B1) reads ``region_name="x_min"`` as the x_min face for every reader, so
    x is closed, and y is the grid's periodic axis (#3125): on u = x**2 the closed axis gives 2x exactly (walls
    included) and the periodic one 0.
    """
    from mfgarchon.operators.differential.gradient import value_gradient

    grid = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)], Nx_points=[9, 9], boundary_conditions=_region_named_walls(), periodic_dims=(1,)
    )
    x, _ = np.meshgrid(*grid.coordinates, indexing="ij")
    gx, gy = value_gradient(grid, x**2, time=0.0)
    np.testing.assert_allclose(gx, 2 * x, rtol=0, atol=1e-11, err_msg="the closed axis is not closed")
    np.testing.assert_allclose(gy, 0.0, rtol=0, atol=1e-11, err_msg="the periodic axis is not periodic")


def test_a_uniform_periodic_boundary_is_periodic_whatever_its_default():
    """A grid periodic on both axes keeps the wrap on both: the central stencil on a sinusoid is exact up to its own
    factor sin(2 pi h) / h at every node, seams included. Named for the BC spelling it pinned until periodicity became
    the grid's (#2471, #3125).
    """
    from mfgarchon.operators.differential.gradient import value_gradient

    grid = TensorProductGrid(bounds=[(0.0, 1.0), (0.0, 1.0)], Nx_points=[21, 31], periodic_dims=(0, 1))
    x, y = np.meshgrid(*grid.coordinates, indexing="ij")
    hx, hy = (float(h) for h in grid.get_grid_spacing())
    gx, gy = value_gradient(grid, np.sin(2 * np.pi * (x - 0.137)) + np.sin(2 * np.pi * (y - 0.41)), time=0.0)
    np.testing.assert_allclose(gx, np.cos(2 * np.pi * (x - 0.137)) * np.sin(2 * np.pi * hx) / hx, rtol=0, atol=1e-11)
    np.testing.assert_allclose(gy, np.cos(2 * np.pi * (y - 0.41)) * np.sin(2 * np.pi * hy) / hy, rtol=0, atol=1e-11)


@pytest.mark.parametrize("shape", [(7, 11), (9, 2)])
def test_the_closure_is_exact_where_its_stencil_is(shape):
    """Both second-order stencils are exact on a quadratic, and on a 2-point axis the one difference is exact
    on a linear function, so `value_gradient` must reproduce the analytic gradient to rounding.

    The grid is anisotropic and not square, so a closure that takes the wrong spacing, the wrong axis, the
    wrong wall, the wrong sign or a first-order stencil fails here.
    """
    from mfgarchon.operators.differential.gradient import value_gradient

    grid = TensorProductGrid(
        bounds=[(0.0, 1.0), (-0.5, 1.5)], Nx_points=list(shape), boundary_conditions=no_flux_bc(dimension=2)
    )
    x, y = np.meshgrid(*grid.coordinates, indexing="ij")
    a, b, c, d, e, f = np.random.default_rng(2467).normal(size=6)
    yy = f if shape[1] > 2 else 0.0  # a 2-point axis cannot carry curvature
    U = a * x + b * y + c * x**2 + d * x * y + e + yy * y**2
    gx, gy = value_gradient(grid, U, time=0.0)
    np.testing.assert_allclose(gx, a + 2 * c * x + d * y, rtol=0, atol=1e-11)
    np.testing.assert_allclose(gy, b + d * x + 2 * yy * y, rtol=0, atol=1e-11)
