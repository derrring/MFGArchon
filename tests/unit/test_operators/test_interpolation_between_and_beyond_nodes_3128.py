"""`InterpolationOperator`: linear between the nodes, wrapped on a periodic axis, refused beyond the nodes (#3128)."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.operators import GeometryProjector, InterpolationOperator


def test_a_field_that_is_linear_between_nodes_is_reproduced():
    """Class 1. The field is 1 + 2x on a graded axis times a tent on a periodic one, whose two kinks are nodes, so the
    interpolant is the field itself, across the seam and any number of periods away."""
    x, ten = np.linspace(0, 1, 6) ** 2, np.arange(10) / 10
    points = np.random.default_rng(0).uniform([0.0, -2.0], [1.0, 3.0], size=(500, 2))
    for y in (ten, np.append(ten, 1.0), ten + 0.05):  # stops short of the period, repeats the first node, cell-centred
        grid = TensorProductGrid(
            bounds=[(0.0, 1.0), (0.0, 1.0)],
            Nx_points=[6, len(y)],
            spacing_type="custom",
            custom_coordinates=[x, y],
            boundary_conditions=no_flux_bc(dimension=2),
            periodic_dims=(1,),
        )

        def field(x, y, first=y[0]):
            return (1 + 2 * x) * np.abs((y - first) % 1.0 - 0.5)

        u = field(*np.meshgrid(x, y, indexing="ij"))
        op = InterpolationOperator(grid, points)
        np.testing.assert_allclose(op(u), field(*points.T), atol=1e-14)
        np.testing.assert_array_equal(op @ u.ravel(), op.as_scipy_sparse() @ u.ravel())
        np.testing.assert_array_equal(op.T @ np.ones(500), op.as_scipy_sparse().T @ np.ones(500))


def test_a_point_beyond_the_nodes_is_refused():
    """The grid's own interpolator gave 0 there, also one rounding beyond the wall. Class 1: the values are 1 + x."""
    bc = no_flux_bc(dimension=1)
    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=bc)
    u = 1 + grid.coordinates[0]
    on_the_walls = np.array([[-1e-17], [0.0], [1.0], [1 + 1e-15], [np.float32(1.0000001)]])
    np.testing.assert_array_equal(InterpolationOperator(grid, on_the_walls)(u), [1, 1, 2, 2, 2])
    assert InterpolationOperator(grid, np.zeros((0, 1)))(u).shape == (0,)
    u_unknown_at_one_node = np.where(np.arange(11) == 1, np.nan, u)
    assert InterpolationOperator(grid, [[0.0]])(u_unknown_at_one_node) == [1.0]

    # Gaps of 0.1 and 0.9: the end node's value at 9e-4 of the end's own gap, a refusal at 1.1e-3.
    graded = TensorProductGrid(
        bounds=[(0.0, 1.0)],
        Nx_points=[3],
        spacing_type="custom",
        custom_coordinates=[[0.0, 0.1, 1.0]],
        boundary_conditions=bc,
    )
    np.testing.assert_array_equal(InterpolationOperator(graded, [[-9e-5], [1 + 8.1e-4]])([5, 6, 7]), [5, 7])

    inside_the_walls = TensorProductGrid(
        bounds=[(0.0, 1.0)],
        Nx_points=[10],
        spacing_type="custom",
        custom_coordinates=[(np.arange(10) + 0.5) / 10],
        boundary_conditions=bc,
    )
    for on, points, message in (
        (grid, [[0.5], [1.05], [1.2]], "2 of 3 points lie beyond the last node of axis 0, at 1.0, by up to 0.2"),
        (graded, [[-1.1e-4], [-9e-5]], "1 of 2 points lie before the first node of axis 0"),
        (graded, [[1 + 9.9e-4]], "beyond the last node of axis 0"),
        (inside_the_walls, [[0.99]], "beyond the last node of axis 0"),
        (grid, [[0.5], [np.nan], [np.inf]], "2 of 3 points are not finite"),
        (grid, [0.5], "must have shape"),
        (grid, [[0.5, 0.5]], "must have shape"),
    ):
        with pytest.raises(ValueError, match=message):
            InterpolationOperator(on, np.array(points))

    with pytest.raises(ValueError, match="The field has shape"):
        InterpolationOperator(grid, [[0.5]])(u[1:])
    with pytest.raises(TypeError, match="needs a CartesianGrid"):
        InterpolationOperator(object(), [[0.5]])

    wider = TensorProductGrid(bounds=[(0.0, 1.5)], Nx_points=[11], boundary_conditions=bc)
    with pytest.raises(ValueError, match="beyond the last node"):
        GeometryProjector(hjb_geometry=grid, fp_geometry=wider).project_hjb_to_fp(u)
