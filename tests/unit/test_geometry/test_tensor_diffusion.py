"""div(D grad u) for a tensor D: its exact value, what it conserves, and the scalar operator it reduces to."""

from __future__ import annotations

from functools import reduce

import pytest

import numpy as np

from mfgarchon.geometry.boundary import (
    BCSegment,
    BCType,
    dirichlet_bc,
    mixed_bc,
    neumann_bc,
    no_flux_bc,
    robin_bc,
)
from mfgarchon.operators.differential import DiffusionOperator
from mfgarchon.utils.numerical.tensor_calculus import diffusion


def _tensor(x, y):
    """Full, symmetric, positive, different in each entry's place, and periodic in y; D_xy / D_xx is a constant."""
    return (1 + 0.4 * x + 0.2 * np.sin(2 * np.pi * y + 1)) * np.array([[0.6, 0.3], [0.3, 0.45]])


def _u_no_flux(x, y):
    """D grad u has no normal part at any wall of the unit square, and at the two x walls du/dx and du/dy are not 0."""
    slope, curvature = (1 - np.cos(2 * np.pi * y)) / 2, np.pi * np.sin(2 * np.pi * y)
    u = y / 2 - np.sin(2 * np.pi * y) / (4 * np.pi) - 0.5 * np.sin(2 * np.pi * x) / (2 * np.pi) * slope
    gradient = np.array(
        [-0.5 * np.cos(2 * np.pi * x) * slope, slope - 0.5 * np.sin(2 * np.pi * x) / (2 * np.pi) * curvature]
    )
    return u, gradient


def _u_neumann(x, y):
    """du/dn is 0 at x = 0 and 1 at x = 1, and u is periodic in y."""
    u = x**2 / 2 + np.cos(np.pi * x) * np.cos(2 * np.pi * y)
    return u, np.array(
        [
            x - np.pi * np.sin(np.pi * x) * np.cos(2 * np.pi * y),
            -2 * np.pi * np.cos(np.pi * x) * np.sin(2 * np.pi * y),
        ]
    )


_A_SLOPE = mixed_bc(
    [
        BCSegment(name="left", bc_type=BCType.NEUMANN, value=0.0, boundary="x_min"),
        BCSegment(name="right", bc_type=BCType.NEUMANN, value=1.0, boundary="x_max"),
    ],
    dimension=2,
)


@pytest.mark.parametrize(
    ("u", "bc", "periods"),
    [(_u_no_flux, no_flux_bc(dimension=2), {}), (_u_neumann, _A_SLOPE, {1: 1.0})],
    ids=["no flux on every wall", "a slope, and a periodic axis"],
)
def test_the_error_is_of_first_order_up_to_the_wall(u, bc, periods):
    errors = []
    for cells in (20, 40, 80):
        x, y = np.linspace(0, 1, cells + 1), np.linspace(0, 1, 2 * cells + 1)
        exact, tensors = np.zeros((len(x), len(y))), np.zeros((len(x), len(y), 2, 2))
        for i, j in np.ndindex(exact.shape):
            tensors[i, j] = _tensor(x[i], y[j])
            # the derivative of each flux by a complex step, which is exact to round-off
            for axis, (a, b) in enumerate(((x[i] + 1e-30j, y[j]), (x[i], y[j] + 1e-30j))):
                exact[i, j] += (_tensor(a, b) @ u(a, b)[1])[axis].imag / 1e-30
        operator = DiffusionOperator(tensors, (x[1], y[1]), exact.shape, bc=bc, periods=periods)
        errors.append(np.abs(operator(u(*np.meshgrid(x, y, indexing="ij"))[0]) - exact).max())
    assert errors[2] < 0.55 * errors[1] < 0.55**2 * errors[0]
    assert abs(2 * errors[2] - errors[1]) < 0.1 * errors[1]


def test_a_linear_field_whose_flux_runs_along_two_closed_walls_is_steady():
    """No flux on two walls, each stated by its own segment, beside another condition on the others (#2632)."""
    tensor = np.array([[0.6, 0.2], [0.3, 0.45]])
    walls = [(side, BCType.NO_FLUX, 0.0) for side in ("y_min", "y_max")]
    walls += [("x_min", BCType.NEUMANN, -1.0), ("x_max", BCType.NEUMANN, 1.0)]
    bc = mixed_bc([BCSegment(name=w, bc_type=kind, value=g, boundary=w) for w, kind, g in walls], dimension=2)
    x, y = np.meshgrid(0.25 * np.arange(5), 0.2 * np.arange(6), indexing="ij")
    u = x - tensor[1, 0] / tensor[1, 1] * y
    np.testing.assert_allclose(diffusion(u, tensor, (0.25, 0.2), bc=bc), 0.0, atol=1e-13)


_RING, _RING_WITH_ITS_FIRST_NODE_TWICE = "ring", "ring with its first node twice"


@pytest.mark.parametrize(
    "axes",
    [
        ("walls",),
        ("walls", "walls"),
        (_RING, "walls"),
        (_RING_WITH_ITS_FIRST_NODE_TWICE, _RING),
        ("walls", "walls", "walls"),
        ("walls", _RING_WITH_ITS_FIRST_NODE_TWICE, "walls"),
    ],
    ids=" x ".join,
)
def test_it_conserves_the_mass_and_is_symmetric_and_negative(axes):
    """Under no-flux, for a D that varies from node to node: as a matrix A, with W the trapezoid weights, W A is
    symmetric, and its rows and columns sum to 0. Applied to one field it would say less, since the fluxes through two
    walls can cancel."""
    shape, spacings = (5, 6, 4)[: len(axes)], (0.2, 0.3, 0.25)[: len(axes)]
    walls = no_flux_bc(dimension=len(axes)) if "walls" in axes else None
    periods, weights, expand = {}, [], []
    for axis, (kind, n, h) in enumerate(zip(axes, shape, spacings, strict=True)):
        free = n - (kind == _RING_WITH_ITS_FIRST_NODE_TWICE)  # the nodes that are not another one again
        if kind != "walls":
            periods[axis] = free * h
        weights.append(np.full(free, h) if kind != "walls" else np.r_[h / 2, np.full(n - 2, h), h / 2])
        expand.append(np.eye(free)[np.arange(n) % free])
    expand, weights = reduce(np.kron, expand), reduce(np.kron, weights)
    factor = np.random.default_rng(0).normal(size=(expand.shape[1], len(axes), len(axes)))
    tensors = np.tensordot(expand, factor @ factor.swapaxes(1, 2), 1).reshape(*shape, len(axes), len(axes))
    operator = DiffusionOperator(tensors, spacings, shape, bc=walls, periods=periods)

    columns = np.column_stack([operator(u.reshape(shape)).ravel() for u in expand.T])
    form = weights[:, None] * columns[[int(np.argmax(column)) for column in expand.T]]
    size = np.abs(form).max()
    assert np.abs(form.sum(axis=0)).max() < 1e-13 * size, "a column sums to the mass that a unit at its node gains"
    assert np.abs(form.sum(axis=1)).max() < 1e-13 * size, "a constant is not diffused"
    assert np.abs(form - form.T).max() < 1e-13 * size
    assert np.linalg.eigvalsh(form).max() < 1e-13 * size


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("value", [0.7, lambda t: 0.7 * t], ids=["a number", "a function of t"])
@pytest.mark.parametrize("condition", ["dirichlet", "neumann", "robin"])
def test_a_multiple_of_the_identity_is_the_scalar_operator(condition, value, dimension):
    """The values that a wall condition carries included, at the wall too."""
    bc = {
        "dirichlet": lambda: dirichlet_bc(value, dimension=dimension),
        "neumann": lambda: neumann_bc(value, dimension=dimension),
        "robin": lambda: robin_bc(value, alpha=2.0, beta=0.5, dimension=dimension),
    }[condition]()
    shape, spacings = (5, 6, 4)[:dimension], (0.2, 0.3, 0.25)[:dimension]
    u = np.random.default_rng(0).random(shape)
    tensor, scalar = (
        DiffusionOperator(coefficient, spacings, shape, bc=bc, time=1.0)(u)
        for coefficient in (0.3 * np.eye(dimension), 0.3)
    )
    np.testing.assert_allclose(tensor, scalar, rtol=1e-12, atol=1e-12)
