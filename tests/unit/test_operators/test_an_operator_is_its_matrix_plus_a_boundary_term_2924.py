"""`op(u) = op @ u + op.boundary_term`, with `@` linear and `as_scipy_sparse()` its matrix (#2924)."""

import itertools

import pytest

import numpy as np

from mfgarchon.alg.numerical.pde_solvers import ImplicitHeatSolver
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import (
    BCSegment,
    BCType,
    BoundaryConditions,
    dirichlet_bc,
    mixed_bc,
    neumann_bc,
    robin_bc,
)
from mfgarchon.operators.differential import (
    AdvectionOperator,
    DiffusionOperator,
    DirectDerivOperator,
    DivergenceOperator,
    LaplacianOperator,
    PartialDerivOperator,
)

SHAPE, H = (5, 4), [0.25, 0.5]
VELOCITY = np.random.default_rng(1).normal(size=(2, *SHAPE))


def _dirichlet_then_neumann(dimension, lengths, left, right):
    """Dirichlet `left` at x_min and Neumann `right` on every other wall."""
    faces = [f"{axis}_{end}" for axis in "xy"[:dimension] for end in ("min", "max")]
    segments = [
        BCSegment(name=face, bc_type=BCType.NEUMANN, value=right, boundary=face)
        if face != "x_min"
        else BCSegment(name=face, bc_type=BCType.DIRICHLET, value=left, boundary=face)
        for face in faces
    ]
    return mixed_bc(segments, dimension=dimension, domain_bounds=np.array([[0.0, length] for length in lengths]))


WALLS = {
    "dirichlet": {"bc": dirichlet_bc(dimension=2, value=3.0)},
    "dirichlet(t)": {"bc": dirichlet_bc(dimension=2, value=lambda t: 1.0 + t), "time": 2.0},
    "neumann": {"bc": neumann_bc(dimension=2, value=3.0)},
    "robin": {"bc": robin_bc(dimension=2, alpha=1.0, beta=0.5, value=3.0)},
    "mixed": {"bc": _dirichlet_then_neumann(2, (1.0, 1.5), 3.0, 2.0)},
    "default only": {"bc": BoundaryConditions(dimension=2, default_bc=BCType.DIRICHLET, default_value=3.0)},
    "periodic": {"bc": None, "periods": {0: 1.25, 1: 2.0}},
}


def test_an_operator_is_its_matrix_plus_a_boundary_term():
    """Class 1. The expected values come from the call alone: the linear part of an affine map is `op(u) - op(0)`. The
    Laplacian's term is also known in closed form at a Dirichlet wall, `2 v / h^2` per wall, with `v` read at `time`.
    A scheme that picks its stencil from the field has neither a matrix nor a term, and says so."""
    for walls in WALLS:
        grid = {"spacings": H, "field_shape": SHAPE, **WALLS[walls]}
        operators = [
            LaplacianOperator(**grid),
            DiffusionOperator(coefficient=0.3, **grid),
            DivergenceOperator(**grid),
            DirectDerivOperator(np.moveaxis(VELOCITY, 0, -1), **grid),
            PartialDerivOperator(direction=1, scheme="one_sided", **grid),
            AdvectionOperator(VELOCITY, scheme="upwind", form="divergence", **grid),
            AdvectionOperator(VELOCITY, scheme="centered", form="divergence", **grid),
        ]
        if walls != "mixed":  # a tensor diffusion takes one condition on all walls
            operators.append(DiffusionOperator(coefficient=np.array([[1.0, 0.3], [0.3, 0.5]]), **grid))
        for op in operators:
            shape = (2, *SHAPE) if isinstance(op, DivergenceOperator) else SHAPE
            u, w = np.random.default_rng(0).normal(size=(2, op.shape[1]))
            at_zero = op(np.zeros(shape)).ravel()
            assert at_zero.any() == (walls != "periodic"), (walls, op)
            np.testing.assert_allclose(op.boundary_term, at_zero, atol=1e-12, err_msg=repr(op))
            for linear_part in (op, op.as_scipy_sparse()):
                np.testing.assert_allclose(linear_part @ u, op(u.reshape(shape)).ravel() - at_zero, atol=1e-11)
                np.testing.assert_allclose(
                    linear_part @ (2 * u - w), 2 * (linear_part @ u) - linear_part @ w, atol=1e-11
                )

        if walls.startswith("dirichlet"):
            at_wall = [np.isin(np.arange(n), (0, n - 1)) * 2 * 3.0 / h**2 for n, h in zip(SHAPE, H, strict=True)]
            np.testing.assert_allclose(operators[0].boundary_term, np.add.outer(*at_wall).ravel(), rtol=1e-12)

        for scheme in ("upwind", "weno5"):
            for selecting in (
                PartialDerivOperator(direction=0, scheme=scheme, **grid),
                DirectDerivOperator(np.ones(2), scheme=scheme, **grid),
            ):
                for ask in (lambda op: op.boundary_term, lambda op: op.as_scipy_sparse()):
                    with pytest.raises(NotImplementedError, match="chooses its stencil from the field"):
                        ask(selecting)

    changed = LaplacianOperator(H, SHAPE, bc=dirichlet_bc(dimension=2))
    field = np.arange(20.0)
    assert (changed @ field == changed(field)).all()
    changed.bc = neumann_bc(dimension=2)  # `@` follows the operator's present walls, as the call does
    assert (changed @ field == changed(field)).all()


def test_the_implicit_heat_solver_holds_the_walls_values():
    """Class 1, against solutions the scheme reproduces to rounding, being quadratic in x and linear in t. With the
    boundary term inside the matrix, each solution grew without bound."""
    exact = {
        "du/dn = 1": (neumann_bc(dimension=1, value=1.0), lambda x, t: x**2 - x + t),
        "u = 1, du/dn = 2": (_dirichlet_then_neumann(1, (1.0,), 1.0, 2.0), lambda x, t: 1 + 2 * x),
        "u + du/dn = 3": (robin_bc(dimension=1, alpha=1.0, beta=1.0, value=3.0), lambda x, t: 0 * x + 3),
    }
    for (bc, solution), theta in itertools.product(exact.values(), (0.5, 1.0)):
        grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=bc)
        x = grid.coordinates[0]
        history, times = ImplicitHeatSolver(grid, alpha=0.5, bc=bc, theta=theta).solve_multiple_steps(
            solution(x, 0.0), dt=0.02, num_steps=50
        )
        np.testing.assert_allclose(history, [solution(x, t) for t in times], atol=1e-12)
