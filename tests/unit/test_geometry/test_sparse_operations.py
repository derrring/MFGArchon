"""`mfgarchon.utils.sparse_operations` against exact answers."""

import pytest

import numpy as np
import scipy.sparse as sp

from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.grids.tensor_grid import TensorProductGrid
from mfgarchon.utils.sparse_operations import SparseMatrixBuilder, SparseSolver


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_the_central_gradient_is_exact_on_a_quadratic_inside_the_grid(dimension):
    """The central difference of x_a^2 is 2 x_a, to rounding, and that of a function of the other axes is 0. The axes
    have different numbers of nodes and different lengths, so an axis read as another one shows. The nodes on the
    faces of axis a are not compared."""
    shape, lengths = (5, 6, 7)[:dimension], (1.0, 2.0, 3.0)[:dimension]
    grid = TensorProductGrid(
        bounds=[(0.0, length) for length in lengths],
        Nx_points=list(shape),
        boundary_conditions=no_flux_bc(dimension=dimension),
    )
    x = np.meshgrid(*[np.linspace(0.0, length, n) for length, n in zip(lengths, shape, strict=True)], indexing="ij")
    u = sum((a + 1) * x[a] ** 2 for a in range(dimension))
    for a in range(dimension):
        du = (SparseMatrixBuilder(grid).build_gradient(direction=a) @ u.ravel()).reshape(shape)
        inside = tuple(slice(1, -1) if b == a else slice(None) for b in range(dimension))
        np.testing.assert_allclose(du[inside], 2 * (a + 1) * x[a][inside], rtol=0, atol=1e-11)


@pytest.mark.parametrize("method", ["direct", "cg", "gmres", "bicgstab"])
def test_each_method_solves_a_system_whose_solution_is_known(method):
    """On n interior nodes of (0, 1), h = 1/(n + 1), the matrix of -u'' with u = 0 at both ends has the eigenvectors
    sin(k pi x) with the eigenvalues (4/h^2) sin(k pi h/2)^2, so a right-hand side that is a sum of five of them has a
    known solution. There is no preconditioner, since an incomplete LU of a tridiagonal matrix is its inverse."""
    n = 50
    h = 1.0 / (n + 1)
    k = np.arange(1, 6)
    modes = np.sin(np.pi * h * np.outer(np.arange(1, n + 1), k))
    A = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr") / h**2
    u = SparseSolver(method=method, tol=1e-12, preconditioner=None).solve(A, modes.sum(axis=1))
    np.testing.assert_allclose(u, modes @ (h**2 / (4 * np.sin(k * np.pi * h / 2) ** 2)), rtol=0, atol=1e-10)
