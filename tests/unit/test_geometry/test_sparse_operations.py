"""`mfgarchon.utils.sparse_operations.SparseSolver` against an exact answer."""

import pytest

import numpy as np
import scipy.sparse as sp

from mfgarchon.utils.sparse_operations import SparseSolver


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
