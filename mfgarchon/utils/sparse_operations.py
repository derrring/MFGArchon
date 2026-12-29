"""Linear systems with a SciPy sparse matrix, solved directly or by a Krylov method, on the CPU or with CuPy, and two
helpers for sparse matrices. The discrete operators themselves are in `mfgarchon.operators`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


class SparseSolver:
    """Solves A x = b for a sparse A: directly, or by CG, GMRES or BiCGSTAB; with CuPy, by CG or GMRES.

    Example:
        >>> solver = SparseSolver(method="gmres", tol=1e-8)
        >>> x = solver.solve(A, b)
    """

    def __init__(
        self,
        method: Literal["direct", "cg", "gmres", "bicgstab"] = "gmres",
        backend: Literal["scipy", "cupy"] = "scipy",
        max_iter: int | None = None,
        tol: float = 1e-8,
        preconditioner: Literal["ilu"] | None = "ilu",
    ):
        """
        Initialize sparse solver.

        Args:
            method: Solver method (direct/cg/gmres/bicgstab)
            backend: Computation backend (scipy/cupy)
            max_iter: Maximum iterations for iterative methods
            tol: Convergence tolerance
            preconditioner: "ilu", an incomplete LU of the matrix, or None. The direct method and the CuPy backend
                use none.

        Raises:
            ValueError: If the preconditioner is neither.
        """
        if preconditioner not in ("ilu", None):
            raise ValueError(f"SparseSolver: preconditioner={preconditioner!r} is not one it has: 'ilu' or None.")
        self.method = method
        self.backend = backend
        self.max_iter = max_iter
        self.tol = tol
        self.preconditioner = preconditioner

        # Check GPU availability if requested
        if backend == "cupy":
            try:
                import cupy as cp  # noqa: F401

                self.gpu_available = True
            except ImportError:
                import warnings

                warnings.warn("CuPy not available, falling back to SciPy backend")
                self.backend = "scipy"
                self.gpu_available = False
        else:
            self.gpu_available = False

    def solve(
        self,
        A: sp.spmatrix,
        b: NDArray,
        x0: NDArray | None = None,
        callback: Callable | None = None,
    ) -> NDArray:
        """
        Solve sparse linear system Ax = b.

        Args:
            A: Sparse coefficient matrix
            b: Right-hand side vector
            x0: Initial guess for iterative methods
            callback: Optional callback function(xk) called each iteration

        Returns:
            Solution vector x

        Raises:
            RuntimeError: If solver fails to converge
        """
        if self.backend == "cupy" and self.gpu_available:
            return self._solve_cupy(A, b, x0, callback)
        else:
            return self._solve_scipy(A, b, x0, callback)

    def _solve_scipy(
        self,
        A: sp.spmatrix,
        b: NDArray,
        x0: NDArray | None,
        callback: Callable | None,
    ) -> NDArray:
        """Solve using SciPy backend."""
        # Build preconditioner if requested
        M = None
        if self.preconditioner == "ilu" and self.method != "direct":
            try:
                M = spla.spilu(A.tocsc())
                M = spla.LinearOperator(A.shape, M.solve)
            except RuntimeError:
                import warnings

                warnings.warn("ILU preconditioner failed, proceeding without preconditioning")

        # Solve based on method
        if self.method == "direct":
            return spla.spsolve(A, b)

        elif self.method == "cg":
            x, info = spla.cg(A, b, x0=x0, rtol=self.tol, maxiter=self.max_iter, M=M, callback=callback)
            if info != 0:
                raise RuntimeError(f"CG solver failed with info={info}")
            return x

        elif self.method == "gmres":
            x, info = spla.gmres(A, b, x0=x0, rtol=self.tol, maxiter=self.max_iter, M=M, callback=callback)
            if info != 0:
                raise RuntimeError(f"GMRES solver failed with info={info}")
            return x

        elif self.method == "bicgstab":
            x, info = spla.bicgstab(A, b, x0=x0, rtol=self.tol, maxiter=self.max_iter, M=M, callback=callback)
            if info != 0:
                raise RuntimeError(f"BiCGSTAB solver failed with info={info}")
            return x

        else:
            raise ValueError(f"Unknown solver method: {self.method}")

    def _solve_cupy(
        self,
        A: sp.spmatrix,
        b: NDArray,
        x0: NDArray | None,
        callback: Callable | None,
    ) -> NDArray:
        """Solve using CuPy GPU backend."""
        import cupy as cp
        import cupyx.scipy.sparse as cpsp
        import cupyx.scipy.sparse.linalg as cpsla

        # Transfer to GPU
        A_gpu = cpsp.csr_matrix(A)
        b_gpu = cp.asarray(b)
        x0_gpu = cp.asarray(x0) if x0 is not None else None

        # Solve on GPU
        if self.method == "cg":
            x_gpu, info = cpsla.cg(A_gpu, b_gpu, x0=x0_gpu, rtol=self.tol, maxiter=self.max_iter)
        elif self.method == "gmres":
            x_gpu, info = cpsla.gmres(A_gpu, b_gpu, x0=x0_gpu, rtol=self.tol, maxiter=self.max_iter)
        else:
            raise ValueError(f"GPU backend does not support method: {self.method}")

        if info != 0:
            raise RuntimeError(f"GPU solver failed with info={info}")

        # Transfer back to CPU
        return cp.asnumpy(x_gpu)


def sparse_matmul(A: sp.spmatrix, B: sp.spmatrix | NDArray, output_format: str = "csr") -> sp.spmatrix | NDArray:
    """
    Efficient sparse matrix multiplication.

    Args:
        A: First sparse matrix
        B: Second matrix (sparse or dense)
        output_format: Output format for sparse result

    Returns:
        Product A @ B in requested format
    """
    if isinstance(B, np.ndarray):
        # Sparse-dense product (returns dense)
        return A @ B
    else:
        # Sparse-sparse product
        C = A @ B
        return C.asformat(output_format)


def estimate_sparsity(A: sp.spmatrix) -> dict[str, float]:
    """
    Analyze sparsity structure of matrix.

    Args:
        A: Sparse matrix to analyze

    Returns:
        Dictionary with sparsity metrics:
        - nnz: Number of nonzeros
        - density: Fraction of nonzero entries
        - memory_mb: Memory usage in megabytes
        - bandwidth: Matrix bandwidth
    """
    nnz = A.nnz
    total = A.shape[0] * A.shape[1]
    density = nnz / total if total > 0 else 0

    # Estimate memory (CSR format)
    memory_bytes = nnz * (A.dtype.itemsize + 4) + (A.shape[0] + 1) * 4
    memory_mb = memory_bytes / (1024**2)

    # Compute bandwidth (for CSR format)
    if sp.isspmatrix_csr(A):
        bandwidth = 0
        for i in range(A.shape[0]):
            row_indices = A.indices[A.indptr[i] : A.indptr[i + 1]]
            if len(row_indices) > 0:
                bandwidth = max(bandwidth, max(abs(row_indices - i)))
    else:
        bandwidth = None

    return {
        "nnz": nnz,
        "density": density,
        "memory_mb": memory_mb,
        "bandwidth": bandwidth,
    }
