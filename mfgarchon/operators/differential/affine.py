"""The contract of the differential operators: affine in the field, with a linear part and a boundary term."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import LinearOperator

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mfgarchon.geometry.boundary import BoundaryConditions


class AffineOperator(LinearOperator):
    """An operator ``op(u) = op @ u + op.boundary_term`` on flattened fields (#2924).

    A nonzero boundary value adds a term that does not depend on ``u``, so ``op(0) != 0``. SciPy takes ``@`` to be linear,
    and so does a caller who puts the matrix in a system: ``@`` and ``as_scipy_sparse()`` are the linear part, and an
    implicit step adds ``boundary_term`` to its right-hand side.

    With a scheme that chooses its stencil from ``u`` ("upwind" and "weno5" derivatives) the operator is not affine. Then
    ``op @ u`` is ``op(u)``, and ``boundary_term`` and ``as_scipy_sparse()`` raise.
    """

    @property
    def _is_affine(self) -> bool:
        return True

    @abstractmethod
    def _apply(self, u_flat: NDArray, bc: BoundaryConditions | None) -> NDArray:
        """The stencil on the flattened field, whose ghosts carry ``bc``: `self.bc`, or its values at zero."""

    @property
    def _bc_at_zero(self) -> BoundaryConditions | None:
        """`self.bc` with every value zero. Under it the stencil is ``@`` itself, where ``op(u) - op(0)`` would leave the
        rounding of the boundary term in the wall rows. To move a segment after a call, assign a new ``bc``: the
        placements are remembered with the old one."""
        if self.bc is None:
            return None
        return replace(self.bc, segments=[replace(s, value=0.0) for s in self.bc.segments], default_value=0.0)

    def _require_affine(self) -> None:
        if not self._is_affine:
            raise NotImplementedError(
                f"{type(self).__name__} with scheme={self.scheme!r} chooses its stencil from the field, so it has no "
                f"matrix and no boundary term. Call the operator, or use a linear scheme."
            )

    @property
    def boundary_term(self) -> NDArray:
        """``op(0)``, flattened: what the boundary values add at the operator's ``time``."""
        self._require_affine()
        return self._apply(np.zeros(self.shape[1]), self.bc)

    def _matvec(self, u_flat: NDArray) -> NDArray:
        return self._apply(u_flat, self._bc_at_zero if self._is_affine else self.bc)

    def as_scipy_sparse(self, max_grid_size: int = 100_000) -> sparse.csr_matrix:
        """The matrix of ``@``, for implicit steps. Raises ValueError for more than ``max_grid_size`` columns.

        Example:
            >>> A = sp.eye(op.shape[0]) - dt * op.as_scipy_sparse()
            >>> u_next = spsolve(A, u.ravel() + dt * op.boundary_term)
        """
        if self.shape[1] > max_grid_size:
            raise ValueError(
                f"Grid size {self.shape[1]} exceeds max_grid_size={max_grid_size}. "
                f"For large grids, use matrix-free methods (LinearOperator interface) instead."
            )
        self._require_affine()
        return self._matrix()

    def _matrix(self) -> sparse.csr_matrix:
        """Column by column, by applying the operator to unit vectors."""
        size = self.shape[1]
        bc = self._bc_at_zero
        rows, cols, vals = [], [], []
        unit = np.zeros(size)
        for j in range(size):
            unit[j] = 1.0
            column = self._apply(unit, bc)
            unit[j] = 0.0
            nonzero = np.flatnonzero(column)
            rows.append(nonzero)
            cols.append(np.full(nonzero.size, j))
            vals.append(column[nonzero])
        return sparse.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), self.shape
        ).tocsr()
