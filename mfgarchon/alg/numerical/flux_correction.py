r"""
Flux correction of a linear density step that goes negative.

The step solves $A m = b$, with $A$ the implicit Galerkin matrix on a lumped time mass. Its column sums
$c_j = \sum_i a_{ij}$ are the lumped mass over dt, plus a Robin wall's lumped boundary mass. Where an off-diagonal entry
is positive, the inverse of $A$ can have a negative entry, and the step a negative value.

``upwinded`` gives the low-order step and ``limited`` adds back the part of the difference that leaves no value below 0.
The source is Barrenechea, John and Knobloch, *Finite element methods respecting the discrete maximum principle for
convection-diffusion equations* (arXiv:2204.07480), § 8.4, with the matrix (6.26) and the predictor-corrector form
(8.40). Only the lower bound 0 is kept here, since a density has no upper one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse

if TYPE_CHECKING:
    from numpy.typing import NDArray

#: The most times `limited` offers a rejected flux. It stops sooner where nothing is left. A step that spends them keeps
#: more of the low-order step's diffusion, and is non-negative and balanced all the same.
PASSES = 50


def upwinded(A: sparse.spmatrix) -> sparse.csr_matrix:
    r"""``A`` plus the symmetric artificial diffusion $d_{ij} = -\max(0, a_{ij}, a_{ji})$, $d_{ii} = -\sum_{j \neq i} d_{ij}$.

    It has no positive entry off the diagonal and the column sums of ``A``. Where those are positive it is an M-matrix, so
    a non-negative right-hand side gives a non-negative step.
    """
    off = (A - sparse.diags(A.diagonal())).tocsr()
    taken = off.maximum(off.T).maximum(0).tocsr()
    return (A + sparse.diags(np.asarray(taken.sum(axis=1)).ravel()) - taken).tocsr()


def limited(low: NDArray, high: NDArray, A: sparse.csr_matrix, low_order: sparse.csr_matrix, free: NDArray) -> NDArray:
    r"""``low``, the step of ``low_order = upwinded(A)``, plus the part of ``high - low`` that takes no value below 0.

    ``high`` is the step of ``A`` from the same right-hand side. Since the two matrices share their column sums $c$, the
    difference is a sum of fluxes along the edges, $c_i (high_i - low_i) = \sum_j f_{ij}$ with $f_{ij} = -f_{ji}$. A flux
    leaves one node and enters the other, so any part of it keeps the balance of the step: the column sums times the
    density, less the right-hand side, sum to what they sum to for ``high``. Each node gives at most what it holds. A
    condensed node, False in ``free``, keeps its value, and may give and take any amount.

    The rejected part is offered again, which the source does not do. A flux can be rejected at a node that others fill
    in the same pass, so one pass can miss a non-negative ``high``, and the step would jump where the caller goes from one
    form to the other. Repeated passes tend to such a ``high``. They are Kuzmin, Moeller and Turek's, *High-resolution
    FEM-FCT schemes for multidimensional conservation laws* (doi:10.1016/j.cma.2004.05.009).
    """
    pattern = (abs(A) + abs(A).T).tocoo()
    off = pattern.row != pattern.col
    i, j = pattern.row[off], pattern.col[off]

    def into_i_from_j(B: sparse.csr_matrix, m: NDArray) -> NDArray:
        return np.asarray(B[i, j]).ravel() * m[j] - np.asarray(B[j, i]).ravel() * m[i]

    flux = into_i_from_j(low_order, low) - into_i_from_j(A, high)
    flux = np.where(free[i] | free[j], flux, 0.0)
    column_sums = np.asarray(A.sum(axis=0)).ravel()
    density = low.copy()
    for _ in range(PASSES):
        leaving = -np.bincount(i, np.minimum(flux, 0.0), density.size)
        holds = column_sums * np.maximum(density, 0.0)
        share = np.divide(holds, leaving, out=np.ones_like(density), where=free & (leaving > holds))
        accepted = np.where(flux < 0, share[i], share[j]) * flux
        # What a node keeps and what enters it are at or above 0, and so is their sum. Adding the sum of `accepted` would
        # leave a round-off of either sign at a node that gives all it holds, and sqrt(m) reads -1e-20 as NaN.
        kept = column_sums * density - np.minimum(leaving, holds)
        entering = np.bincount(i, np.maximum(accepted, 0.0), density.size)
        density = np.where(free, (kept + entering) / column_sums, density)
        flux = flux - accepted
        if not flux.any():
            break
    return density
