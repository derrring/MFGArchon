"""
Finite-element (mesh + Lagrange) backend for the weak-form discretization
protocol. Assembly is implemented with scikit-fem, but that is an internal
detail; the backend is named for the method, not the library.

``FEMDiscretization`` adapts the ``fem.assembly`` free functions to the
``WeakFormDiscretization`` protocol so weak-form solvers can be written against
the protocol rather than against ``skfem.Basis`` directly. It is a thin adapter:
each method delegates to the corresponding ``assemble_*`` function, so behavior
is identical to calling them directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .assembly import (
    assemble_advection,
    assemble_gradient_projection,
    assemble_mass,
    assemble_stiffness,
)

if TYPE_CHECKING:
    import skfem

    from numpy.typing import NDArray
    from scipy import sparse


@dataclass(frozen=True)
class LumpedMassPointMeasure:
    """A finite-element space's dofs as a point measure (`PointMeasure`): each dof with ``integral phi_i`` as its
    weight, on the mesh's measure, the sum of its element volumes.

    For P1 every weight is positive and the weights sum to the mesh's measure, by the partition of unity. They equal the
    consistent mass matrix's row sums, and the quadrature they make is the lumped mass, where no cell's fold reaches one
    of FEM's quadrature points (#3172). The arrays are held as read-only float64 copies.
    """

    points: NDArray
    weights: NDArray
    domain_measure: float

    def __post_init__(self) -> None:
        for name in ("points", "weights"):
            array = np.array(getattr(self, name), dtype=np.float64)
            array.flags.writeable = False
            object.__setattr__(self, name, array)


class FEMDiscretization:
    """Mesh + Lagrange finite-element implementation of ``WeakFormDiscretization``.

    Assembly backend: scikit-fem (internal detail).
    """

    def __init__(self, basis: skfem.Basis) -> None:
        self._basis = basis
        # At order 1 DOF i is vertex i, and its point is that vertex, bit for bit: ``doflocs`` computes it through the
        # element map, which can move it by a rounding error.
        vertices = basis.mesh.p
        points = vertices if basis.N == basis.nodal_dofs.size == vertices.shape[1] else basis.doflocs
        self._points = np.array(points.T)
        self._points.flags.writeable = False  # the operators are assembled on them, and dof_coordinates hands them out

    @property
    def n_dof(self) -> int:
        return int(self._basis.N)

    @property
    def dim(self) -> int:
        return int(self._basis.mesh.dim())

    @property
    def dof_coordinates(self) -> NDArray:
        """Each DOF's point, ``(N, dim)``, read-only."""
        return self._points

    def stiffness(self) -> sparse.csr_matrix:
        return assemble_stiffness(self._basis)

    def mass(self) -> sparse.csr_matrix:
        return assemble_mass(self._basis)

    @property
    def lumps_mass(self) -> bool:
        """A P1 simplex element lumps the mass in the time derivative and a Robin wall's boundary mass, each
        ``diag(M 1)``; every other element keeps the consistent mass.

        The lumped implicit pure-diffusion step is an M-matrix step, so it takes no density negative, wherever every
        off-diagonal of the stiffness is <= 0: on P1 in 1-D always; in 2-D when each interior edge's two opposite angles
        sum to at most pi and each boundary edge's opposite angle is at most pi/2; in 3-D a Delaunay mesh does not give
        it. That is with no-flux and Dirichlet walls. A Robin wall with alpha/beta >= 0 keeps it an M-matrix step: the
        lumped Robin boundary mass, D (alpha/beta) diag(int phi_i), is diagonal and only adds to the diagonal. The
        density then stays non-negative where the Robin load does too, g/beta >= 0; a negative load can take it below
        0. A Robin wall with alpha/beta < 0 lowers the diagonal and is outside this claim. P2 keeps the consistent
        mass: its vertex functions integrate to about 0 on triangles and below 0 on tetrahedra, so its row sums are
        no positive lumping there, though they are on a line. So do the tensor-product elements, Q1 included.
        """
        import skfem

        return isinstance(self._basis.elem, (skfem.ElementLineP1, skfem.ElementTriP1, skfem.ElementTetP1))

    def advection(self, velocity: NDArray) -> sparse.csr_matrix:
        return assemble_advection(self._basis, velocity)

    def gradient_projection(self) -> list[sparse.csr_matrix]:
        return assemble_gradient_projection(self._basis)
