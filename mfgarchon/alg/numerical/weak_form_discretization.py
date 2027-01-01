"""
Backend-agnostic weak-form discretization protocol.

A weak-form HJB/FP solver depends only on the assembled sparse operators, not on
how they are built. Finite elements (mesh + Lagrange, via scikit-fem) and
meshfree Galerkin (point cloud + Moving Least Squares) produce the same operators
from the same bilinear forms; only the shape-function evaluation differs.
Decoupling the solver from the assembly backend is the purpose of this protocol.

Implementations:
- ``FEMDiscretization`` (``fem/discretization.py``) -- mesh + Lagrange.
- ``MeshlessGalerkinDiscretization`` -- point cloud + MLS.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
from scipy import sparse

if TYPE_CHECKING:
    from numpy.typing import NDArray


@runtime_checkable
class WeakFormDiscretization(Protocol):
    """Assembled weak-form operators a solver needs, independent of backend.

    All operators are returned as ``scipy`` sparse matrices of shape
    ``(n_dof, n_dof)`` (the gradient projection as one such matrix per spatial
    dimension), matching the coupling layer's expectations
    (``FixedPointIterator``, adjoint operators).
    """

    @property
    def n_dof(self) -> int:
        """Number of degrees of freedom (rows/cols of every operator)."""
        ...

    @property
    def dim(self) -> int:
        """Spatial dimension."""
        ...

    @property
    def dof_coordinates(self) -> NDArray:
        """Coordinates of the degrees of freedom, shape ``(n_dof, dim)``.

        The point at which nodal fields (value function, density, drift) live;
        a basis-agnostic solver evaluates the Hamiltonian here. For finite
        elements these are the Lagrange dof locations; for meshless Galerkin,
        the collocation cloud. The solvers read it at every step and keep no
        copy, so a caller must not be able to move it: return a read-only array.
        """
        ...

    def stiffness(self) -> sparse.csr_matrix:
        r"""Stiffness matrix $K_{ij} = \int_\Omega \nabla\phi_i \cdot \nabla\phi_j \, dx$.

        Symmetric. Discretizes $-\Delta$; scale by the diffusion coefficient.
        """
        ...

    def mass(self) -> sparse.csr_matrix:
        r"""Mass matrix $M_{ij} = \int_\Omega \phi_i \phi_j \, dx$. Symmetric PD."""
        ...

    @property
    def lumps_mass(self) -> bool:
        """Do the time derivative and a Robin wall's boundary mass use the row-sum lumped mass, ``diag(M 1)``, in place
        of the consistent one?"""
        ...

    def advection(self, velocity: NDArray) -> sparse.csr_matrix:
        r"""Advection matrix $C_{ij} = \int_\Omega (v \cdot \nabla\phi_j) \phi_i \, dx$.

        Not symmetric in general. ``velocity`` is the field at the degrees of
        freedom, shape ``(dim, n_dof)`` (or ``(n_dof,)`` in 1D).
        """
        ...

    def gradient_projection(self) -> list[sparse.csr_matrix]:
        r"""Gradient-projection operators $[R_0, \dots, R_{d-1}]$.

        $R_d$ maps nodal values to the weak-form $d$-th partial derivative,
        used to build the Hamiltonian Jacobian in Newton iteration.
        """
        ...


def lumped(mass: sparse.spmatrix) -> sparse.csr_matrix:
    """``mass``'s row-sum lumped diagonal, ``diag(M 1)``: its row sums are kept, so ``1^T M m`` is unchanged."""
    return sparse.diags(np.asarray(mass.sum(axis=1)).ravel(), format="csr")


def time_mass(discretization: WeakFormDiscretization, mass: sparse.csr_matrix) -> sparse.csr_matrix:
    """The mass matrix a weak-form solver's time derivative uses: ``mass``, or its row-sum lumped diagonal where the
    discretization lumps it. The row sums are kept, so the mass a solve measures, ``1^T M m``, is unchanged."""
    return lumped(mass) if discretization.lumps_mass else mass
